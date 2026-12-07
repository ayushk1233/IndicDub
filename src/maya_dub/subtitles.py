"""Format and validate subtitle cues, and render caption overlays for review."""

import hashlib
import html
import json
import re
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.bundles.io import describe_file
from maya_dub.contracts import Contract, FileAsset, Sha256, Versioned

TIMESTAMP = re.compile(
    r"^(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{3})\s*-->\s*"
    r"(?P<h2>\d{1,2}):(?P<m2>\d{2}):(?P<s2>\d{2})[,.](?P<ms2>\d{3})$"
)
TAG = re.compile(r"<[^>]+>")


class SubtitleCue(Contract):
    index: Annotated[int, Field(ge=1)]
    start_milliseconds: Annotated[int, Field(ge=0)]
    end_milliseconds: Annotated[int, Field(ge=1)]
    lines: list[str]
    text: str


class SubtitlePolicy(Contract):
    max_cps: Annotated[float, Field(gt=0, le=100)] = 20.0
    max_line_characters: Annotated[int, Field(ge=1, le=200)] = 42
    max_lines: Annotated[int, Field(ge=1, le=10)] = 2
    media_duration_seconds: float | None = None


class SubtitleFormat(Versioned):
    record_type: Literal["maya_subtitle_format"] = "maya_subtitle_format"
    status: Literal["formatted", "needs_review"]
    source: FileAsset
    output: FileAsset
    max_line_characters: int
    max_lines: int
    overflow_cues: list[int]
    passages_in: int = 0
    cues_out: int = 0
    split_cues: list[int] = Field(default_factory=list)
    short_cues: list[int] = Field(default_factory=list)
    min_cue_duration_seconds: float = 0.0
    sentence_splitting: bool = False
    notes: list[str]


class SubtitleReview(Versioned):
    record_type: Literal["maya_subtitle_review"] = "maya_subtitle_review"
    status: Literal["pass", "needs_review"]
    srt: FileAsset
    cues: list[SubtitleCue]
    issues: list[str]
    warnings: list[str]
    policy: SubtitlePolicy
    approved_text_digest: Sha256 | None = None
    notes: list[str]


def _parse_timestamp(groups: dict, prefix: str) -> int:
    hours = int(groups[f"h{prefix}"])
    minutes = int(groups[f"m{prefix}"])
    seconds = int(groups[f"s{prefix}"])
    millis = int(groups[f"ms{prefix}"])
    if minutes > 59 or seconds > 59:
        raise ValueError("timestamp minutes and seconds must be below 60")
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def parse_srt(text: str) -> list[SubtitleCue]:
    blocks = [block for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if block.strip()]
    cues = []
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 3:
            raise ValueError("each cue needs an index, timestamp and text")
        try:
            index = int(lines[0].strip())
        except ValueError as exc:
            raise ValueError("cue index is not an integer") from exc
        match = TIMESTAMP.fullmatch(lines[1].strip())
        if match is None:
            raise ValueError(f"cue {index} has an invalid timestamp")
        start = _parse_timestamp(match.groupdict(), "")
        end = _parse_timestamp(match.groupdict(), "2")
        if end <= start:
            raise ValueError(f"cue {index} ends before it starts")
        cue_lines = lines[2:]
        while cue_lines and not cue_lines[-1].strip():
            cue_lines.pop()
        cues.append(
            SubtitleCue(
                index=index,
                start_milliseconds=start,
                end_milliseconds=end,
                lines=cue_lines,
                text="\n".join(cue_lines),
            )
        )
    if not cues:
        raise ValueError("subtitle file has no cues")
    return cues


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", TAG.sub("", text)).lower().split())


def review_subtitles(
    srt_path: Path,
    policy: SubtitlePolicy,
    *,
    approved_texts: list[str] | None = None,
) -> SubtitleReview:
    """Check cue structure, timing, reading speed and approved wording."""
    srt = describe_file(srt_path.parent, srt_path.name)
    cues = parse_srt(srt_path.read_text(encoding="utf-8"))
    issues: list[str] = []
    warnings: list[str] = []
    previous_end = 0
    for expected, cue in enumerate(cues, 1):
        if cue.index != expected:
            issues.append(f"cue index {cue.index} is out of sequence; expected {expected}")
        if cue.start_milliseconds < previous_end:
            issues.append(f"cue {cue.index} overlaps the previous cue")
        previous_end = max(previous_end, cue.end_milliseconds)
        if cue.start_milliseconds < 0:
            issues.append(f"cue {cue.index} starts before zero")
        if policy.media_duration_seconds is not None and (
            cue.end_milliseconds > round(policy.media_duration_seconds * 1000)
        ):
            issues.append(f"cue {cue.index} ends after the media duration")
        plain = TAG.sub("", cue.text).strip()
        if not plain:
            issues.append(f"cue {cue.index} has no text")
            continue
        if len(cue.lines) > policy.max_lines:
            issues.append(
                f"cue {cue.index} has {len(cue.lines)} lines; maximum is {policy.max_lines}"
            )
        for line in cue.lines:
            visible = TAG.sub("", line)
            if len(visible) > policy.max_line_characters:
                issues.append(
                    f"cue {cue.index} line is {len(visible)} characters; "
                    f"maximum is {policy.max_line_characters}"
                )
        duration = (cue.end_milliseconds - cue.start_milliseconds) / 1000
        cps = len(plain) / duration
        if cps > policy.max_cps:
            warnings.append(
                f"cue {cue.index} reads at {cps:.1f} characters/second; "
                f"policy maximum is {policy.max_cps:.1f}"
            )
    approved_digest = None
    extra_notes: list[str] = []
    if approved_texts is not None:
        approved_digest = hashlib.sha256("\n".join(approved_texts).encode()).hexdigest()
        # A passage may be split across several cues, so match each approved
        # passage against consecutive cues instead of requiring one cue each.
        position = 0
        for passage, approved in enumerate(approved_texts, 1):
            target = _normalise(approved)
            collected: list[str] = []
            matched = False
            while position < len(cues):
                collected.append(cues[position].text)
                position += 1
                if _normalise(" ".join(collected)) == target:
                    matched = True
                    break
            if not matched:
                issues.append(f"passage {passage} text differs from the approved passage")
                break
        else:
            if position < len(cues):
                issues.append("subtitle text continues past the last approved passage")
            if len(cues) != len(approved_texts):
                extra_notes.append(
                    f"{len(cues)} cues cover {len(approved_texts)} approved passages; "
                    "the joined wording matches."
                )
    return SubtitleReview(
        schema_version="1.0",
        status="needs_review" if issues or warnings else "pass",
        srt=srt,
        cues=cues,
        issues=issues,
        warnings=warnings,
        policy=policy,
        approved_text_digest=approved_digest,
        notes=[
            "Structural and reading-speed checks are not content approval.",
            "Warnings require review; errors indicate a broken or mismatched SRT.",
            *extra_notes,
        ],
    )


def _timestamp(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "sr",
        "jr",
        "vs",
        "etc",
        "no",
        "fig",
        "approx",
        "e.g",
        "i.e",
    }
)
SENTENCE_BREAK = re.compile(r"[.!?।]+[\"')\]]*\s+")


def _split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation, keeping abbreviations and initials intact."""
    sentences = []
    start = 0
    for match in SENTENCE_BREAK.finditer(text):
        head = text[start : match.start()].rstrip()
        words = head.split()
        last = words[-1] if words else ""
        if last.lower() in ABBREVIATIONS or (len(last) == 1 and last.isupper()):
            continue
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [text.strip()]


def _split_clauses(text: str) -> list[str]:
    """Split a too-long sentence at comma, semicolon and colon boundaries."""
    clauses = [part.strip() for part in re.split(r"(?<=[;:,])\s+", text) if part.strip()]
    return clauses if len(clauses) > 1 else [text.strip()]


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(
        text,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [""]


def _fits(text: str, width: int, max_lines: int) -> bool:
    return len(_wrap(text, width)) <= max_lines


def _units(text: str, width: int, max_lines: int) -> list[str]:
    """Break a cue into sentence units, using clauses when one sentence is too tall."""
    units = []
    for sentence in _split_sentences(text):
        if _fits(sentence, width, max_lines):
            units.append(sentence)
            continue
        clauses = _split_clauses(sentence)
        if all(_fits(clause, width, max_lines) for clause in clauses):
            units.extend(clauses)
        else:
            units.append(sentence)
    return units


def _partition(units: list[str], width: int, max_lines: int) -> list[int] | None:
    """Choose cue boundaries: fewest cues first, then the most even text spread.

    Returns the unit indices where each cue starts, or None when a single unit
    cannot fit the line budget.
    """
    count = len(units)
    total = len(" ".join(units))
    if total == 0:
        return None
    missing = 10**9
    best: list[tuple[int, float]] = [(0, 0.0)] + [(missing, float("inf"))] * count
    previous = [-1] * (count + 1)
    for end in range(1, count + 1):
        for start in range(end - 1, -1, -1):
            group = " ".join(units[start:end])
            if not _fits(group, width, max_lines):
                break
            share = len(group) / total
            candidate = (best[start][0] + 1, max(best[start][1], share))
            if candidate < best[end]:
                best[end] = candidate
                previous[end] = start
    if best[count][0] >= missing:
        return None
    starts = []
    end = count
    while end > 0:
        starts.append(previous[end])
        end = previous[end]
    return list(reversed(starts))


def _timeline(units: list[str], starts: list[int], cue: SubtitleCue) -> list[tuple[int, int]]:
    """Spread the cue's fixed window across groups in proportion to text length."""
    total = len(" ".join(units))
    duration = cue.end_milliseconds - cue.start_milliseconds
    bounds = [cue.start_milliseconds]
    for position, start in enumerate(starts):
        if position:
            offset = len(" ".join(units[:start])) / total if total else 0.0
            mark = cue.start_milliseconds + round(offset * duration)
            bounds.append(max(bounds[-1] + 1, min(cue.end_milliseconds - 1, mark)))
    bounds.append(cue.end_milliseconds)
    return [(bounds[i], bounds[i + 1]) for i in range(len(starts))]


def format_srt(
    srt_path: Path,
    destination: Path,
    *,
    max_line_characters: int = 56,
    max_lines: int = 2,
    split_sentences: bool = True,
    min_cue_duration_seconds: float = 1.0,
) -> SubtitleFormat:
    """Wrap and split each cue without dropping words, then write a new SRT.

    One spoken passage often holds several sentences. Wrapping fixes line width
    but leaves a tall block that shows the whole paragraph at once. Splitting at
    sentence boundaries keeps every cue inside the line budget and in step with
    the voice. Splits stay inside the original cue window, so a cue can never
    cross into the next passage.
    """
    if not 1 <= max_line_characters <= 200:
        raise ValueError("max line characters must be between 1 and 200")
    if not 1 <= max_lines <= 10:
        raise ValueError("max lines must be between 1 and 10")
    if min_cue_duration_seconds < 0:
        raise ValueError("minimum cue duration must not be negative")
    if destination.exists() or destination.is_symlink():
        raise ValueError("formatted subtitle destination already exists")
    if destination.resolve() == srt_path.resolve():
        raise ValueError("formatted subtitles must use a new path")
    source = describe_file(srt_path.parent, srt_path.name)
    cues = parse_srt(srt_path.read_text(encoding="utf-8"))
    blocks: list[str] = []
    overflow: list[int] = []
    split: list[int] = []
    short: list[int] = []
    index = 0
    for cue in cues:
        text = " ".join(cue.text.split())
        units = _units(text, max_line_characters, max_lines) if split_sentences else [text]
        starts = _partition(units, max_line_characters, max_lines)
        if starts is None:
            overflow.append(cue.index)
            starts = [0]
            windows = [(cue.start_milliseconds, cue.end_milliseconds)]
        else:
            windows = _timeline(units, starts, cue)
            if len(starts) > 1:
                split.append(cue.index)
        for position, start in enumerate(starts):
            finish_at = starts[position + 1] if position + 1 < len(starts) else len(units)
            index += 1
            begin, finish = windows[position]
            if finish - begin < round(min_cue_duration_seconds * 1000):
                short.append(index)
            blocks.append(
                f"{index}\n{_timestamp(begin)} --> {_timestamp(finish)}\n"
                + "\n".join(_wrap(" ".join(units[start:finish_at]), max_line_characters))
            )
    destination.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    output = describe_file(destination.parent, destination.name)
    notes = [
        "Wrapping and splitting preserve every spoken word; no text is shortened.",
        "Sentences stay whole when they fit; splits stay inside the original cue window.",
        "Split timing is proportional to text length, so it is an estimate, not word sync.",
    ]
    if overflow:
        notes.append("Cues that still exceed the line budget are named for review.")
    if short:
        notes.append("Cues shorter than the minimum duration are named for review.")
    return SubtitleFormat(
        schema_version="1.0",
        status="needs_review" if overflow or short else "formatted",
        source=source,
        output=output,
        max_line_characters=max_line_characters,
        max_lines=max_lines,
        overflow_cues=overflow,
        passages_in=len(cues),
        cues_out=index,
        split_cues=split,
        short_cues=short,
        min_cue_duration_seconds=min_cue_duration_seconds,
        sentence_splitting=split_sentences,
        notes=notes,
    )


# Render caption overlays for local review pages.


CAPTION_STYLE = """
.cap-player{position:relative;display:block;margin:0}
.cap-player video{width:100%;display:block;background:#172d3a}
.cap-layer{position:absolute;left:0;right:0;bottom:calc(max(9%, 44px));
display:flex;justify-content:center;padding:0 4%;pointer-events:none;
opacity:0;transition:opacity .12s;line-height:1.35}
.cap-layer.on{opacity:1}
.cap-player.native-captions .cap-layer{display:none}
.cap-text{background:rgba(12,20,26,.78);color:#fff;padding:.28em .6em;
border-radius:.32em;white-space:pre-line;text-align:center;max-width:100%;
font-weight:600;text-shadow:0 1px 2px rgba(0,0,0,.6)}
html.captions-off .cap-layer{display:none}
.cap-bar{display:flex;align-items:center;gap:10px;margin:8px 0 0;line-height:1.4}
.cap-bar label{display:inline-flex;align-items:center;gap:6px;font-weight:600;margin:0}
.cap-bar .muted{font-size:13px}
"""

CAPTION_SCRIPT = """
<script>
(function(){
  var KEY="maya-captions";
  var nativeTracks=[];
  function apply(on){
    document.documentElement.classList.toggle("captions-off",!on);
    var boxes=document.querySelectorAll("[data-cc-toggle]");
    for(var i=0;i<boxes.length;i++){boxes[i].checked=on;}
    for(var j=0;j<nativeTracks.length;j++){
      nativeTracks[j].mode=on?"showing":"disabled";
    }
  }
  function saved(){try{return localStorage.getItem(KEY);}catch(e){return null;}}
  function save(on){try{localStorage.setItem(KEY,on?"on":"off");}catch(e){}}
  function pick(cues,t){
    var lo=0,hi=cues.length-1,ans=-1;
    while(lo<=hi){var mid=(lo+hi)>>1;
      if(cues[mid].s<=t){ans=mid;lo=mid+1;}else{hi=mid-1;}}
    return (ans>=0&&t<cues[ans].e)?ans:-1;
  }
  function init(root){
    var video=root.querySelector("video");
    var data=root.querySelector(".cap-data");
    if(!video||!data){return;}
    var cues=[];
    try{cues=JSON.parse(data.textContent||"[]");}catch(e){cues=[];}
    if(video.addTextTrack&&window.VTTCue){
      try{
        var track=video.addTextTrack("subtitles","English","en");
        for(var k=0;k<cues.length;k++){
          track.addCue(new VTTCue(cues[k].s,cues[k].e,cues[k].t));
        }
        nativeTracks.push(track);
        root.classList.add("native-captions");
      }catch(e){/* Keep the page overlay when native captions are unavailable. */}
    }
    var layer=document.createElement("div");
    layer.className="cap-layer";
    layer.setAttribute("aria-hidden","true");
    var box=document.createElement("span");
    box.className="cap-text";
    layer.appendChild(box);
    root.appendChild(layer);
    var current=-2,raf=null;
    function draw(){
      var found=pick(cues,video.currentTime);
      if(found===current){return;}
      current=found;
      if(found<0){box.textContent="";layer.classList.remove("on");return;}
      box.textContent=cues[found].t;
      layer.classList.add("on");
    }
    function fit(){
      var width=root.clientWidth||640;
      layer.style.fontSize=Math.max(12,Math.min(28,width*0.028))+"px";
    }
    function loop(){
      draw();
      if(video.paused||video.ended){raf=null;return;}
      raf=requestAnimationFrame(loop);
    }
    video.addEventListener("play",function(){if(!raf){raf=requestAnimationFrame(loop);}});
    video.addEventListener("pause",function(){
      if(raf){cancelAnimationFrame(raf);raf=null;}
      draw();
    });
    video.addEventListener("seeking",draw);
    video.addEventListener("seeked",draw);
    video.addEventListener("timeupdate",draw);
    video.addEventListener("emptied",function(){
      current=-2;box.textContent="";layer.classList.remove("on");
    });
    window.addEventListener("resize",fit);
    fit();draw();
  }
  function start(){
    var roots=document.querySelectorAll("[data-captions]");
    for(var i=0;i<roots.length;i++){init(roots[i]);}
    var boxes=document.querySelectorAll("[data-cc-toggle]");
    for(var j=0;j<boxes.length;j++){
      boxes[j].addEventListener("change",function(event){
        apply(event.target.checked);save(event.target.checked);
      });
    }
    document.addEventListener("keydown",function(event){
      if(event.key!=="c"&&event.key!=="C"){return;}
      var target=event.target.tagName;
      if(target==="INPUT"||target==="TEXTAREA"||target==="SELECT"){return;}
      var on=document.documentElement.classList.contains("captions-off");
      apply(on);save(on);
    });
    apply(saved()!=="off");
  }
  if(document.readyState==="loading"){
    document.addEventListener("DOMContentLoaded",start);
  }else{start();}
})();
</script>
"""


def cue_payload(cues: Sequence[SubtitleCue]) -> str:
    """Serialise cues for embedding, keeping cue line breaks and escaping ``</``."""
    payload = [
        {
            "s": round(cue.start_milliseconds / 1000, 3),
            "e": round(cue.end_milliseconds / 1000, 3),
            "t": cue.text,
        }
        for cue in cues
    ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def caption_player(
    src: str,
    cues: Sequence[SubtitleCue],
    *,
    title: str | None = None,
    download: str | None = None,
    video_download: str | None = None,
    video_id: str | None = None,
    toggle: bool = True,
) -> str:
    """Build a video element with an overlaid, toggleable subtitle layer."""
    heading = f"<h3>{html.escape(title)}</h3>" if title else ""
    identity = f' id="{html.escape(video_id, quote=True)}"' if video_id else ""
    links = []
    if video_download:
        links.append(
            f'<a class="muted" href="{html.escape(video_download, quote=True)}" download>'
            "Download MP4</a>"
        )
    if download:
        links.append(
            f'<a class="muted" href="{html.escape(download, quote=True)}" download>Download SRT</a>'
        )
    link = " ".join(links)
    source = html.escape(src, quote=True)
    video = f'<video{identity} controls preload="metadata" playsinline src="{source}"></video>'
    if not cues:
        bar = f'<div class="cap-bar">{link}</div>' if link else ""
        return f'{heading}<div class="cap-player">{video}</div>{bar}'
    bar = (
        f"""<div class="cap-bar">
<label><input type="checkbox" data-cc-toggle checked> Subtitles</label>
<span class="muted">or press <kbd>c</kbd></span>{link}
</div>"""
        if toggle
        else f'<div class="cap-bar">{link}</div>'
    )
    return f"""{heading}<div class="cap-player" data-captions>
{video}
<script type="application/json" class="cap-data">{cue_payload(cues)}</script>
</div>
{bar}"""
