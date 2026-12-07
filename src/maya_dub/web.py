"""Dependency-free local web app for trying the reviewed dubbing workflow."""

import html
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from maya_dub.background import load_background_policy, write_background_policy
from maya_dub.bundles.io import read_record
from maya_dub.config import AppConfig
from maya_dub.contracts import Interval, SynthesisRequest, digest
from maya_dub.jobs import inspect_job
from maya_dub.languages import PAIRS, language_name, require_pair, supported_pairs
from maya_dub.media import ingest_video, inspect_media, load_preprocess
from maya_dub.subtitles import CAPTION_SCRIPT, CAPTION_STYLE, caption_player, parse_srt

MAX_UPLOAD_BYTES = 512 * 1024 * 1024
JOB_PATTERN = re.compile(r"job-[a-f0-9]+")
STYLE = (
    """
*{box-sizing:border-box}body{margin:0;background:#f5f4ef;color:#172d3a;
overflow-wrap:break-word;
font:16px/1.5 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:24px}
section{background:white;border:1px solid #d7dfdf;border-radius:10px;padding:18px;margin:14px 0}
h1,h2,h3{line-height:1.2}a{color:#145e62}table{width:100%;border-collapse:collapse;
table-layout:fixed}
td,th{text-align:left;padding:6px;border-bottom:1px solid #e6eeee;vertical-align:top;
overflow-wrap:anywhere}
.muted{color:#526573}code,pre{background:#eef3f2;padding:2px 5px;border-radius:4px}
a,code{overflow-wrap:anywhere}
pre{overflow:auto;max-height:320px;padding:12px}label{display:block;font-weight:600;margin-top:10px}
input,select,button{font:inherit;padding:8px}button{background:#145e62;color:white;
.notice{background:#fff8e8;border:1px solid #e6c97a;border-radius:8px;padding:10px 12px;
border:0;border-radius:6px;margin-top:10px}input[type=file]{width:100%}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
video{width:100%;background:#172d3a}@media(max-width:760px){.grid{grid-template-columns:1fr}}
"""
    + CAPTION_STYLE
)


def _page(title: str, body: str, *, refresh: bool = False) -> str:
    meta = '<meta http-equiv="refresh" content="5">' if refresh else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width">{meta}
<title>{html.escape(title)}</title><style>{STYLE}</style></head>
<body><main><h1>{html.escape(title)}</h1>{body}</main>{CAPTION_SCRIPT}</body></html>"""


def _jobs(config: AppConfig) -> list[Path]:
    root = config.artifacts_dir
    if not root.is_dir():
        return []
    return sorted(
        (path for path in root.glob("job-*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _job_or_404(config: AppConfig, job_id: str) -> Path:
    if not JOB_PATTERN.fullmatch(job_id):
        raise ValueError("invalid job id")
    job = (config.artifacts_dir / job_id).resolve()
    if not job.is_relative_to(config.artifacts_dir.resolve()) or not job.is_dir():
        raise ValueError("job not found")
    return job


def _stage_paths(job: Path) -> dict[str, Path | None]:
    work = job / "work"
    paths = {
        "asr": work / "asr.json",
        "segmentation": work / "segmentation.json",
        "translation": work / "translation.json",
        "request": work / "request",
        "result": work / "result",
    }
    return {key: path if path.exists() else None for key, path in paths.items()}


def _policy_html(job: Path) -> str:
    try:
        policy = load_background_policy(job)
    except (OSError, ValueError) as error:
        return f'<p class="muted">Background policy invalid: {html.escape(str(error))}</p>'
    current = (
        f"<p>Current: <strong>{policy.music}</strong>, gain {policy.gain_db:+.1f} dB, "
        f"ducking {'on' if policy.ducking else 'off'}.</p>"
        if policy
        else "<p>Current: no policy (speech-only).</p>"
    )
    return f"""{current}
<form method="post" action="/job/{job.name}/music">
<label for="music">Background music</label>
<select id="music" name="music">
<option value="mute">Strip background (speech only)</option>
<option value="keep"{" selected" if policy and policy.music == "keep" else ""}>
Keep background (deliver both)</option>
</select>
<label for="gain">Music gain (dB)</label>
<input id="gain" name="gain_db" type="number" step="0.5" min="-60" max="12"
value="{policy.gain_db if policy else 0.0}">
<label><input type="checkbox" name="ducking" value="1"
{"checked" if policy and policy.ducking else ""}> Duck under speech</label>
<button type="submit">Save music choice</button>
</form>"""


def _latest_review(job: Path) -> Path | None:
    reviews = sorted((job / "reviews").glob("review-*/review.html"), reverse=True)
    return reviews[0] if reviews else None


def _review_links(job: Path) -> str:
    rows = []
    for path in sorted((job / "reviews").glob("review-*/review.html"), reverse=True):
        revision = path.parent
        approved = (revision / "review.json").exists()
        relative = path.relative_to(job).as_posix()
        rows.append(
            f'<li><a href="/job/{job.name}/file/{relative}">{html.escape(revision.name)}</a>'
            f" {'· approved' if approved else '· unapproved'}</li>"
        )
    return "<ul>" + "".join(rows) + "</ul>" if rows else "<p>No review revisions yet.</p>"


def _media_links(job: Path) -> str:
    rows = []
    for name in ("media/preview.mp4",):
        path = job / name
        if path.is_file():
            rows.append(
                f'<li><a href="/job/{job.name}/file/{name}">Original excerpt</a> '
                f'<a href="/job/{job.name}/file/{name}" download>download</a></li>'
            )
    previews = sorted(
        set(path.parent.relative_to(job).as_posix() for path in job.rglob("dub-preview.mp4"))
    )
    for relative in previews:
        rows.append(
            f'<li><a href="/job/{job.name}/file/{relative}/dub-preview.mp4">'
            f"{html.escape(relative)}</a> "
            f'<a href="/job/{job.name}/file/{relative}/dub-preview.mp4" download>download</a></li>'
        )
    for relative in sorted(
        set(path.parent.relative_to(job).as_posix() for path in job.rglob("subtitles.en.srt"))
    ):
        rows.append(
            f'<li><a href="/job/{job.name}/file/{relative}/subtitles.en.srt" download>'
            f"{html.escape(relative)} SRT</a></li>"
        )
    return "<ul>" + "".join(rows) + "</ul>" if rows else "<p>No preview media yet.</p>"


def _preview_candidates(job: Path, config: AppConfig) -> list[dict]:
    """Find dubbed previews that have subtitles, inside the job or beside it."""
    root = config.artifacts_dir.resolve()
    found: list[dict] = []
    seen: set[Path] = set()
    for srt in job.rglob("subtitles.en.srt"):
        video = srt.parent / "dub-preview.mp4"
        if not video.is_file():
            continue
        seen.add(video.resolve())
        found.append(
            {
                "video": video,
                "srt": srt,
                "route": f"/job/{job.name}/file/{video.relative_to(job).as_posix()}",
                "srt_route": f"/job/{job.name}/file/{srt.relative_to(job).as_posix()}",
                "title": video.parent.relative_to(job).as_posix(),
                "key": video.resolve().as_posix(),
                "mtime": video.stat().st_mtime,
            }
        )
    scanned = 0
    for video in root.rglob("dub-preview.mp4"):
        scanned += 1
        if scanned > 400:
            break
        resolved = video.resolve()
        if resolved in seen or not resolved.is_relative_to(root):
            continue
        srt = video.parent / "subtitles.en.srt"
        record = video.parent / "preview.json"
        if not srt.is_file() or not record.is_file():
            continue
        try:
            data = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        if data.get("job_id") != job.name:
            continue
        relative = video.relative_to(root).as_posix()
        srt_relative = srt.relative_to(root).as_posix()
        found.append(
            {
                "video": video,
                "srt": srt,
                "route": f"/artifact/{quote(relative)}",
                "srt_route": f"/artifact/{quote(srt_relative)}",
                "title": relative,
                "key": f"{data.get('request_digest')}:{bool(data.get('music_under_speech'))}",
                "mtime": video.stat().st_mtime,
            }
        )
    return found


def _delivery_candidates(job: Path, config: AppConfig) -> list[dict]:
    """Find packaged deliveries for this job, preferring them over raw previews."""
    root = config.artifacts_dir.resolve()
    found: list[dict] = []
    labels = (
        ("speech_only", "Delivered dub: speech only"),
        ("with_background", "Delivered dub: with background"),
    )
    for record in root.rglob("delivery.json"):
        try:
            data = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        if data.get("job_id") != job.name:
            continue
        folder = record.parent
        subtitles = data.get("subtitles") or {}
        srt = folder / subtitles.get("path", "subtitles.en.srt")
        if not srt.is_file():
            continue
        approved = (folder / "approval.json").is_file()
        for field, label in labels:
            asset = data.get(field)
            if not asset:
                continue
            video = folder / asset.get("path", "")
            if not video.is_file():
                continue
            found.append(
                {
                    "video": video,
                    "srt": srt,
                    "route": f"/artifact/{quote(video.relative_to(root).as_posix())}",
                    "srt_route": f"/artifact/{quote(srt.relative_to(root).as_posix())}",
                    "title": f"{label} · {folder.name}" + (" · approved" if approved else ""),
                    "key": f"delivery:{video.relative_to(root).as_posix()}",
                    "mtime": video.stat().st_mtime,
                }
            )
    return found


def _player_section(job: Path, config: AppConfig) -> str:
    """Embed the newest dubbed previews with their subtitles over the picture."""
    items = _delivery_candidates(job, config) or _preview_candidates(job, config)
    newest: dict[str, dict] = {}
    for item in items:
        current = newest.get(item["key"])
        if current is None or item["mtime"] > current["mtime"]:
            newest[item["key"]] = item
    blocks = []
    for item in sorted(newest.values(), key=lambda entry: entry["mtime"], reverse=True)[:2]:
        try:
            cues = parse_srt(item["srt"].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        player = caption_player(
            item["route"],
            cues,
            title=item["title"],
            download=item["srt_route"],
            video_download=item["route"],
        )
        blocks.append(f"<div>{player}</div>")
    if not blocks:
        return '<p class="muted">No delivered dub or preview with subtitles yet.</p>'
    return f'<div class="grid">{"".join(blocks)}</div>'


def _result_bundles(job: Path, config: AppConfig) -> list[dict]:
    """Pair returned results with the request they answer, newest result first."""
    root = config.artifacts_dir.resolve()
    requests: dict[str, Path] = {}
    scanned = 0
    for path in root.rglob("request.json"):
        scanned += 1
        if scanned > 400:
            break
        try:
            if json.loads(path.read_text()).get("job_id") != job.name:
                continue
            record = read_record(path, SynthesisRequest)
        except (OSError, ValueError):
            continue
        requests[digest(record)] = path.parent
    found = []
    for path in root.rglob("result.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if data.get("job_id") != job.name:
            continue
        request_root = requests.get(data.get("request_digest") or "")
        if request_root is None:
            continue
        found.append(
            {
                "request": request_root,
                "result": path.parent,
                "attempt_id": data.get("attempt_id", ""),
                "status": data.get("status", ""),
                "mtime": path.stat().st_mtime,
            }
        )
    found.sort(key=lambda item: (item["mtime"], item["result"].as_posix()), reverse=True)
    return found


def _music_stem(job: Path) -> Path | None:
    stems = sorted((job / "work/music").rglob("no_vocals.wav"))
    return stems[-1] if stems else None


def _result_action(job: Path, config: AppConfig, running: bool) -> str:
    bundles = _result_bundles(job, config)
    if not bundles:
        return (
            '<p class="muted">No returned synthesis result for this job yet. Export a request, '
            "run it on the worker, then copy the result next to the request.</p>"
        )
    bundle = bundles[0]
    request_root = bundle["request"].relative_to(config.artifacts_dir.resolve()).as_posix()
    result_root = bundle["result"].relative_to(config.artifacts_dir.resolve()).as_posix()
    work = config.artifacts_dir.resolve() / "runs" / job.name / "result"
    note = (
        "Fits each passage into its reviewed slot, assembles the track and muxes a "
        "preview. A passage that fits naturally is not sped up; the cap only bounds "
        f"one that does not. Stages already verified in {html.escape(work.as_posix())} "
        "are reused."
    )
    music = _music_stem(job)
    if music:
        note += " The separated music stem is mixed when the policy is keep."
    return f"""
<form method="post" action="/job/{job.name}/resume-result">
<label for="max_speed">Maximum speed</label>
<input id="max_speed" name="max_speed" type="number" step="0.01" min="1" max="1.5"
value="1.5">
<label><input type="checkbox" name="strict_slots" value="1" checked>
Keep every passage inside its own slot</label>
<button type="submit"{" disabled" if running else ""}>Fit, assemble and preview</button>
</form>
<p class="muted">{note}</p>
<p class="muted">Request <code>{html.escape(request_root)}</code> ·
result <code>{html.escape(result_root)}</code> · {html.escape(bundle["status"])}</p>"""


def _preprocess_html(job: Path) -> str:
    try:
        report = load_preprocess(job)
    except (OSError, ValueError) as error:
        return f'<p class="muted">Audio conditioning record invalid: {html.escape(str(error))}</p>'
    if report is None:
        return '<p class="muted">No audio conditioning record for this job.</p>'
    gain = f"{report.applied_gain_db:+.1f} dB" if report.applied_gain_db else "none"
    return (
        f"<p>Status <strong>{html.escape(report.status)}</strong> · gain {gain} · "
        f"{report.input_lufs:.1f} → {report.output_lufs:.1f} LUFS · peak "
        f"{report.input_true_peak_dbfs:.1f} → {report.output_true_peak_dbfs:.1f} dBFS</p>"
        f"<ul>{''.join(f'<li>{html.escape(note)}</li>' for note in report.notes)}</ul>"
    )


def _slot_failures(job: Path) -> str:
    rows = []
    for name in ("work/fit-plan.json", "work/fit-plan-strict.json"):
        path = job / name
        if not path.is_file():
            continue
        try:
            plan = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if plan.get("strict_slots") and not plan.get("feasible"):
            unresolved = [
                item for item in plan.get("items", []) if item.get("decision") == "unresolved"
            ]
            for item in unresolved:
                rows.append(
                    f"<li><code>{html.escape(item['segment_id'])}</code>: "
                    f"{html.escape(item.get('unresolved_reason') or 'exceeds slot')}</li>"
                )
    return "<ul>" + "".join(rows) + "</ul>" if rows else "<p>No strict-slot failures recorded.</p>"


def _log_tail(job: Path, name: str, lines: int = 40) -> str:
    path = job / "work" / f"{name}.log"
    if not path.is_file():
        return ""
    try:
        content = path.read_text(errors="replace").splitlines()[-lines:]
    except OSError:
        return ""
    return "<pre>" + html.escape("\n".join(content)) + "</pre>"


def _pid_running(job: Path, name: str) -> bool:
    path = job / "work" / f"{name}.pid"
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def _job_page(config: AppConfig, job: Path) -> str:
    source = None
    try:
        from maya_dub.contracts import SourceRecord

        source = read_record(job / "source.json", SourceRecord)
    except (OSError, ValueError):
        source = None
    paths = _stage_paths(job)
    try:
        status = inspect_job(job, **paths)
    except ValueError as error:
        status = None
        status_error = str(error)
    else:
        status_error = ""
    stage_rows = ""
    if status:
        stage_rows = "".join(
            f"<tr><td>{html.escape(stage.name)}</td><td>{html.escape(stage.status)}</td>"
            f"<td>{html.escape(stage.detail)}</td></tr>"
            for stage in status.stages
        )
    source_text = (
        f"<p>{html.escape(source.original_filename)} · "
        f"{source.media_duration_seconds:.2f} s · "
        f"excerpt {source.excerpt.start_seconds:.2f}–{source.excerpt.end_seconds:.2f} s</p>"
        if source
        else "<p>Source record missing or invalid.</p>"
    )
    pair = PAIRS.get((source.source_language, "en")) if source else None
    pair_notice = (
        f'<p class="notice">{html.escape(language_name(source.source_language))} → English '
        "is wired for evaluation but has no reviewed sample. Treat this dub as a "
        "technical evaluation, not production quality.</p>"
        if source and (pair is None or pair.status == "candidate")
        else ""
    )
    resumable = bool(
        os.environ.get("MAYA_ASR_MODEL_DIR")
        and os.environ.get("MAYA_ASR_MODEL_ID")
        and os.environ.get("MAYA_ASR_MODEL_REVISION")
        and os.environ.get("MAYA_TRANSLATION_MODEL_DIR")
        and os.environ.get("MAYA_TRANSLATION_MODEL_REVISION")
    )
    draft_note = (
        "Draft model paths are not configured."
        if not resumable
        else "Uses the configured local ASR and IndicTrans2 models."
    )
    draft_running = _pid_running(job, "resume-draft")
    separate_running = _pid_running(job, "separate")
    result_running = _pid_running(job, "resume-result")
    actions = f"""
<section><h2>Actions</h2>
<form method="post" action="/job/{job.name}/resume-draft">
<button type="submit"{" disabled" if not resumable or draft_running else ""}>
Run or resume draft</button>
</form>
<p class="muted">{draft_note}</p>
<form method="post" action="/job/{job.name}/separate">
<button type="submit"{" disabled" if separate_running else ""}>Separate background music</button>
</form>
<p class="muted">Local Demucs CPU separation; keep the music policy set to keep first.</p>
<h2>Retry from result</h2>
{_result_action(job, config, result_running)}
</section>"""
    refresh = draft_running or separate_running or result_running
    draft_log = _log_tail(job, "resume-draft") or "<p>No draft run yet.</p>"
    separation_log = _log_tail(job, "separate") or "<p>No separation run yet.</p>"
    result_log = _log_tail(job, "resume-result")
    latest = _latest_review(job)
    latest_rel = latest.relative_to(job).as_posix() if latest else ""
    review_section = (
        f"<section><h2>Latest review</h2>"
        f'<p><a href="/job/{job.name}/file/{latest_rel}">Open full review</a></p>'
        f'<iframe src="/job/{job.name}/file/{latest_rel}" '
        f'title="Latest review" style="width:100%;height:900px;border:1px solid #d7dfdf">'
        f"</iframe></section>"
        if latest
        else ""
    )
    body = f"""{source_text}
{pair_notice}
<section><h2>Stages</h2>
{f'<p class="muted">{html.escape(status_error)}</p>' if status_error else ""}
<table><thead><tr><th>Stage</th><th>Status</th><th>Detail</th></tr></thead>
<tbody>{stage_rows}</tbody></table>
<p><strong>Next:</strong> {html.escape(status.next_action) if status else "unknown"}</p></section>
{review_section}
<section><h2>Review revisions</h2>{_review_links(job)}</section>
<section><h2>Playback</h2>{_player_section(job, config)}
<h2>Download</h2>{_media_links(job)}</section>
<section><h2>Audio conditioning</h2>{_preprocess_html(job)}</section>
<section><h2>Strict slot failures</h2>{_slot_failures(job)}</section>
<section><h2>Background music</h2>{_policy_html(job)}</section>
{actions}
<section><h2>Draft log</h2>{draft_log}</section>
<section><h2>Separation log</h2>{separation_log}</section>
{f"<section><h2>Result log</h2>{result_log}</section>" if result_log else ""}
<p><a href="/">All jobs</a></p>"""
    return _page(f"Job {job.name}", body, refresh=refresh)


def _language_options() -> str:
    names: dict[str, str] = {}
    for pair in supported_pairs():
        names.setdefault(pair.source, language_name(pair.source))
    if not names:
        return '<option value="">No supported pair</option>'
    return "".join(
        f'<option value="{html.escape(code, quote=True)}">{html.escape(name)}</option>'
        for code, name in names.items()
    )


def _index_page(config: AppConfig) -> str:
    rows = "".join(
        f'<li><a href="/job/{job.name}">{html.escape(job.name)}</a></li>' for job in _jobs(config)
    )
    jobs = f"<ul>{rows}</ul>" if rows else "<p>No jobs yet.</p>"
    body = f"""
<section><h2>New job</h2>
<p>Choose a video with one speaker. Dubbing multiple speakers or overlapping
voices is not supported yet.</p>
<form method="post" action="/ingest" enctype="multipart/form-data">
<label for="video">Local video</label>
<input id="video" name="video" type="file" accept=".mp4,.mov,.mkv,.webm" required>
<label for="language">Source language</label>
<select id="language" name="language">{_language_options()}</select>
<label for="start">Excerpt start (seconds)</label>
<input id="start" name="start" type="number" step="0.01" min="0" value="0">
<label for="end">Excerpt end (blank = full video)</label>
<input id="end" name="end" type="number" step="0.01" min="0">
<label for="music">Background music</label>
<select id="music" name="background_music">
<option value="mute">Mute</option><option value="keep">Keep</option>
</select>
<button type="submit">Ingest video</button>
</form>
<p class="muted">Uploads stay on this machine. Target is English in this
build; the full product will let you choose any evaluated source→target pair
(for example Bengali→Hindi or Tamil→Telugu).</p></section>
<section><h2>Jobs</h2>{jobs}</section>"""
    return _page("Maya dub", body)


class Handler(BaseHTTPRequestHandler):
    server_version = "MayaDub/0.1"
    config: AppConfig

    def log_message(self, message: str, *args) -> None:  # noqa: A003
        sys.stderr.write(message % args + "\n")

    def _send_html(self, body: str, status: int = 200) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self, location: str) -> None:
        self.send_response(303)
        self.send_header("Location", location)
        self.end_headers()

    def _error(self, message: str, status: int = 400) -> None:
        self._send_html(
            _page("Error", f"<p>{html.escape(message)}</p><p><a href='/'>Back</a></p>"), status
        )

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/":
                self._send_html(_index_page(self.config))
                return
            if path.startswith("/artifact/"):
                self._serve_artifact(path[len("/artifact/") :])
                return
            if path.startswith("/job/"):
                parts = path.strip("/").split("/")
                job = _job_or_404(self.config, parts[1])
                if len(parts) == 2:
                    self._send_html(_job_page(self.config, job))
                    return
                if parts[2] == "file" and len(parts) > 3:
                    self._serve_file(job, "/".join(parts[3:]))
                    return
            self._error("not found", 404)
        except ValueError as error:
            self._error(str(error), 404)

    def do_POST(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/ingest":
                self._ingest()
                return
            if path.startswith("/job/"):
                parts = path.strip("/").split("/")
                job = _job_or_404(self.config, parts[1])
                if len(parts) == 3 and parts[2] == "music":
                    self._music(job)
                    return
                if len(parts) == 3 and parts[2] == "separate":
                    self._separate(job)
                    return
                if len(parts) == 3 and parts[2] == "resume-draft":
                    self._resume_draft(job)
                    return
                if len(parts) == 3 and parts[2] == "resume-result":
                    self._resume_result(job)
                    return
            self._error("not found", 404)
        except ValueError as error:
            self._error(str(error), 400)

    def _read_form(self) -> dict[str, str]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1024 * 1024:
            raise ValueError("invalid form body")
        body = self.rfile.read(length).decode("utf-8")
        return {key: values[-1] for key, values in parse_qs(body).items()}

    def _music(self, job: Path) -> None:
        fields = self._read_form()
        music = fields.get("music")
        if music not in {"keep", "mute"}:
            raise ValueError("choose keep or mute")
        gain = float(fields.get("gain_db") or 0)
        ducking = fields.get("ducking") == "1"
        write_background_policy(job, music, gain_db=gain, ducking=ducking, replace=True)
        self._redirect(f"/job/{job.name}")

    def _spawn(self, job: Path, name: str, arguments: list[str]) -> None:
        work = job / "work"
        work.mkdir(parents=True, exist_ok=True)
        log_path = work / f"{name}.log"
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from maya_dub.cli import main; raise SystemExit(main())",
                    *arguments,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=Path.cwd(),
            )
        (work / f"{name}.pid").write_text(str(process.pid), encoding="utf-8")

    def _separate(self, job: Path) -> None:
        policy = load_background_policy(job)
        if policy is None or policy.music != "keep":
            raise ValueError("set the music policy to keep first")
        self._spawn(
            job,
            "separate",
            [
                "separate-background",
                str(job),
                str(job / "work" / "music"),
                "--model",
                "htdemucs",
                "--device",
                "cpu",
            ],
        )
        self._redirect(f"/job/{job.name}")

    def _resume_draft(self, job: Path) -> None:
        keys = (
            "MAYA_ASR_MODEL_DIR",
            "MAYA_ASR_MODEL_ID",
            "MAYA_ASR_MODEL_REVISION",
            "MAYA_TRANSLATION_MODEL_DIR",
            "MAYA_TRANSLATION_MODEL_REVISION",
        )
        if not all(os.environ.get(key) for key in keys):
            raise ValueError("draft model paths are not configured")
        self._spawn(
            job,
            "resume-draft",
            [
                "resume-draft",
                str(job),
                str(job / "work"),
                "--asr-model-dir",
                os.environ["MAYA_ASR_MODEL_DIR"],
                "--asr-model-id",
                os.environ["MAYA_ASR_MODEL_ID"],
                "--asr-model-revision",
                os.environ["MAYA_ASR_MODEL_REVISION"],
                "--translation-model-dir",
                os.environ["MAYA_TRANSLATION_MODEL_DIR"],
                "--translation-model-revision",
                os.environ["MAYA_TRANSLATION_MODEL_REVISION"],
            ],
        )
        self._redirect(f"/job/{job.name}")

    def _resume_result(self, job: Path) -> None:
        fields = self._read_form()
        try:
            max_speed = float(fields.get("max_speed") or "1.5")
        except ValueError as error:
            raise ValueError("maximum speed must be a number between 1 and 1.5") from error
        if not 1.0 <= max_speed <= 1.5:
            raise ValueError("maximum speed must be between 1 and 1.5")
        bundles = _result_bundles(job, self.config)
        if not bundles:
            raise ValueError("no returned synthesis result for this job")
        if _pid_running(job, "resume-result"):
            raise ValueError("a result resume is already running")
        bundle = bundles[0]
        work = self.config.artifacts_dir.resolve() / "runs" / job.name / "result"
        work.mkdir(parents=True, exist_ok=True)
        arguments = [
            "resume-result",
            str(job),
            str(bundle["request"]),
            str(bundle["result"]),
            str(work),
            "--max-speed",
            f"{max_speed:g}",
            "--speaker-scope",
            "speaker 1",
        ]
        if fields.get("strict_slots") == "1":
            arguments.append("--strict-slots")
        if load_background_policy(job) is not None:
            arguments += ["--policy", str(job)]
            music = _music_stem(job)
            if music is not None:
                arguments += ["--music", str(music)]
        self._spawn(job, "resume-result", arguments)
        self._redirect(f"/job/{job.name}")

    def _ingest(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError("upload is empty or too large")
        body = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: "
            + content_type.encode("latin-1")
            + b"\r\nMIME-Version: 1.0\r\n\r\n"
            + body
        )
        if not message.is_multipart():
            raise ValueError("expected a multipart upload")
        fields: dict[str, str] = {}
        upload: tuple[str, bytes] | None = None
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename:
                upload = (filename, payload)
            elif name:
                fields[name] = payload.decode("utf-8", errors="replace")
        if upload is None:
            raise ValueError("choose a video file")
        filename, data = upload
        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".mov", ".mkv", ".webm"}:
            raise ValueError("supported video types are mp4, mov, mkv and webm")
        language = fields.get("language") or "hi"
        require_pair(language, "en")
        upload_root = self.config.artifacts_dir / ".uploads"
        upload_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix="upload-", dir=upload_root))
        try:
            source = temporary / (Path(filename).name or f"source{suffix}")
            source.write_bytes(data)
            metadata, _ = inspect_media(source, self.config)
            start = float(fields.get("start") or 0)
            end_text = fields.get("end") or ""
            end = float(end_text) if end_text else metadata.duration_seconds
            if start < 0 or end <= start or end > metadata.duration_seconds:
                raise ValueError("excerpt must be ordered and inside the video")
            job, _ = ingest_video(
                source,
                self.config,
                language=language,
                speaker_count=1,
                excerpt=Interval(start_seconds=start, end_seconds=end),
            )
            music = fields.get("background_music")
            if music in {"keep", "mute"}:
                write_background_policy(job, music)
            self._redirect(f"/job/{job.name}")
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def _serve_file(self, job: Path, relative: str) -> None:
        path = (job / relative).resolve()
        if not path.is_relative_to(job.resolve()) or not path.is_file():
            self._error("file not found", 404)
            return
        self._serve_path(path)

    def _serve_artifact(self, relative: str) -> None:
        root = self.config.artifacts_dir.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            self._error("file not found", 404)
            return
        self._serve_path(path)

    def _serve_path(self, path: Path) -> None:
        size = path.stat().st_size
        start = 0
        end = size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            value = range_header[6:].split(",")[0]
            left, _, right = value.partition("-")
            if left:
                start = int(left)
            if right:
                end = min(int(right), size - 1)
            status = 206
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header(
            "Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        )
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = length
            while remaining > 0:
                chunk = stream.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def make_server(
    config: AppConfig, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    handler = type("ConfiguredHandler", (Handler,), {"config": config})
    return ThreadingHTTPServer((host, port), handler)


def serve(config: AppConfig, host: str = "127.0.0.1", port: int = 8765) -> None:
    server = make_server(config, host, port)
    print(f"Maya dub web app: http://{host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
