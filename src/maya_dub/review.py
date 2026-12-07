"""Immutable local input-review revisions and explicit approval receipts."""

import html
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from maya_dub.bundles.io import describe_audio, describe_file, read_record, write_record_new
from maya_dub.contracts import (
    Identifier,
    ReviewInputs,
    ReviewRecord,
    Sha256,
    SourceRecord,
    Text,
    Versioned,
    canonical_bytes,
    digest,
)
from maya_dub.languages import language_name
from maya_dub.media import IngestRecord


class ReviewSnapshot(Versioned):
    revision_id: Identifier
    inputs_digest: Sha256
    inputs: ReviewInputs
    issues: list[Text]
    preparation_notes: list[Text]


class ReviewEdits(Versioned):
    base_inputs_digest: Sha256
    inputs: ReviewInputs
    review_notes: str


def _validate_local_inputs(job: Path, inputs: ReviewInputs) -> IngestRecord:
    source = read_record(job / "source.json", SourceRecord)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if source != inputs.source or ingest.source != source or job.name != inputs.job_id:
        raise ValueError("review must use this job's immutable source")
    for asset in (ingest.source_copy, ingest.preview):
        if describe_file(job, asset.path) != asset:
            raise ValueError("source/preview changed after ingestion")
    if describe_audio(job, inputs.reference.audio.path) != inputs.reference.audio:
        raise ValueError("reference changed or metadata differs")
    return ingest


def prepare_review(job: Path, inputs: ReviewInputs, *, issues: list[str], notes: list[str]) -> Path:
    inputs = ReviewInputs.model_validate_json(canonical_bytes(inputs))
    ingest = _validate_local_inputs(job, inputs)
    revision_id = f"review-{uuid4().hex}"
    snapshot = ReviewSnapshot(
        schema_version="1.0",
        revision_id=revision_id,
        inputs_digest=digest(inputs),
        inputs=inputs,
        issues=issues,
        preparation_notes=notes,
    )
    revision = job / "reviews" / revision_id
    revision.mkdir(parents=True)
    write_record_new(revision / "snapshot.json", snapshot)
    # Retain discrete contracts as well as the self-contained review snapshot.
    for name in ("transcript", "segments", "translation", "reference"):
        write_record_new(revision / f"{name}.json", getattr(inputs, name))
    (revision / "review.html").write_text(_render(snapshot, ingest), encoding="utf-8")
    return revision


def load_snapshot(job: Path, revision: Path) -> ReviewSnapshot:
    if revision.resolve().parent != (job / "reviews").resolve():
        raise ValueError("review revision must belong to this job")
    snapshot = read_record(revision / "snapshot.json", ReviewSnapshot)
    if snapshot.revision_id != revision.name or snapshot.inputs_digest != digest(snapshot.inputs):
        raise ValueError("review snapshot digest/identity mismatch")
    _validate_local_inputs(job, snapshot.inputs)
    for name in ("transcript", "segments", "translation", "reference"):
        record = read_record(revision / f"{name}.json", type(getattr(snapshot.inputs, name)))
        if record != getattr(snapshot.inputs, name):
            raise ValueError(f"review {name} differs from snapshot")
    return snapshot


def apply_review_edits(job: Path, revision: Path, edits: ReviewEdits) -> Path:
    snapshot = load_snapshot(job, revision)
    if edits.base_inputs_digest != snapshot.inputs_digest:
        raise ValueError("corrections belong to a different review revision")
    return prepare_review(
        job,
        edits.inputs,
        issues=snapshot.issues,
        notes=[
            *snapshot.preparation_notes,
            f"Corrections imported from {snapshot.revision_id}.",
            edits.review_notes or "No additional correction notes.",
        ],
    )


def approve_review(
    job: Path, revision: Path, *, expected_digest: str, reviewer: str, notes: list[str]
) -> ReviewRecord:
    """Call only after actual human approval; rendering/exporting a page never approves it."""
    snapshot = load_snapshot(job, revision)
    if expected_digest != snapshot.inputs_digest:
        raise ValueError("approval digest differs from displayed input revision")
    inputs = snapshot.inputs
    review = ReviewRecord(
        schema_version="1.0",
        job_id=inputs.job_id,
        source_sha256=inputs.source.source_sha256,
        **{
            f"{name}_digest": digest(getattr(inputs, name))
            for name in ("transcript", "segments", "translation", "reference")
        },
        status="approved",
        reviewer=reviewer,
        reviewed_at=datetime.now(UTC),
        notes=notes,
    )
    write_record_new(revision / "review.json", review)
    return review


def _render(snapshot: ReviewSnapshot, ingest: IngestRecord) -> str:
    inputs = snapshot.inputs
    escape = html.escape
    payload = json.dumps(
        {
            "schema_version": "1.0",
            "base_inputs_digest": snapshot.inputs_digest,
            "inputs": inputs.model_dump(mode="json"),
            "review_notes": "",
        },
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    issues = "".join(f"<li>{escape(issue)}</li>" for issue in snapshot.issues)
    if not issues:
        issues = "<li>Check every passage and the reference before approval.</li>"
    source_lang = escape(inputs.source.source_language)
    passages = "".join(
        f'<article><label for="source-{index}">Source passage {index + 1} · '
        f"{passage.start_seconds:.2f}–{passage.end_seconds:.2f}s</label>"
        f'<textarea id="source-{index}" lang="{source_lang}" '
        f'data-kind="source" data-index="{index}">'
        f"{escape(passage.text)}</textarea></article>"
        for index, passage in enumerate(inputs.transcript.passages)
    )
    translations = {
        item.segment_id: (index, item.text, item.compact_text)
        for index, item in enumerate(inputs.translation.translations)
    }
    cards = []
    for index, segment in enumerate(inputs.segments.segments):
        translation_index, text, compact_text = translations[segment.segment_id]
        compact_review = (
            "<label>Compact alternative for synthesis</label>"
            f'<p class="compact-text">{escape(compact_text)}</p>'
            '<p class="muted">Check that this alternative preserves the source meaning. '
            "It may be spoken instead of the primary passage if needed for timing.</p>"
            if compact_text is not None
            else ""
        )
        cards.append(
            f'<article><div class="passage-head"><h3>Passage {index + 1}</h3>'
            f'<button class="seek secondary" data-seek-index="{index}" '
            f'data-start="{segment.start_seconds}" '
            f'data-end="{segment.end_seconds}">Play original passage</button></div>'
            f'<p class="muted">{segment.start_seconds:.2f}–{segment.end_seconds:.2f}s · '
            f"{segment.available_seconds:.2f}s available</p>"
            f'<label for="start-{index}">Start (original video seconds)</label>'
            f'<input id="start-{index}" type="number" step="0.001" min="0" '
            f'data-segment="{index}" data-field="start_seconds" value="{segment.start_seconds}">'
            f'<label for="end-{index}">Source speech end (seconds)</label>'
            f'<input id="end-{index}" type="number" step="0.001" min="0" '
            f'data-segment="{index}" data-field="end_seconds" value="{segment.end_seconds}">'
            f'<label for="slot-{index}">Slot end (seconds)</label>'
            f'<input id="slot-{index}" type="number" step="0.001" min="0" '
            f'data-segment="{index}" data-field="slot_end_seconds" '
            f'value="{segment.slot_end_seconds}">'
            f'<label for="target-{index}">Proposed English</label>'
            f'<textarea id="target-{index}" '
            f'lang="{escape(inputs.translation.target_language)}" data-kind="target" '
            f'data-index="{translation_index}">{escape(text)}</textarea>'
            f"{compact_review}</article>"
        )
    reference = inputs.reference
    video_url = quote("../../" + ingest.preview.path, safe="/")
    reference_url = quote("../../" + reference.audio.path, safe="/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file:;
style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; img-src 'none'">
<title>Dubbing input review</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f4ef;color:#172d3a;
font:16px/1.55 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:32px 24px}}
h1{{font-size:clamp(28px,4vw,42px);line-height:1.15;margin:12px 0}}h2{{margin:26px 0 12px}}
h3,p{{margin:8px 0}}.muted{{color:#526573;font-size:14px}}.badge{{display:inline-block;
background:#ffebbc;color:#644a0d;border-radius:20px;padding:4px 12px;font-weight:650}}
.layout{{display:grid;grid-template-columns:1fr 1fr;gap:24px;align-items:start}}
section,article,.notice{{background:#fff;border:1px solid #d7dfdf;border-radius:12px;
padding:20px;margin:16px 0}}article{{padding:16px}}.notice{{background:#fff8e8}}
video,audio{{width:100%;display:block;margin:12px 0}}video{{border-radius:8px;background:#12232e}}
textarea{{width:100%;padding:12px;margin:8px 0;min-height:96px;border:1px solid #94a4ae;
border-radius:6px;font:inherit;color:inherit;background:#fff;resize:vertical}}
input[type=number]{{width:100%;padding:8px;font:inherit}}
label{{display:block;font-weight:600}}button{{border:0;border-radius:7px;padding:11px 16px;
background:#145e62;color:#fff;font:inherit;cursor:pointer}}button:focus-visible,
textarea:focus-visible{{outline:3px solid #d48b17;outline-offset:3px}}
.secondary{{background:#e8f1f1;color:#16494d;font-size:14px}}.passage-head{{display:flex;
align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}}
ul{{padding-left:22px}}details summary{{cursor:pointer;font-weight:650}}#status{{min-height:26px}}
@media(max-width:780px){{.layout{{grid-template-columns:1fr}}main{{padding:20px 14px}}}}
</style></head><body><main>
<span class="badge">Input review required</span><h1>Review the first dubbing excerpt</h1>
<p>{escape(inputs.source.original_filename)}</p>
<p class="muted">{escape(language_name(inputs.source.source_language))} →
{escape(language_name(inputs.translation.target_language))} ·
{inputs.source.excerpt.duration_seconds:.2f}s ·
{len(inputs.segments.segments)} passages · original timeline
{inputs.source.excerpt.start_seconds:.2f}–{inputs.source.excerpt.end_seconds:.2f}s</p>
<div class="notice"><strong>Check these before synthesis</strong><ul>{issues}</ul>
<p>No target-language speech has been generated. The proposed dub will use a speech-only
replacement track. Review source wording, target meaning, passage cuts, and the exact reference.</p>
</div><div class="layout"><div><section><h2>Original excerpt</h2>
<video id="original" controls preload="metadata" src="{video_url}"></video>
<p class="muted">Original speech. Excerpt player starts at local 0; passage times refer
to the full source video.</p><h2>Voice reference · {reference.audio.duration_seconds:.2f}s</h2>
<audio controls preload="metadata" src="{reference_url}"></audio>
<p class="muted">Original time {reference.source_interval.start_seconds:.2f}–
{reference.source_interval.end_seconds:.2f}s. Check one clear speaker,
complete words, and transcript.</p>
<label for="reference-text">Exact reference transcript</label><textarea id="reference-text"
lang="{escape(reference.language)}" data-kind="reference">{escape(reference.transcript)}</textarea>
<details><summary>Source transcript</summary>{passages}</details></section></div>
<div><h2>Proposed English passages</h2>{"".join(cards)}</div></div>
<section><h2>Save corrections</h2><label for="review-notes">Review notes</label>
<textarea id="review-notes"
placeholder="Note wording, timing, reference, or audio concerns."></textarea>
<p>Changes stay on this page until downloaded. Downloaded corrections require import;
they do not record approval. Approval is recorded separately after your review.</p>
<button id="download">Download corrections</button><p id="status" role="status"></p>
</section><script type="application/json" id="review-data">{payload}</script><script>
const original = document.getElementById('original');
let stopAt = null;
document.querySelectorAll('.seek').forEach(button => button.addEventListener('click', () => {{
 const i = button.dataset.seekIndex;
 const start = document.getElementById('start-' + i).value;
 const end = document.getElementById('end-' + i).value;
 if (start.trim() === '' || end.trim() === '' || !Number.isFinite(Number(start)) ||
     !Number.isFinite(Number(end)) || Number(end) <= Number(start)) {{
  document.getElementById('status').textContent = 'Enter a valid passage start and end.'; return;
 }}
 original.currentTime = Number(start) - {inputs.source.excerpt.start_seconds};
 stopAt = Number(end) - {inputs.source.excerpt.start_seconds};
 original.play().catch(() => {{document.getElementById('status').textContent =
 'Use the original player controls to start playback.';}});
}}));
original.addEventListener('timeupdate', () => {{
 if(stopAt !== null && original.currentTime >= stopAt)
 {{original.pause(); stopAt = null;}}}});
document.getElementById('download').addEventListener('click', () => {{
 const edits = JSON.parse(document.getElementById('review-data').textContent);
 document.querySelectorAll('textarea[data-kind]').forEach(field => {{
  const index = Number(field.dataset.index);
  if(field.dataset.kind === 'source') edits.inputs.transcript.passages[index].text = field.value;
  if(field.dataset.kind === 'target')
   edits.inputs.translation.translations[index].text = field.value;
  if(field.dataset.kind === 'reference') edits.inputs.reference.transcript = field.value;
 }});
 for (const field of document.querySelectorAll('input[data-segment]')) {{
  if (field.value.trim() === '' || !Number.isFinite(Number(field.value))) {{
   document.getElementById('status').textContent = 'Enter valid timing values before downloading.';
   return;
  }}
  const segment = edits.inputs.segments.segments[Number(field.dataset.segment)];
  segment[field.dataset.field] = Number(field.value);
 }}
 edits.review_notes = document.getElementById('review-notes').value;
 const url = URL.createObjectURL(new Blob([JSON.stringify(edits, null, 2)],
 {{type:'application/json'}}));
 const link = document.createElement('a'); link.href = url;
 link.download = 'review-corrections.json'; link.click();
 setTimeout(() => URL.revokeObjectURL(url), 1000);
 document.getElementById('status').textContent =
  'Corrections downloaded. Approval remains pending.';
}});
</script></main></body></html>"""
