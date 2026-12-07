"""Build offline review pages and package approved video for delivery."""

import html
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import Contract, FileAsset, Identifier, Sha256, Versioned, digest
from maya_dub.media import IngestRecord
from maya_dub.subtitles import CAPTION_SCRIPT, CAPTION_STYLE, SubtitleCue, caption_player, parse_srt
from maya_dub.timeline import TimelineTrack, assemble_track
from maya_dub.video_preview import VideoPreview

Rating = Literal["unreviewed", "good", "needs_work"]


class SegmentFeedback(Contract):
    segment_id: Identifier
    rating: Rating
    notes: str


class DubFeedback(Versioned):
    record_type: Literal["maya_dub_review_feedback"]
    package_digest: Sha256
    request_digest: Sha256
    preview_digest: Sha256
    content: Rating
    accent: Rating
    speaker_identity: Rating
    texture: Rating
    delivery: Rating
    synchronization: Rating
    notes: str
    segments: list[SegmentFeedback]


class DubReviewPackage(Versioned):
    record_type: Literal["maya_dub_review_package"]
    job_id: Identifier
    attempt_id: Identifier
    request_digest: Sha256
    result_digest: Sha256
    timeline_digest: Sha256
    preview_digest: Sha256
    segment_ids: list[Identifier]
    original: FileAsset
    dub: FileAsset
    reference: FileAsset
    subtitles: FileAsset
    timing_review_required: bool
    feedback_is_approval: Literal[False]


class DubApproval(Versioned):
    record_type: Literal["maya_dub_review_approval"] = "maya_dub_review_approval"
    package_digest: Sha256
    request_digest: Sha256
    preview_digest: Sha256
    status: Literal["approved"] = "approved"
    reviewer: str
    reviewed_at: datetime
    notes: list[str]


def _copy_checked(root: Path, asset: FileAsset, destination: Path, name: str) -> FileAsset:
    expected = FileAsset.model_validate(asset.model_dump(include=FileAsset.model_fields.keys()))
    if describe_file(root, asset.path) != expected:
        raise ValueError(f"review input differs: {asset.path}")
    source = contained_file(root, asset.path)
    with source.open("rb") as src, (destination / name).open("xb") as dst:
        shutil.copyfileobj(src, dst)
    copied = describe_file(destination, name)
    if copied.sha256 != asset.sha256 or copied.size_bytes != asset.size_bytes:
        raise ValueError("review media changed while copying")
    return copied


def _render(
    package: DubReviewPackage,
    request,
    timeline: TimelineTrack,
    note: str = "",
    cues: list[SubtitleCue] | None = None,
) -> str:
    escape = html.escape
    dub_player = caption_player(
        "dub.mp4",
        cues or [],
        video_id="dub",
        download="subtitles.en.srt",
        video_download="dub.mp4",
    )
    draft = DubFeedback(
        schema_version="1.0",
        record_type="maya_dub_review_feedback",
        package_digest=digest(package),
        request_digest=package.request_digest,
        preview_digest=package.preview_digest,
        content="unreviewed",
        accent="unreviewed",
        speaker_identity="unreviewed",
        texture="unreviewed",
        delivery="unreviewed",
        synchronization="unreviewed",
        notes="",
        segments=[
            SegmentFeedback(segment_id=value, rating="unreviewed", notes="")
            for value in package.segment_ids
        ],
    )
    payload = json.dumps(draft.model_dump(mode="json"), ensure_ascii=False).replace("<", "\\u003c")
    categories = [
        ("content", "Words and meaning"),
        ("accent", "Accent"),
        ("speaker_identity", "Speaker identity"),
        ("texture", "Voice texture"),
        ("delivery", "Delivery"),
        ("synchronization", "Synchronization"),
    ]
    options = (
        '<option value="unreviewed">Not reviewed</option>'
        '<option value="good">Good</option>'
        '<option value="needs_work">Needs work</option>'
    )
    ratings = "".join(
        f'<label for="rating-{key}">{label}</label>'
        f'<select id="rating-{key}" data-rating="{key}">{options}</select>'
        for key, label in categories
    )
    segments = {segment.segment_id: segment for segment in request.segments.segments}
    cards = []
    for index, placement in enumerate(timeline.placements):
        segment = segments[placement.segment_id]
        local_start = placement.excerpt_start_sample / timeline.sample_rate
        dub_end = placement.excerpt_end_sample / timeline.sample_rate
        orig_end = segment.end_seconds - timeline.timeline.start_seconds
        cards.append(f'''<article><h3>Passage {index + 1}</h3><p>{escape(placement.text)}</p>
<p class="muted">Source {segment.start_seconds:.2f}–{segment.end_seconds:.2f}s ·
Dub {local_start:.2f}–{dub_end:.2f}s from excerpt start</p>
<button class="play" data-player="original" data-start="{local_start:.6f}"
data-end="{orig_end:.6f}">Play original passage</button>
<button class="play" data-player="dub" data-start="{local_start:.6f}"
data-end="{dub_end:.6f}">Play dubbed passage</button>
<label for="segment-rating-{index}">Passage {index + 1} assessment</label>
<select id="segment-rating-{index}" data-segment-rating="{index}">{options}</select>
<label for="segment-note-{index}">Passage {index + 1} notes</label>
<textarea id="segment-note-{index}" data-segment-note="{index}"></textarea></article>''')
    warning = (
        "Timing gaps require review."
        if package.timing_review_required
        else "Timing fit alone does not establish synchronization."
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file:;
style-src 'unsafe-inline';
script-src 'unsafe-inline'; connect-src 'none'">
<title>Dub review</title><style>
{CAPTION_STYLE}
*{{box-sizing:border-box}}body{{margin:0;background:#f5f4ef;color:#172d3a;
font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:24px}}
.players{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
section,article{{background:white;border:1px solid #d7dfdf;border-radius:10px;
padding:18px;margin:14px 0}}
video,audio{{width:100%;background:#172d3a}}label{{display:block;margin-top:12px;font-weight:600}}
select,textarea{{width:100%;font:inherit;padding:8px}}textarea{{min-height:70px}}
button{{font:inherit;background:#145e62;color:white;border:0;border-radius:6px;padding:9px;
margin:5px 5px 5px 0}}
.muted{{color:#526573}}@media(max-width:750px){{.players{{grid-template-columns:1fr}}}}
</style></head><body><main><h1>Review the dubbed excerpt</h1>
<p>Diagnostic preview · {escape(warning)} Review words, voice and timing against the picture.</p>
{f'<p class="muted">{escape(note)}</p>' if note else ""}
<div class="players"><section><h2>Original excerpt</h2>
<video id="original" controls preload="metadata" src="original.mp4"></video>
<p><a class="muted" href="original.mp4" download>Download original MP4</a></p>
</section>
<section><h2>Dubbed excerpt</h2>{dub_player}
</section></div>
<section><h2>Speaker reference</h2><audio controls preload="metadata" src="reference.wav"></audio>
</section>
<section><h2>Passages</h2>{"".join(cards)}</section><section><h2>Overall feedback</h2>{ratings}
<label for="notes">Notes</label><textarea id="notes"></textarea>
<p>Download feedback to save your observations. Downloading does not approve the dub.</p>
<button id="download">Download feedback</button><p id="status" role="status"></p></section>
<script type="application/json" id="feedback-data">{payload}</script><script>
const stopAt = {{original: null, dub: null}};
for (const id of ['original','dub']) {{ const player = document.getElementById(id);
player.addEventListener('timeupdate', () => {{
if(stopAt[id] !== null && player.currentTime >= stopAt[id])
{{player.pause(); stopAt[id] = null;}} }}); }}
document.querySelectorAll('.play').forEach(button => button.addEventListener('click', () => {{
const id = button.dataset.player, player = document.getElementById(id);
const other = document.getElementById(id === 'original' ? 'dub' : 'original');
other.pause(); player.currentTime = Number(button.dataset.start);
stopAt[id] = Number(button.dataset.end);
player.play().catch(() => {{document.getElementById('status').textContent =
'Use the player controls to start playback.';}});
}}));
document.getElementById('download').addEventListener('click', () => {{
const data = JSON.parse(document.getElementById('feedback-data').textContent);
document.querySelectorAll('[data-rating]').forEach(el => {{data[el.dataset.rating] = el.value;}});
document.querySelectorAll('[data-segment-rating]').forEach(el => {{
data.segments[Number(el.dataset.segmentRating)].rating = el.value;}});
document.querySelectorAll('[data-segment-note]').forEach(el => {{
data.segments[Number(el.dataset.segmentNote)].notes = el.value;}});
data.notes = document.getElementById('notes').value;
const url = URL.createObjectURL(
new Blob([JSON.stringify(data, null, 2)], {{type:'application/json'}}));
const link = document.createElement('a'); link.href = url;
link.download = 'dub-feedback.json'; link.click();
setTimeout(() => URL.revokeObjectURL(url), 1000); document.getElementById('status').textContent =
'Feedback downloaded; the dub has not been approved.';
}});
</script>{CAPTION_SCRIPT}</main></body></html>"""


def _read_preview(preview_root: Path):
    data = json.loads((preview_root / "preview.json").read_text())
    record_type = data.get("record_type")
    if record_type == "maya_fitted_result_video_preview":
        from maya_dub.result_fit import FittedResultVideoPreview

        return read_record(preview_root / "preview.json", FittedResultVideoPreview)
    if record_type == "maya_video_preview":
        return read_record(preview_root / "preview.json", VideoPreview)
    raise ValueError("unsupported preview record type")


def prepare_dub_review(
    job: Path,
    request_root: Path,
    result_root: Path,
    track_root: Path,
    preview_root: Path,
    destination: Path,
    *,
    plan_path: Path | None = None,
    fit_roots: list[Path] | None = None,
) -> DubReviewPackage:
    from maya_dub.background import read_timeline_track
    from maya_dub.result_fit import FittedResultTimelineTrack, assemble_fitted_result_track

    fits = list(fit_roots or [])
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root)
    ingest = read_record(job / "ingest.json", IngestRecord)
    timeline = read_timeline_track(track_root)
    preview = _read_preview(preview_root)
    if job.name != request.job_id or ingest.source != request.source:
        raise ValueError("review job differs from synthesis source")
    if preview.request_digest != digest(request) or preview.timeline_digest != digest(timeline):
        raise ValueError("preview request/timeline identity differs")
    if preview.input_picture != ingest.preview:
        raise ValueError("preview picture differs from ingested source")
    if describe_audio(track_root, timeline.track.path) != timeline.track:
        raise ValueError("review track changed")
    for root in (job, request_root, result_root, track_root, preview_root, *fits):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("review output must not modify input directories")
    with tempfile.TemporaryDirectory(prefix="maya-review-verify-") as temp:
        if isinstance(timeline, FittedResultTimelineTrack):
            if plan_path is None:
                raise ValueError("fitted review requires its plan and fit receipts")
            rebuilt = assemble_fitted_result_track(
                request_root, result_root, plan_path, fits, Path(temp) / "track"
            )
        else:
            if plan_path is not None or fits:
                raise ValueError("natural review does not accept a fit plan")
            rebuilt = assemble_track(request, result_root, Path(temp) / "track")
        if rebuilt != timeline:
            raise ValueError("timeline differs from validated result")
    destination.mkdir(parents=True, exist_ok=False)
    original = _copy_checked(job, ingest.preview, destination, "original.mp4")
    dub = _copy_checked(preview_root, preview.video, destination, "dub.mp4")
    reference = _copy_checked(request_root, request.reference.audio, destination, "reference.wav")
    subtitles = _copy_checked(preview_root, preview.subtitles, destination, "subtitles.en.srt")
    if subtitles.sha256 != timeline.subtitles.sha256:
        raise ValueError("preview subtitles differ from timeline")
    package = DubReviewPackage(
        schema_version="1.0",
        record_type="maya_dub_review_package",
        job_id=request.job_id,
        attempt_id=request.attempt_id,
        request_digest=digest(request),
        result_digest=digest(result),
        timeline_digest=digest(timeline),
        preview_digest=digest(preview),
        segment_ids=[segment.segment_id for segment in request.segments.segments],
        original=original,
        dub=dub,
        reference=reference,
        subtitles=subtitles,
        timing_review_required=preview.timing_review_required,
        feedback_is_approval=False,
    )
    cues = parse_srt((destination / "subtitles.en.srt").read_text(encoding="utf-8"))
    (destination / "review.html").write_text(
        _render(package, request, timeline, cues=cues), encoding="utf-8"
    )
    write_record_new(destination / "package.json", package)
    return package


def import_dub_feedback(package_root: Path, feedback_file: Path, destination: Path) -> DubFeedback:
    package = read_record(package_root / "package.json", DubReviewPackage)
    for asset in (package.original, package.dub, package.reference, package.subtitles):
        if describe_file(package_root, asset.path) != asset:
            raise ValueError("review package media changed")
    feedback = read_record(feedback_file, DubFeedback)
    if (
        feedback.package_digest != digest(package)
        or feedback.request_digest != package.request_digest
        or feedback.preview_digest != package.preview_digest
    ):
        raise ValueError("feedback belongs to a different review package")
    ids = [item.segment_id for item in feedback.segments]
    if len(ids) != len(set(ids)) or set(ids) != set(package.segment_ids):
        raise ValueError("feedback segment IDs differ from the review package")
    if destination.resolve().is_relative_to(package_root.resolve()):
        raise ValueError("feedback output must not modify review package")
    write_record_new(destination, feedback)
    return feedback


def approve_dub_review(
    package_root: Path,
    *,
    expected_digest: str,
    reviewer: str,
    notes: list[str],
) -> DubApproval:
    """Record explicit human approval after listening; feedback alone never approves."""
    package = read_record(package_root / "package.json", DubReviewPackage)
    if expected_digest != digest(package):
        raise ValueError("approval digest differs from the displayed review package")
    for asset in (package.original, package.dub, package.reference, package.subtitles):
        if describe_file(package_root, asset.path) != asset:
            raise ValueError("review package media changed before approval")
    path = package_root / "approval.json"
    if path.exists():
        raise ValueError("review package already has an approval")
    approval = DubApproval(
        schema_version="1.0",
        package_digest=digest(package),
        request_digest=package.request_digest,
        preview_digest=package.preview_digest,
        reviewer=reviewer,
        reviewed_at=datetime.now(UTC),
        notes=notes,
    )
    write_record_new(path, approval)
    return approval


def prepare_fitted_dub_review(
    job: Path,
    mixed_root: Path,
    track_root: Path,
    preview_root: Path,
    fit_roots: list[Path],
    destination: Path,
) -> DubReviewPackage:
    """Prepare a review bound to the actual mixed result and fitted track."""
    from maya_dub.retry_worker import validate_mixed_result
    from maya_dub.timeline import MixedTimelineTrack, assemble_fitted_mixed_track
    from maya_dub.video_preview import FittedMixedVideoPreview

    for root in (job, mixed_root, track_root, preview_root, *fit_roots):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("review output must not modify input directories")
    manifest = validate_mixed_result(mixed_root)
    request_root = mixed_root / "target_request"
    request = validate_request_bundle(request_root)
    ingest = read_record(job / "ingest.json", IngestRecord)
    timeline = read_record(track_root / "timeline.json", MixedTimelineTrack)
    preview = read_record(preview_root / "preview.json", FittedMixedVideoPreview)
    if job.name != request.job_id or ingest.source != request.source:
        raise ValueError("review job differs from synthesis source")
    if (
        preview.request_digest != digest(request)
        or preview.timeline_digest != digest(timeline)
        or preview.mixed_manifest_digest != digest(manifest)
        or preview.input_picture != ingest.preview
        or preview.fit_receipts_sha256 != describe_file(track_root, "fit-receipts.json").sha256
    ):
        raise ValueError("fitted preview identity differs from its inputs")
    if describe_file(job, ingest.source_copy.path) != ingest.source_copy:
        raise ValueError("source snapshot changed")
    if describe_audio(track_root, timeline.track.path) != timeline.track:
        raise ValueError("review track changed")
    with tempfile.TemporaryDirectory(prefix="maya-fitted-review-verify-") as temp:
        rebuilt_root = Path(temp) / "track"
        rebuilt = assemble_fitted_mixed_track(mixed_root, fit_roots, rebuilt_root)
        if (
            rebuilt != timeline
            or describe_file(rebuilt_root, "fit-receipts.json")
            != describe_file(track_root, "fit-receipts.json")
            or describe_file(track_root, timeline.subtitles.path) != timeline.subtitles
        ):
            raise ValueError("fitted track or receipts differ from verified inputs")
    destination.mkdir(parents=True, exist_ok=False)
    original = _copy_checked(job, ingest.preview, destination, "original.mp4")
    dub = _copy_checked(preview_root, preview.video, destination, "dub.mp4")
    reference = _copy_checked(request_root, request.reference.audio, destination, "reference.wav")
    subtitles = _copy_checked(preview_root, preview.subtitles, destination, "subtitles.en.srt")
    if subtitles.sha256 != timeline.subtitles.sha256:
        raise ValueError("preview subtitles differ from timeline")
    package = DubReviewPackage(
        schema_version="1.0",
        record_type="maya_dub_review_package",
        job_id=request.job_id,
        attempt_id=request.attempt_id,
        request_digest=digest(request),
        result_digest=digest(manifest),
        timeline_digest=digest(timeline),
        preview_digest=digest(preview),
        segment_ids=[segment.segment_id for segment in request.segments.segments],
        original=original,
        dub=dub,
        reference=reference,
        subtitles=subtitles,
        timing_review_required=preview.timing_review_required,
        feedback_is_approval=False,
    )
    cues = parse_srt((destination / "subtitles.en.srt").read_text(encoding="utf-8"))
    (destination / "review.html").write_text(
        _render(package, request, timeline, cues=cues), encoding="utf-8"
    )
    write_record_new(destination / "package.json", package)
    return package


def prepare_background_dub_review(
    job: Path,
    request_root: Path,
    result_root: Path,
    track_root: Path,
    mix_root: Path,
    preview_root: Path,
    destination: Path,
    *,
    plan_path: Path | None = None,
    fit_roots: list[Path] | None = None,
) -> DubReviewPackage:
    """Prepare a review page for a speech track mixed with a separated music bed."""
    from maya_dub.background import (
        BackgroundMixReceipt,
        BackgroundVideoPreview,
        read_timeline_track,
    )
    from maya_dub.result_fit import FittedResultTimelineTrack, assemble_fitted_result_track
    from maya_dub.retry_worker import validate_mixed_result
    from maya_dub.timeline import MixedTimelineTrack, assemble_fitted_mixed_track

    fits = list(fit_roots or [])
    request = validate_request_bundle(request_root)
    ingest = read_record(job / "ingest.json", IngestRecord)
    timeline = read_timeline_track(track_root)
    mixed = isinstance(timeline, MixedTimelineTrack)
    result = (
        validate_mixed_result(result_root)
        if mixed
        else validate_result_bundle(request, result_root, require_complete=True)
    )
    preview = read_record(preview_root / "preview.json", BackgroundVideoPreview)
    receipt = read_record(mix_root / "receipt.json", BackgroundMixReceipt)
    if job.name != request.job_id or ingest.source != request.source:
        raise ValueError("review job differs from synthesis source")
    if (
        preview.request_digest != digest(request)
        or preview.timeline_digest != digest(timeline)
        or preview.job_id != request.job_id
        or preview.attempt_id != request.attempt_id
        or preview.input_picture != ingest.preview
    ):
        raise ValueError("preview identity differs from its inputs")
    if (
        preview.mix_receipt_sha256 != describe_file(mix_root, "receipt.json").sha256
        or receipt.request_digest != digest(request)
        or receipt.speech_track.sha256 != timeline.track.sha256
        or describe_audio(mix_root, receipt.mixed_audio.path) != receipt.mixed_audio
    ):
        raise ValueError("background mix differs from its receipt or timeline")
    if describe_audio(track_root, timeline.track.path) != timeline.track:
        raise ValueError("review track changed")
    if describe_file(track_root, timeline.subtitles.path) != timeline.subtitles:
        raise ValueError("review subtitles changed")
    if describe_file(track_root, timeline.timing_report.path) != timeline.timing_report:
        raise ValueError("review placements changed")
    for root in (job, request_root, result_root, track_root, mix_root, preview_root, *fits):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("review output must not modify input directories")
    with tempfile.TemporaryDirectory(prefix="maya-background-review-verify-") as temp:
        rebuilt_root = Path(temp) / "track"
        if mixed:
            if plan_path is not None or not fits:
                raise ValueError("mixed track review requires its fit receipts")
            rebuilt = assemble_fitted_mixed_track(result_root, fits, rebuilt_root)
        elif isinstance(timeline, FittedResultTimelineTrack):
            if plan_path is None or not fits:
                raise ValueError("fitted track review requires its plan and fit receipts")
            rebuilt = assemble_fitted_result_track(
                request_root, result_root, plan_path, fits, rebuilt_root
            )
        else:
            if plan_path is not None or fits:
                raise ValueError("natural track review does not accept a fit plan")
            rebuilt = assemble_track(request, result_root, rebuilt_root)
        if rebuilt != timeline:
            raise ValueError("timeline differs from its validated inputs")
    destination.mkdir(parents=True, exist_ok=False)
    original = _copy_checked(job, ingest.preview, destination, "original.mp4")
    dub = _copy_checked(preview_root, preview.video, destination, "dub.mp4")
    reference = _copy_checked(request_root, request.reference.audio, destination, "reference.wav")
    subtitles = _copy_checked(preview_root, preview.subtitles, destination, "subtitles.en.srt")
    if subtitles.sha256 != timeline.subtitles.sha256:
        raise ValueError("preview subtitles differ from timeline")
    package = DubReviewPackage(
        schema_version="1.0",
        record_type="maya_dub_review_package",
        job_id=request.job_id,
        attempt_id=request.attempt_id,
        request_digest=digest(request),
        result_digest=digest(result),
        timeline_digest=digest(timeline),
        preview_digest=digest(preview),
        segment_ids=[segment.segment_id for segment in request.segments.segments],
        original=original,
        dub=dub,
        reference=reference,
        subtitles=subtitles,
        timing_review_required=preview.timing_review_required,
        feedback_is_approval=False,
    )
    gain = receipt.policy.music_gain_db
    note = (
        f"The dub mixes a separated music bed at {gain:+.1f} dB and ducks it under speech."
        if receipt.policy.ducking_enabled
        else f"The dub mixes a separated music bed at {gain:+.1f} dB relative to the "
        "stem, without ducking, to match the original music."
    )
    note += " Check residual Hindi in the bed, music balance and passage timing."
    cues = parse_srt((destination / "subtitles.en.srt").read_text(encoding="utf-8"))
    (destination / "review.html").write_text(
        _render(package, request, timeline, note, cues=cues), encoding="utf-8"
    )
    write_record_new(destination / "package.json", package)
    return package


# Delivery packaging and approval


class DubDelivery(Versioned):
    """Inventory of the verified video, captions and reference in a delivery."""

    record_type: Literal["maya_dub_delivery"] = "maya_dub_delivery"
    job_id: Identifier
    request_digest: Sha256
    speech_only: FileAsset
    with_background: FileAsset | None
    subtitles: FileAsset
    reference: FileAsset
    background_policy: Literal["speech_only", "keep_both"]
    notes: list[str]


def package_delivery(
    job: Path,
    request_root: Path,
    speech_preview: Path,
    destination: Path,
    *,
    background_preview: Path | None = None,
    subtitles: Path | None = None,
) -> DubDelivery:
    """Copy verified media into a delivery directory and record both variants.

    A background preview is optional. When supplied, the package contains both
    `dub-speech-only.mp4` and `dub-with-background.mp4`; otherwise only speech-only.
    """
    request = validate_request_bundle(request_root)
    if job.name != request.job_id:
        raise ValueError("delivery job differs from the approved request")
    for root in (
        job,
        request_root,
        speech_preview,
        *([background_preview] if background_preview else []),
    ):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("delivery output must not modify an input directory")
    if destination.exists() or destination.is_symlink():
        raise ValueError("delivery destination already exists")

    speech_video = speech_preview / "dub-preview.mp4"
    if not speech_video.is_file():
        raise ValueError("speech preview is missing dub-preview.mp4")
    speech_asset = describe_file(speech_preview, "dub-preview.mp4")
    speech_json = speech_preview / "preview.json"
    if speech_json.is_file():
        record = json.loads(speech_json.read_text())
        if record.get("request_digest") != digest(request):
            raise ValueError("speech preview belongs to a different request")
    background_asset = None
    background_video = None
    if background_preview is not None:
        background_video = background_preview / "dub-preview.mp4"
        if not background_video.is_file():
            raise ValueError("background preview is missing dub-preview.mp4")
        background_asset = describe_file(background_preview, "dub-preview.mp4")
        background_json = background_preview / "preview.json"
        if background_json.is_file():
            record = json.loads(background_json.read_text())
            if record.get("request_digest") != digest(request):
                raise ValueError("background preview belongs to a different request")
    srt = subtitles or speech_preview / "subtitles.en.srt"
    if not srt.is_file():
        raise ValueError("delivery needs subtitles")
    srt_asset = describe_file(srt.parent, srt.name)
    reference = request.reference.audio
    reference_path = request_root / reference.path
    if not reference_path.is_file():
        raise ValueError("reference audio is missing")

    destination.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copyfile(speech_video, destination / "dub-speech-only.mp4")
        copied_speech = describe_file(destination, "dub-speech-only.mp4")
        if copied_speech.sha256 != speech_asset.sha256:
            raise ValueError("speech video changed while copying")
        copied_background = None
        if background_video is not None:
            shutil.copyfile(background_video, destination / "dub-with-background.mp4")
            copied_background = describe_file(destination, "dub-with-background.mp4")
            if background_asset is None or copied_background.sha256 != background_asset.sha256:
                raise ValueError("background video changed while copying")
        shutil.copyfile(srt, destination / "subtitles.en.srt")
        copied_srt = describe_file(destination, "subtitles.en.srt")
        if copied_srt.sha256 != srt_asset.sha256:
            raise ValueError("subtitles changed while copying")
        shutil.copyfile(reference_path, destination / "reference.wav")
        copied_reference = describe_file(destination, "reference.wav")
        if copied_reference.sha256 != reference.sha256:
            raise ValueError("reference changed while copying")
        record = DubDelivery(
            schema_version="1.0",
            job_id=request.job_id,
            request_digest=digest(request),
            speech_only=copied_speech,
            with_background=copied_background,
            subtitles=copied_srt,
            reference=copied_reference,
            background_policy="keep_both" if copied_background else "speech_only",
            notes=[
                "Speech-only contains no background music or noise.",
                "With-background uses the verified separated bed and policy receipt.",
                "Both files share the same speech timing and subtitles.",
            ],
        )
        write_record_new(destination / "delivery.json", record)
        return record
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise


class DubDeliveryApproval(Versioned):
    """Bind the selected delivery to the review evidence and approval."""

    record_type: Literal["maya_dub_delivery_approval"] = "maya_dub_delivery_approval"
    delivery_digest: Sha256
    request_digest: Sha256
    status: Literal["approved"] = "approved"
    reviewer: str
    reviewed_at: datetime
    notes: list[str]


def approve_delivery(
    delivery_root: Path,
    *,
    expected_digest: str,
    reviewer: str,
    notes: list[str],
) -> DubDeliveryApproval:
    """Record explicit user approval of a packaged delivery."""
    record = DubDelivery.model_validate_json((delivery_root / "delivery.json").read_text())
    if digest(record) != expected_digest:
        raise ValueError("delivery digest differs from the displayed package")
    for asset in (
        record.speech_only,
        record.with_background,
        record.subtitles,
        record.reference,
    ):
        if asset is not None and describe_file(delivery_root, asset.path) != asset:
            raise ValueError("delivery media changed before approval")
    path = delivery_root / "approval.json"
    if path.exists():
        raise ValueError("delivery already has an approval")
    approval = DubDeliveryApproval(
        schema_version="1.0",
        delivery_digest=digest(record),
        request_digest=record.request_digest,
        reviewer=reviewer,
        reviewed_at=datetime.now(UTC),
        notes=notes,
    )
    write_record_new(path, approval)
    return approval
