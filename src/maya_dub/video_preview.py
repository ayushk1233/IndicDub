"""Mux verified tracks and compare decoded preview audio with its source track."""

from __future__ import annotations

import array
import json
import math
import shutil
import sys
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from maya_dub.bundles.io import (
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    write_record_new,
)
from maya_dub.config import AppConfig
from maya_dub.contracts import Contract, FileAsset, Identifier, Sha256, Versioned, digest
from maya_dub.media import IngestRecord, _run, inspect_media
from maya_dub.retry_worker import validate_mixed_result
from maya_dub.timeline import (
    MixedTimelineTrack,
    TimelineTrack,
    assemble_fitted_mixed_track,
    assemble_mixed_track,
    assemble_track,
)


class VideoPreview(Versioned):
    record_type: Literal["maya_video_preview"]
    status: Literal["diagnostic_preview_complete"]
    job_id: Identifier
    attempt_id: Identifier
    request_digest: Sha256
    timeline_digest: Sha256
    input_picture: FileAsset
    video: FileAsset
    subtitles: FileAsset
    decoded_audio_samples: int
    decoded_picture_identical: Literal[True]
    speech_only_replacement: Literal[True]
    perceptual_sync_verified: Literal[False]
    content_verified: Literal[False]
    timing_review_required: bool


def _frames(path: Path, config: AppConfig) -> list[str]:
    result = _run(
        [
            config.ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "framemd5",
            "-",
        ],
        config.media_timeout_seconds,
    )
    return [line for line in result.stdout.splitlines() if line and not line.startswith("#")]


def mux_preview(
    job: Path,
    request_root: Path,
    result_root: Path,
    track_root: Path,
    destination: Path,
    config: AppConfig,
) -> VideoPreview:
    """Produce a diagnostic MP4, preserving the ingested excerpt's picture frames."""
    request = validate_request_bundle(request_root)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != request.source or job.name != request.job_id:
        raise ValueError("job source differs from approved request")
    if describe_file(job, ingest.source_copy.path) != ingest.source_copy:
        raise ValueError("source snapshot changed")
    if describe_file(job, ingest.preview.path) != ingest.preview:
        raise ValueError("ingested preview changed")
    timeline = read_record(track_root / "timeline.json", TimelineTrack)
    if describe_audio(track_root, timeline.track.path) != timeline.track:
        raise ValueError("speech track differs from timeline record")
    if describe_file(track_root, timeline.subtitles.path) != timeline.subtitles:
        raise ValueError("subtitle file differs from timeline record")
    if describe_file(track_root, timeline.timing_report.path) != timeline.timing_report:
        raise ValueError("timing report differs from timeline record")
    for root in (job, request_root, result_root, track_root):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("preview output must not modify input directories")
    # Rebuild independently from the sealed inputs; a self-consistent forged track
    # record cannot change placement, text or audio bytes.
    with tempfile.TemporaryDirectory(prefix="maya-track-verify-") as temp:
        recomputed = assemble_track(request, result_root, Path(temp) / "track")
        if recomputed != timeline:
            raise ValueError("timeline differs from the validated synthesis result")
    return _mux_verified_preview(job, request, ingest, track_root, timeline, destination, config)


def _mux_verified_preview(
    job: Path,
    request,
    ingest: IngestRecord,
    track_root: Path,
    timeline: TimelineTrack,
    destination: Path,
    config: AppConfig,
    *,
    preview_class: type[VideoPreview] = VideoPreview,
    extra_fields: dict | None = None,
    revalidate: Callable[[], None] | None = None,
) -> VideoPreview:
    """Mux a prevalidated timeline; caller is responsible for binding its inputs."""
    picture = job / ingest.preview.path
    before = _frames(picture, config)
    if not before:
        raise ValueError("excerpt preview contains no decodable picture frames")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        video = destination / "dub-preview.mp4"
        _run(
            [
                config.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-xerror",
                "-i",
                str(picture),
                "-i",
                str(track_root / timeline.track.path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(video),
            ],
            config.media_timeout_seconds,
        )
        metadata, _ = inspect_media(video, config)
        expected = timeline.track.duration_seconds
        tolerance = 1 / ingest.preview_media.frame_rate + 1024 / timeline.sample_rate
        if (
            abs(metadata.duration_seconds - expected) > tolerance
            or abs(metadata.audio_duration_seconds - expected) > tolerance
            or abs(metadata.video_start_seconds) > tolerance
            or abs(metadata.audio_start_seconds) > 1024 / timeline.sample_rate + 1e-6
        ):
            raise ValueError("exported stream timing exceeds frame/encoder tolerance")
        if before != _frames(video, config):
            raise ValueError("export changed picture frames or timestamps")
        with tempfile.TemporaryDirectory(prefix="maya-audio-verify-") as temp:
            decoded_root = Path(temp)
            decoded_path = decoded_root / "decoded.wav"
            _run(
                [
                    config.ffmpeg,
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-xerror",
                    "-i",
                    str(video),
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "pcm_s16le",
                    str(decoded_path),
                ],
                config.media_timeout_seconds,
            )
            decoded = describe_audio(decoded_root, "decoded.wav")
            if (
                decoded.sample_rate != timeline.sample_rate
                or decoded.channels != 1
                or abs(decoded.sample_count - timeline.track.sample_count) > 1024
            ):
                raise ValueError("decoded audio length or format differs beyond AAC tolerance")
        shutil.copyfile(track_root / timeline.subtitles.path, destination / "subtitles.en.srt")
        subtitles = describe_file(destination, "subtitles.en.srt")
        if subtitles.sha256 != timeline.subtitles.sha256:
            raise ValueError("subtitle bytes changed during export")
        _run(
            [
                config.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-xerror",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-f",
                "null",
                "-",
            ],
            config.media_timeout_seconds,
        )
        if describe_file(job, ingest.preview.path) != ingest.preview:
            raise ValueError("source preview changed during export")
        if revalidate is not None:
            revalidate()
        record = preview_class(
            schema_version="1.0",
            record_type=(extra_fields or {}).get("record_type", "maya_video_preview"),
            status="diagnostic_preview_complete",
            job_id=request.job_id,
            attempt_id=request.attempt_id,
            request_digest=digest(request),
            timeline_digest=digest(timeline),
            input_picture=ingest.preview,
            video=describe_file(destination, "dub-preview.mp4"),
            subtitles=subtitles,
            decoded_audio_samples=decoded.sample_count,
            decoded_picture_identical=True,
            speech_only_replacement=True,
            perceptual_sync_verified=False,
            content_verified=False,
            timing_review_required=timeline.timing_review_required,
            **{k: v for k, v in (extra_fields or {}).items() if k != "record_type"},
        )
        write_record_new(destination / "preview.json", record)
        return record
    except BaseException as error:
        (destination / "failure.json").write_text(json.dumps({"error": str(error)}) + "\n")
        raise


# Build previews from mixed-attempt audio.


class MixedVideoPreview(VideoPreview):
    record_type: Literal["maya_mixed_video_preview"]
    mixed_manifest_digest: Sha256
    retry_runtime_independently_verified: Literal[False] = False


class FittedMixedVideoPreview(MixedVideoPreview):
    record_type: Literal["maya_fitted_mixed_video_preview"]
    fit_receipts_sha256: Sha256


def mux_mixed_preview(
    job: Path,
    mixed_root: Path,
    track_root: Path,
    destination: Path,
    config: AppConfig,
    *,
    fit_roots: list[Path] | None = None,
) -> MixedVideoPreview:
    """Rebuild the track from both verified origins before rendering a preview."""
    for root in (job, mixed_root, track_root, *(fit_roots or [])):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("preview output must not modify input directories")
    manifest = validate_mixed_result(mixed_root)
    request = validate_request_bundle(mixed_root / "target_request")
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != request.source or job.name != request.job_id:
        raise ValueError("job source differs from approved request")
    if describe_file(job, ingest.source_copy.path) != ingest.source_copy:
        raise ValueError("source snapshot changed")
    if describe_file(job, ingest.preview.path) != ingest.preview:
        raise ValueError("ingested preview changed")
    timeline = read_record(track_root / "timeline.json", MixedTimelineTrack)
    receipt = describe_file(track_root, "fit-receipts.json") if fit_roots is not None else None

    def check_inputs() -> None:
        if validate_mixed_result(mixed_root) != manifest:
            raise ValueError("mixed result changed during preview")
        if read_record(track_root / "timeline.json", MixedTimelineTrack) != timeline:
            raise ValueError("timeline changed during preview")
        if describe_audio(track_root, timeline.track.path) != timeline.track:
            raise ValueError("speech track differs from timeline record")
        if describe_file(track_root, timeline.subtitles.path) != timeline.subtitles:
            raise ValueError("subtitle file differs from timeline record")
        if describe_file(track_root, timeline.timing_report.path) != timeline.timing_report:
            raise ValueError("timing report differs from timeline record")
        if describe_file(job, ingest.source_copy.path) != ingest.source_copy:
            raise ValueError("source snapshot changed during preview")
        if receipt is not None and describe_file(track_root, "fit-receipts.json") != receipt:
            raise ValueError("fit receipts changed during preview")
        if fit_roots is not None:
            with tempfile.TemporaryDirectory(prefix="maya-fitted-recheck-") as temp:
                rebuilt_path = Path(temp) / "track"
                rebuilt = assemble_fitted_mixed_track(mixed_root, fit_roots, rebuilt_path)
                if (
                    rebuilt != timeline
                    or describe_file(rebuilt_path, "fit-receipts.json") != receipt
                ):
                    raise ValueError("fitted timeline or receipts differ from verified inputs")

    check_inputs()
    if fit_roots is None:
        with tempfile.TemporaryDirectory(prefix="maya-mixed-track-verify-") as temp:
            rebuilt = assemble_mixed_track(mixed_root, Path(temp) / "track")
            if rebuilt != timeline:
                raise ValueError("timeline differs from validated mixed result")
    preview = _mux_verified_preview(
        job,
        request,
        ingest,
        track_root,
        timeline,
        destination,
        config,
        preview_class=FittedMixedVideoPreview if receipt is not None else MixedVideoPreview,
        extra_fields={
            "record_type": "maya_fitted_mixed_video_preview"
            if receipt
            else "maya_mixed_video_preview",
            "mixed_manifest_digest": digest(manifest),
            "retry_runtime_independently_verified": False,
            **({"fit_receipts_sha256": receipt.sha256} if receipt else {}),
        },
        revalidate=check_inputs,
    )
    assert isinstance(preview, MixedVideoPreview)
    return preview


# Compare decoded preview speech with its lossless timeline at the same offsets


class SegmentComparison(Contract):
    segment_id: Identifier
    status: Literal["measured", "insufficient_signal"]
    start_sample: int
    end_sample: int
    reference_rms_dbfs: float | None
    decoded_rms_dbfs: float | None
    level_difference_db: float | None
    zero_lag_correlation: float | None
    gain_adjusted_residual_ratio: float | None


class AudioComparison(Versioned):
    record_type: Literal["maya_preview_audio_comparison"]
    status: Literal["measurements_only"]
    preview_digest: Sha256
    timeline_digest: Sha256
    track_sha256: Sha256
    video_sha256: Sha256
    sample_rate: int
    decoded_sample_count: int
    compared_samples: int
    segments: list[SegmentComparison]
    perceptual_quality_verified: Literal[False]
    source_cue_sync_verified: Literal[False]
    notes: list[str]


def _samples(path: Path) -> tuple[int, array.array]:
    try:
        with wave.open(str(path), "rb") as source:
            if source.getnchannels() != 1 or source.getsampwidth() != 2:
                raise ValueError("comparison requires mono PCM16")
            rate = source.getframerate()
            samples = array.array("h")
            samples.frombytes(source.readframes(source.getnframes()))
            if sys.byteorder != "little":
                samples.byteswap()
            return rate, samples
    except wave.Error as exc:
        raise ValueError("comparison requires standard PCM WAV") from exc


def compare_preview_audio(
    track_root: Path, preview_root: Path, config: AppConfig
) -> AudioComparison:
    """Measure at approved sample offsets; do not infer subjective or visual quality."""
    from maya_dub.result_fit import FittedResultTimelineTrack, FittedResultVideoPreview
    from maya_dub.timeline import MixedTimelineTrack

    preview_type = json.loads((preview_root / "preview.json").read_text())["record_type"]
    if preview_type == "maya_video_preview":
        preview = read_record(preview_root / "preview.json", VideoPreview)
        timeline = read_record(track_root / "timeline.json", TimelineTrack)
    elif preview_type == "maya_fitted_result_video_preview":
        preview = read_record(preview_root / "preview.json", FittedResultVideoPreview)
        timeline = read_record(track_root / "timeline.json", FittedResultTimelineTrack)
        if describe_file(track_root, "fit-receipts.json").sha256 != preview.fit_receipts_sha256:
            raise ValueError("fitted result receipts changed")
    elif preview_type in ("maya_mixed_video_preview", "maya_fitted_mixed_video_preview"):
        model = (
            FittedMixedVideoPreview
            if preview_type == "maya_fitted_mixed_video_preview"
            else MixedVideoPreview
        )
        preview = read_record(preview_root / "preview.json", model)
        timeline = read_record(track_root / "timeline.json", MixedTimelineTrack)
        if preview.mixed_manifest_digest != timeline.result_digest:
            raise ValueError("preview belongs to a different mixed result")
        if isinstance(preview, FittedMixedVideoPreview):
            if describe_file(track_root, "fit-receipts.json").sha256 != preview.fit_receipts_sha256:
                raise ValueError("fitted preview receipts changed")
    else:
        raise ValueError("unsupported preview record type")
    if preview.timeline_digest != digest(timeline):
        raise ValueError("preview belongs to a different timeline")
    if describe_audio(track_root, timeline.track.path) != timeline.track:
        raise ValueError("reference track changed")
    if describe_file(preview_root, preview.video.path) != preview.video:
        raise ValueError("preview video changed")
    rate, reference = _samples(track_root / timeline.track.path)
    if rate != timeline.sample_rate or len(reference) != timeline.track.sample_count:
        raise ValueError("reference track format/length differs")
    with tempfile.TemporaryDirectory(prefix="maya-compare-") as temp:
        decoded_path = Path(temp) / "decoded.wav"
        _run(
            [
                config.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-xerror",
                "-i",
                str(preview_root / preview.video.path),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s16le",
                str(decoded_path),
            ],
            config.media_timeout_seconds,
        )
        decoded_rate, decoded = _samples(decoded_path)
    if decoded_rate != rate or abs(len(decoded) - len(reference)) > 1024:
        raise ValueError("decoded audio format/length differs beyond AAC tolerance")
    rows = []
    for item in timeline.placements:
        start, end = item.excerpt_start_sample, item.excerpt_end_sample
        if not 0 <= start < end <= len(reference) or end > len(decoded):
            raise ValueError("placement escapes compared audio")
        n = end - start
        ref_energy = out_energy = product = 0
        for index in range(start, end):
            a, b = reference[index], decoded[index]
            ref_energy += a * a
            out_energy += b * b
            product += a * b
        rms_a, rms_b = math.sqrt(ref_energy / n), math.sqrt(out_energy / n)
        # Below -60 dBFS, codec noise/quantization makes similarity uninformative.
        if rms_a < 32.768 or rms_b < 32.768:
            rows.append(
                SegmentComparison(
                    segment_id=item.segment_id,
                    status="insufficient_signal",
                    start_sample=start,
                    end_sample=end,
                    reference_rms_dbfs=None,
                    decoded_rms_dbfs=None,
                    level_difference_db=None,
                    zero_lag_correlation=None,
                    gain_adjusted_residual_ratio=None,
                )
            )
            continue
        correlation = max(-1.0, min(1.0, product / math.sqrt(ref_energy * out_energy)))
        gain = product / ref_energy
        residual_energy = max(0.0, out_energy - 2 * gain * product + gain * gain * ref_energy)
        rows.append(
            SegmentComparison(
                segment_id=item.segment_id,
                status="measured",
                start_sample=start,
                end_sample=end,
                reference_rms_dbfs=20 * math.log10(rms_a / 32768),
                decoded_rms_dbfs=20 * math.log10(rms_b / 32768),
                level_difference_db=20 * math.log10(rms_b / rms_a),
                zero_lag_correlation=correlation,
                gain_adjusted_residual_ratio=math.sqrt(residual_energy / out_energy),
            )
        )
    if describe_file(preview_root, preview.video.path) != preview.video:
        raise ValueError("preview video changed during comparison")
    if describe_audio(track_root, timeline.track.path) != timeline.track:
        raise ValueError("reference track changed during comparison")
    if isinstance(preview, (FittedMixedVideoPreview, FittedResultVideoPreview)):
        if describe_file(track_root, "fit-receipts.json").sha256 != preview.fit_receipts_sha256:
            raise ValueError("fitted preview receipts changed during comparison")
    return AudioComparison(
        schema_version="1.0",
        record_type="maya_preview_audio_comparison",
        status="measurements_only",
        preview_digest=digest(preview),
        timeline_digest=digest(timeline),
        track_sha256=timeline.track.sha256,
        video_sha256=preview.video.sha256,
        sample_rate=rate,
        decoded_sample_count=len(decoded),
        compared_samples=len(reference),
        segments=rows,
        perceptual_quality_verified=False,
        source_cue_sync_verified=False,
        notes=[
            "Zero-lag waveform measurements do not estimate or correct drift.",
            "AAC is lossy; waveform similarity and residual are not perceptual quality scores.",
            "Listening, word accuracy and source-picture cue alignment require separate review.",
        ],
    )
