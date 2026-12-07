"""Assemble verified PCM from original, mixed, or measured fit candidates."""

import json
import shutil
import tempfile
import wave
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Literal

from maya_dub.asymmetric_fit import (
    AsymmetricResultPlan,
    MeasuredAsymmetricFit,
    SlackAsymmetricResultPlan,
    verify_asymmetric_receipts,
)
from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    FileAsset,
    Identifier,
    Interval,
    ReviewInputs,
    Sha256,
    SynthesisRequest,
    Versioned,
    digest,
)
from maya_dub.retry_worker import validate_mixed_result
from maya_dub.timing import TimingAudioMap, TimingPolicy, analyze_timing


class TimelinePlacement(Contract):
    segment_id: Identifier
    audio_sha256: Sha256
    source_start_seconds: float
    excerpt_start_sample: int
    excerpt_end_sample: int
    cue_start_milliseconds: int
    cue_end_milliseconds: int
    text: str


class TimelineTrack(Versioned):
    record_type: Literal["maya_timeline_track"]
    status: Literal["diagnostic_track_complete"]
    job_id: Identifier
    attempt_id: Identifier
    source_sha256: Sha256
    request_digest: Sha256
    result_digest: Sha256
    timeline: Interval
    sample_rate: int
    placements: list[TimelinePlacement]
    track: AudioAsset
    subtitles: FileAsset
    timing_report: FileAsset
    timing_review_required: bool
    speech_only_replacement: Literal[True]
    audio_samples_modified: Literal[False]
    video_muxed: Literal[False]
    source_timing_basis: Literal["approved_request_boundaries"]
    perceptual_sync_verified: Literal[False]


def _milliseconds(sample: int, rate: int) -> int:
    return int((Decimal(sample) * 1000 / rate).to_integral_value(rounding=ROUND_HALF_UP))


def _srt_time(milliseconds: int) -> str:
    seconds, fraction = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{fraction:03}"


def _zeros(output: wave.Wave_write, frames: int, frame_bytes: int) -> None:
    while frames:
        count = min(frames, 65536)
        output.writeframesraw(bytes(count * frame_bytes))
        frames -= count


def assemble_track(
    request: SynthesisRequest, result_root: Path, destination: Path
) -> TimelineTrack:
    """Verify complete results first, then place all samples and zero-pad the fixed timeline.

    This is a CPU intermediate, not a final MP4 or a perceptual sync verdict.
    """
    if destination.resolve().is_relative_to(result_root.resolve()):
        raise ValueError("timeline output must not modify the sealed result bundle")
    result = validate_result_bundle(request, result_root, require_complete=True)
    assets = {segment.segment_id: segment.audio for segment in result.segments}
    return _assemble_verified(
        request, result_root, destination, assets, digest(result), TimelineTrack
    )


def _assemble_verified(
    request: SynthesisRequest,
    audio_root: Path,
    destination: Path,
    assets: dict[str, AudioAsset],
    result_digest: str,
    record_type: type[TimelineTrack],
) -> TimelineTrack:
    """Assemble already validated audio; the caller must establish its provenance."""
    inputs = ReviewInputs.model_validate_json(
        json.dumps(request.model_dump(mode="json", include=set(ReviewInputs.model_fields)))
    )
    formats = {
        (audio.sample_rate, audio.channels, audio.sample_width_bytes) for audio in assets.values()
    }
    if len(formats) != 1:
        raise ValueError("timeline audio formats differ; no implicit resampling")
    rate, channels, width = formats.pop()
    if channels != 1 or width != 2:
        raise ValueError("timeline intermediate requires mono PCM16")
    timing = analyze_timing(
        inputs,
        TimingAudioMap(
            schema_version="1.0",
            record_type="maya_timing_audio_map",
            inputs_digest=digest(inputs),
            audio=assets,
        ),
        audio_root,
        TimingPolicy(sample_rate=rate),
    )
    if timing.missing_segment_ids or timing.overrun_segment_ids:
        raise ValueError("incomplete or overlong speech cannot be placed; review the timing report")
    texts = {item.segment_id: item.text for item in inputs.translation.translations}
    placements = []
    previous_end = 0
    for row in timing.segments:
        end = row.proposed_end_sample
        if row.start_sample < previous_end or end > timing.timeline_samples:
            raise ValueError("timeline placement overlaps or escapes the excerpt")
        start_ms, end_ms = _milliseconds(row.start_sample, rate), _milliseconds(end, rate)
        if start_ms >= end_ms:
            raise ValueError("clip is too short for millisecond subtitle timing")
        placements.append(
            TimelinePlacement(
                segment_id=row.segment_id,
                audio_sha256=row.audio.sha256,
                source_start_seconds=row.source_start_seconds,
                excerpt_start_sample=row.start_sample,
                excerpt_end_sample=end,
                cue_start_milliseconds=start_ms,
                cue_end_milliseconds=end_ms,
                text=texts[row.segment_id],
            )
        )
        previous_end = end

    destination.mkdir(parents=True, exist_ok=False)
    try:
        track_path = destination / "speech.wav"
        with wave.open(str(track_path), "wb") as output:
            output.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            cursor = 0
            for placement in placements:
                _zeros(output, placement.excerpt_start_sample - cursor, width)
                audio = assets[placement.segment_id]
                with wave.open(str(contained_file(audio_root, audio.path)), "rb") as source:
                    if source.getparams()[:4] != (channels, width, rate, audio.sample_count):
                        raise ValueError("audio header changed after timeline preflight")
                    while data := source.readframes(65536):
                        output.writeframesraw(data)
                cursor = placement.excerpt_end_sample
            _zeros(output, timing.timeline_samples - cursor, width)
        track = describe_audio(destination, "speech.wav")
        if track.sample_count != timing.timeline_samples:
            raise ValueError("assembled PCM differs from the full excerpt length")
        # Recheck exact placed bytes as well as the total track duration.
        with wave.open(str(track_path), "rb") as assembled:
            for placement in placements:
                audio = assets[placement.segment_id]
                with wave.open(str(contained_file(audio_root, audio.path)), "rb") as source:
                    assembled.setpos(placement.excerpt_start_sample)
                    while expected := source.readframes(65536):
                        if assembled.readframes(len(expected) // width) != expected:
                            raise ValueError("placed PCM differs from the original generation")
                if describe_audio(audio_root, audio.path) != audio:
                    raise ValueError("generation changed during timeline assembly")
        cues = []
        for index, placement in enumerate(placements, 1):
            text = " ".join(placement.text.split())
            cues.append(
                f"{index}\n{_srt_time(placement.cue_start_milliseconds)} --> "
                f"{_srt_time(placement.cue_end_milliseconds)}\n{text}\n\n"
            )
        (destination / "subtitles.en.srt").write_text("".join(cues), encoding="utf-8")
        write_record_new(destination / "timing.json", timing)
        record = record_type(
            schema_version="1.0",
            record_type=(
                "maya_timeline_track"
                if record_type is TimelineTrack
                else "maya_mixed_timeline_track"
            ),
            status="diagnostic_track_complete",
            job_id=request.job_id,
            attempt_id=request.attempt_id,
            source_sha256=request.source.source_sha256,
            request_digest=digest(request),
            result_digest=result_digest,
            timeline=request.source.excerpt,
            sample_rate=rate,
            placements=placements,
            track=track,
            subtitles=describe_file(destination, "subtitles.en.srt"),
            timing_report=describe_file(destination, "timing.json"),
            timing_review_required=timing.status != "fits_approved_slots",
            speech_only_replacement=True,
            audio_samples_modified=False,
            video_muxed=False,
            source_timing_basis="approved_request_boundaries",
            perceptual_sync_verified=False,
        )
        write_record_new(destination / "timeline.json", record)
        return record
    except BaseException as error:
        # Retain incomplete artifacts for inspection; no completion record is invented.
        (destination / "failure.json").write_text(json.dumps({"error": str(error)}) + "\n")
        raise


# Assemble tracks whose clips come from different attempts.


class MixedTimelineTrack(TimelineTrack):
    """A diagnostic track whose result_digest identifies the mixed manifest."""

    record_type: Literal["maya_mixed_timeline_track"]
    result_digest_basis: Literal["mixed_manifest"] = "mixed_manifest"
    retry_runtime_independently_verified: Literal[False] = False


def assemble_mixed_track(mixed_root: Path, destination: Path) -> MixedTimelineTrack:
    """Validate both origins and place exact PCM according to the target request.

    A mixed package does not establish actual retry runtime independently; the
    resulting track remains diagnostic and cannot be used as a v1 result.
    """
    if destination.resolve().is_relative_to(mixed_root.resolve()):
        raise ValueError("timeline output must not modify the mixed package")
    manifest = validate_mixed_result(mixed_root)
    request = validate_request_bundle(mixed_root / "target_request")
    assets: dict[str, AudioAsset] = {}
    for segment in manifest.segments:
        prefix = "source_result" if segment.origin == "source_result" else "retry"
        data = segment.audio.model_dump(mode="json")
        data["path"] = f"{prefix}/{segment.audio.path}"
        assets[segment.segment_id] = AudioAsset.model_validate(data)
    result = _assemble_verified(
        request, mixed_root, destination, assets, digest(manifest), MixedTimelineTrack
    )
    try:
        if validate_mixed_result(mixed_root) != manifest:
            raise ValueError("mixed package changed during assembly")
    except BaseException:
        (destination / "timeline.json").unlink(missing_ok=True)
        (destination / "failure.json").write_text('{"error":"mixed package changed"}\n')
        raise
    assert isinstance(result, MixedTimelineTrack)
    return result


def assemble_fitted_mixed_track(
    mixed_root: Path, fit_roots: list[Path], destination: Path
) -> MixedTimelineTrack:
    """Assemble measured candidates, retaining their receipts; review remains separate."""
    import shutil
    import tempfile

    from maya_dub.bundles.io import contained_file, describe_audio, read_record
    from maya_dub.result_fit import plan_mixed_fit
    from maya_dub.timing import SpeedFitReport

    roots = [mixed_root, *fit_roots]
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("timeline output must not modify input directories")
    manifest = validate_mixed_result(mixed_root)
    request = validate_request_bundle(mixed_root / "target_request")
    plan = plan_mixed_fit(mixed_root, 1.5)
    expected = {item.segment_id: item for item in plan.items}
    reports = {}
    for root in fit_roots:
        report = read_record(root / "speed-fit.json", SpeedFitReport)
        if report.segment_id in reports or report.segment_id not in expected:
            raise ValueError("duplicate or unknown fit segment")
        item = expected[report.segment_id]
        segment = next(s for s in manifest.segments if s.segment_id == report.segment_id)
        prefix = "source_result" if segment.origin == "source_result" else "retry"
        source = segment.audio.model_copy(update={"path": f"{prefix}/{segment.audio.path}"})
        if (
            report.request_digest != digest(request)
            or report.source_audio != source
            or report.slot_samples != item.slot_samples
        ):
            raise ValueError("fit report does not match request, source, or slot")
        index = report.selected_candidate_index
        if (
            report.status != "candidate_fits"
            or index is None
            or not 0 <= index < len(report.candidates)
        ):
            raise ValueError("fit report has no selected fitting candidate")
        candidate = report.candidates[index]
        if (
            not candidate.fits
            or candidate.factor > report.policy.maximum_factor
            or candidate.factor <= 1
            or candidate.audio.sample_count > item.slot_samples - report.policy.headroom_samples
            or describe_audio(root, candidate.audio.path) != candidate.audio
        ):
            raise ValueError("invalid or changed fitted candidate")
        reports[report.segment_id] = (root, report, candidate)
    with tempfile.TemporaryDirectory(prefix="maya-fitted-track-") as temporary:
        staging = Path(temporary)
        assets = {}
        for segment in manifest.segments:
            prefix = "source_result" if segment.origin == "source_result" else "retry"
            if segment.segment_id in reports:
                root, report, candidate = reports[segment.segment_id]
                source_path = contained_file(root, candidate.audio.path)
            else:
                source_path = contained_file(mixed_root, f"{prefix}/{segment.audio.path}")
            name = f"{segment.segment_id}.wav"
            shutil.copyfile(source_path, staging / name)
            assets[segment.segment_id] = describe_audio(staging, name)
            if (
                segment.segment_id in reports
                and assets[segment.segment_id].sha256 != candidate.audio.sha256
            ):
                raise ValueError("fitted candidate changed during staging")
            if (
                segment.segment_id not in reports
                and assets[segment.segment_id].sha256 != segment.audio.sha256
            ):
                raise ValueError("source audio changed during staging")
        track = _assemble_verified(
            request, staging, destination, assets, digest(manifest), MixedTimelineTrack
        )
        try:
            if validate_mixed_result(mixed_root) != manifest:
                raise ValueError("mixed result changed during assembly")
            for root, report, candidate in reports.values():
                if (
                    read_record(root / "speed-fit.json", SpeedFitReport) != report
                    or describe_audio(root, candidate.audio.path) != candidate.audio
                ):
                    raise ValueError("fit input changed during assembly")
            receipt = {
                "record_type": "maya_fitted_mixed_track_receipt",
                "schema_version": "1.0",
                "mixed_digest": digest(manifest),
                "request_digest": digest(request),
                "timeline_digest": digest(track),
                "fit_reports": [
                    report.model_dump(mode="json") for _, report, _ in reports.values()
                ],
                "review_required": True,
            }
            (destination / "fit-receipts.json").write_text(
                __import__("json").dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
        except BaseException:
            (destination / "timeline.json").unlink(missing_ok=True)
            (destination / "failure.json").write_text('{"error":"fit validation failed"}\n')
            raise
    return track


# Assemble measured asymmetric fits, optionally using approved slack.


class AsymmetricTimelineReceipt(Contract):
    record_type: Literal["maya_asymmetric_timeline"] = "maya_asymmetric_timeline"
    schema_version: Literal["1.0"] = "1.0"
    plan_digest: Sha256
    request_digest: Sha256
    result_digest: Sha256
    timeline_digest: Sha256
    fit_digests: dict[str, Sha256]
    review_required: Literal[True] = True
    description: Literal[
        "Experimental speech-only track; content, voice and timing require review."
    ] = "Experimental speech-only track; content, voice and timing require review."


def _assemble_slack_verified(
    request: SynthesisRequest,
    audio_root: Path,
    destination: Path,
    assets: dict[str, AudioAsset],
    plan: SlackAsymmetricResultPlan,
) -> TimelineTrack:
    """Assemble slack-adjusted and VAD-onset-aligned audio into a verified TimelineTrack."""
    inputs = ReviewInputs.model_validate_json(
        json.dumps(request.model_dump(mode="json", include=set(ReviewInputs.model_fields)))
    )
    formats = {
        (audio.sample_rate, audio.channels, audio.sample_width_bytes) for audio in assets.values()
    }
    if len(formats) != 1:
        raise ValueError("timeline audio formats differ; no implicit resampling")
    rate, channels, width = formats.pop()
    if channels != 1 or width != 2:
        raise ValueError("timeline intermediate requires mono PCM16")
    if rate != plan.sample_rate:
        raise ValueError("staged audio sample rate differs from slack plan")
    timing = analyze_timing(
        inputs,
        TimingAudioMap(
            schema_version="1.0",
            record_type="maya_timing_audio_map",
            inputs_digest=digest(inputs),
            audio=assets,
        ),
        audio_root,
        TimingPolicy(sample_rate=rate),
    )
    if timing.missing_segment_ids:
        raise ValueError("incomplete speech cannot be placed; review the timing report")

    texts = {item.segment_id: item.text for item in inputs.translation.translations}
    placements: list[TimelinePlacement] = []
    previous_end = 0
    for item, segment in zip(plan.items, request.segments.segments, strict=True):
        if item.segment_id != segment.segment_id:
            raise ValueError("slack plan segment order differs from request")
        audio = assets[item.segment_id]
        start = item.slot_start_sample + item.onset_offset_samples
        end = start + audio.sample_count
        effective_end = item.slot_start_sample + item.effective_slot_samples
        if start < previous_end or end > effective_end or end > timing.timeline_samples:
            raise ValueError(
                "slack timeline placement overlaps, exceeds effective slot, or escapes the excerpt"
            )
        start_ms, end_ms = _milliseconds(start, rate), _milliseconds(end, rate)
        if start_ms >= end_ms:
            raise ValueError("clip is too short for millisecond subtitle timing")
        placements.append(
            TimelinePlacement(
                segment_id=item.segment_id,
                audio_sha256=audio.sha256,
                source_start_seconds=segment.start_seconds,
                excerpt_start_sample=start,
                excerpt_end_sample=end,
                cue_start_milliseconds=start_ms,
                cue_end_milliseconds=end_ms,
                text=texts[item.segment_id],
            )
        )
        previous_end = end

    destination.mkdir(parents=True, exist_ok=False)
    try:
        track_path = destination / "speech.wav"
        with wave.open(str(track_path), "wb") as output:
            output.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            cursor = 0
            for placement in placements:
                _zeros(output, placement.excerpt_start_sample - cursor, width)
                audio = assets[placement.segment_id]
                with wave.open(str(contained_file(audio_root, audio.path)), "rb") as source:
                    if source.getparams()[:4] != (channels, width, rate, audio.sample_count):
                        raise ValueError("audio header changed after timeline preflight")
                    while data := source.readframes(65536):
                        output.writeframesraw(data)
                cursor = placement.excerpt_end_sample
            _zeros(output, timing.timeline_samples - cursor, width)
        track = describe_audio(destination, "speech.wav")
        if track.sample_count != timing.timeline_samples:
            raise ValueError("assembled PCM differs from the full excerpt length")
        with wave.open(str(track_path), "rb") as assembled:
            for placement in placements:
                audio = assets[placement.segment_id]
                with wave.open(str(contained_file(audio_root, audio.path)), "rb") as source:
                    assembled.setpos(placement.excerpt_start_sample)
                    while expected := source.readframes(65536):
                        if assembled.readframes(len(expected) // width) != expected:
                            raise ValueError("placed PCM differs from the original generation")
                if describe_audio(audio_root, audio.path) != audio:
                    raise ValueError("generation changed during timeline assembly")
        cues = []
        for index, placement in enumerate(placements, 1):
            text = " ".join(placement.text.split())
            cues.append(
                f"{index}\n{_srt_time(placement.cue_start_milliseconds)} --> "
                f"{_srt_time(placement.cue_end_milliseconds)}\n{text}\n\n"
            )
        (destination / "subtitles.en.srt").write_text("".join(cues), encoding="utf-8")
        write_record_new(destination / "timing.json", timing)
        timing_review = timing.status != "fits_approved_slots" or any(
            item.borrowed_samples > 0 or item.onset_offset_samples > 0 for item in plan.items
        )
        record = TimelineTrack(
            schema_version="1.0",
            record_type="maya_timeline_track",
            status="diagnostic_track_complete",
            job_id=request.job_id,
            attempt_id=request.attempt_id,
            source_sha256=request.source.source_sha256,
            request_digest=digest(request),
            result_digest=plan.result_digest,
            timeline=request.source.excerpt,
            sample_rate=rate,
            placements=placements,
            track=track,
            subtitles=describe_file(destination, "subtitles.en.srt"),
            timing_report=describe_file(destination, "timing.json"),
            timing_review_required=timing_review,
            speech_only_replacement=True,
            audio_samples_modified=False,
            video_muxed=False,
            source_timing_basis="approved_request_boundaries",
            perceptual_sync_verified=False,
        )
        write_record_new(destination / "timeline.json", record)
        return record
    except BaseException as error:
        (destination / "failure.json").write_text(json.dumps({"error": str(error)}) + "\n")
        raise


def assemble_asymmetric_track(
    request_root: Path,
    result_root: Path,
    plan: AsymmetricResultPlan | SlackAsymmetricResultPlan,
    fit_roots: list[Path],
    destination: Path,
) -> TimelineTrack:
    """Place validated candidates in approved (or slack-adjusted) slots as a diagnostic track.

    Unchanged segments come from the validated result. Stretched segments must
    have measured plan-bound receipts. No video muxing occurs.
    """
    if isinstance(plan, SlackAsymmetricResultPlan):
        plan = SlackAsymmetricResultPlan.model_validate_json(plan.model_dump_json())
    else:
        plan = AsymmetricResultPlan.model_validate_json(plan.model_dump_json())
    roots = [request_root, result_root, *fit_roots]
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("timeline output must be outside all input roots")
    reports = verify_asymmetric_receipts(request_root, result_root, plan, fit_roots)
    report_roots = {
        read_record(root / "asymmetric-fit.json", MeasuredAsymmetricFit).segment_id: root
        for root in fit_roots
    }
    request = validate_request_bundle(request_root)
    with tempfile.TemporaryDirectory(prefix="maya-asymmetric-track-") as temporary:
        staging = Path(temporary)
        assets: dict[str, AudioAsset] = {}
        for item in plan.items:
            if item.status == "unchanged":
                asset, root = item.source_audio, result_root
            else:
                report = reports[item.segment_id]
                assert report.candidate is not None
                asset, root = report.candidate, report_roots[item.segment_id]
            source = contained_file(root, asset.path)
            name = f"{item.segment_id}.wav"
            shutil.copyfile(source, staging / name)
            copied = describe_audio(staging, name)
            if copied.sha256 != asset.sha256 or copied.sample_count != asset.sample_count:
                raise ValueError("fit audio changed during staging")
            assets[item.segment_id] = copied
        if isinstance(plan, SlackAsymmetricResultPlan):
            track = _assemble_slack_verified(request, staging, destination, assets, plan)
        else:
            track = _assemble_verified(
                request, staging, destination, assets, plan.result_digest, TimelineTrack
            )
        try:
            rechecked = verify_asymmetric_receipts(request_root, result_root, plan, fit_roots)
            if rechecked != reports or validate_request_bundle(request_root) != request:
                raise ValueError("asymmetric inputs changed during assembly")
            receipt = AsymmetricTimelineReceipt(
                plan_digest=digest(plan),
                request_digest=plan.request_digest,
                result_digest=plan.result_digest,
                timeline_digest=digest(track),
                fit_digests={segment_id: digest(report) for segment_id, report in reports.items()},
            )
            write_record_new(destination / "asymmetric-timeline.json", receipt)
        except BaseException as exc:
            (destination / "timeline.json").unlink(missing_ok=True)
            (destination / "failure.json").write_text(json.dumps({"error": str(exc)}) + "\n")
            raise
    return track
