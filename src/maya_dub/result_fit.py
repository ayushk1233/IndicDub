"""Fit a validated natural synthesis result onto the excerpt without overlapping speech.

Per-passage tempo candidates are bounded by an explicit speaker-scoped ceiling. When a
passage still exceeds its approved slot, later passages are placed after it with a
measured silence gap rather than being moved backwards or overlapped. Gaps and trailing
silence are allowed; truncation, overlap and implicit stretching are not.

This module is CPU-only. Candidate fit and placement remain technical evidence: spoken
content, listening quality and perceptual synchronization require separate review."""

from __future__ import annotations

import json
import math
import shutil
import wave
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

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
    Identifier,
    Sha256,
    SynthesisRequest,
    digest,
)
from maya_dub.retry_worker import validate_mixed_result
from maya_dub.timeline import TimelinePlacement, TimelineTrack, _milliseconds, _srt_time, _zeros
from maya_dub.timing import SpeedFitPolicy, SpeedFitReport, fit_speed
from maya_dub.timing import _sample_offset as _sample
from maya_dub.video_preview import VideoPreview


class ResultFitItem(Contract):
    segment_id: Identifier
    source_audio: AudioAsset
    natural_samples: Annotated[int, Field(gt=0)]
    slot_samples: Annotated[int, Field(gt=0)]
    cue_start_sample: Annotated[int, Field(ge=0)]
    factor: Annotated[float, Field(ge=1.0, le=2.0)]
    target_samples: Annotated[int, Field(gt=0)]
    decision: Literal[
        "natural_fits",
        "speed_fit",
        "natural_shifted",
        "speed_fit_shifted",
        "natural_early",
        "speed_fit_early",
        "unresolved",
    ]
    shift_samples: Annotated[int, Field(ge=0)]
    early_samples: Annotated[int, Field(ge=0)] = 0
    unresolved_reason: str | None = None


class ResultFitPlan(Contract):
    record_type: Literal["maya_result_fit_plan"] = "maya_result_fit_plan"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    sample_rate: Annotated[int, Field(gt=0)]
    timeline_samples: Annotated[int, Field(gt=0)]
    gap_samples: Annotated[int, Field(ge=0)]
    tolerance_samples: Annotated[int, Field(ge=0)]
    max_speed: Annotated[float, Field(ge=1.0, le=1.5)]
    strict_slots: bool = False
    feasible: bool
    items: list[ResultFitItem]
    notes: list[str]


class ResultFitPlacements(Contract):
    record_type: Literal["maya_fitted_result_placements"] = "maya_fitted_result_placements"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    fit_plan_digest: Sha256
    placements: list[TimelinePlacement]
    no_overlap: Literal[True] = True
    review_required: Literal[True] = True


class FittedResultVideoPreview(VideoPreview):
    record_type: Literal["maya_fitted_result_video_preview"]
    fit_plan_digest: Sha256
    fit_receipts_sha256: Sha256


class FittedResultTimelineTrack(TimelineTrack):
    record_type: Literal["maya_fitted_result_timeline_track"]
    source_timing_basis: Literal[
        "reviewed_speed_fit_sequential_no_overlap",
        "reviewed_strict_fixed_slots",
    ]
    fit_plan_digest: Sha256
    fit_receipts_sha256: Sha256


def _segments(request: SynthesisRequest):
    return {segment.segment_id: segment for segment in request.segments.segments}


def plan_result_fit(
    request_root: Path,
    result_root: Path,
    max_speed: float,
    gap_seconds: float = 0.05,
    strict_slots: bool = False,
) -> ResultFitPlan:
    """Plan bounded tempo plus sequential no-overlap placement.

    A passage that fits naturally is never sped up. An overlong passage is sped up to
    its approved slot when that stays within the ceiling; otherwise it receives the
    ceiling factor and pushes later passages forward. Later overlong passages absorb
    residual overflow up to the same ceiling before the plan is declared infeasible.
    """
    if not 1.0 <= max_speed <= 1.5:
        raise ValueError("maximum speed must be between 1 and 1.5")
    if not 0.0 <= gap_seconds <= 1.0:
        raise ValueError("gap must be between 0 and 1 second")
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    audio = {segment.segment_id: segment.audio for segment in result.segments}
    formats = {
        (item.sample_rate, item.channels, item.sample_width_bytes) for item in audio.values()
    }
    if len(formats) != 1:
        raise ValueError("fit planning requires one audio format")
    rate, channels, width = formats.pop()
    if channels != 1 or width != 2:
        raise ValueError("fit planning requires mono PCM16 audio")
    if set(audio) != set(_segments(request)):
        raise ValueError("result segments differ from the approved request")
    origin = request.source.excerpt.start_seconds
    timeline_samples = _sample(request.source.excerpt.end_seconds, origin, rate)
    gap_samples = int(round(gap_seconds * rate))
    # atempo output length is not exactly input/factor; allow a bounded measurement
    # tolerance so a ceiling factor is not rejected for a few milliseconds.
    tolerance_samples = max(1, int(round(0.02 * rate)))
    cues = list(request.segments.segments)
    natural = [audio[cue.segment_id].sample_count for cue in cues]
    slots = [
        _sample(cue.slot_end_seconds, origin, rate) - _sample(cue.start_seconds, origin, rate)
        for cue in cues
    ]
    starts = [_sample(cue.start_seconds, origin, rate) for cue in cues]
    if any(slot <= 0 for slot in slots):
        raise ValueError("approved slot collapses at the sample rate")
    if strict_slots:
        strict_items = []
        feasible = True
        for index, cue in enumerate(cues):
            count = natural[index]
            slot = slots[index]
            if count <= slot:
                factor = 1.0
                target = count
                decision = "natural_fits"
                reason = None
            else:
                factor = min(math.ceil(count / slot * 1000) / 1000, max_speed)
                target = slot
                required = int(
                    (Decimal(count) / Decimal(str(factor))).to_integral_value(
                        rounding=ROUND_CEILING
                    )
                )
                if factor <= 1.0 or required > slot:
                    decision = "unresolved"
                    reason = (
                        f"{required} samples at {factor:.3f}x still exceed the {slot}-sample slot"
                    )
                    feasible = False
                else:
                    decision = "speed_fit"
                    reason = None
            strict_items.append(
                ResultFitItem(
                    segment_id=cue.segment_id,
                    source_audio=audio[cue.segment_id],
                    natural_samples=count,
                    slot_samples=slot,
                    cue_start_sample=starts[index],
                    factor=factor,
                    target_samples=target,
                    decision=decision,
                    shift_samples=0,
                    unresolved_reason=reason,
                )
            )
        return ResultFitPlan(
            request_digest=digest(request),
            result_digest=digest(result),
            sample_rate=rate,
            timeline_samples=timeline_samples,
            gap_samples=gap_samples,
            tolerance_samples=tolerance_samples,
            max_speed=max_speed,
            strict_slots=True,
            feasible=feasible,
            items=strict_items,
            notes=[
                "Every passage is placed at its approved slot start and must finish "
                "inside that slot; no shifting, borrowing, overlap or truncation.",
                "A factor above 1 is a technical candidate pending measured fit and "
                "content/listening review.",
                "Unresolved passages need faithful shorter wording or a separately "
                "reviewed speed ceiling.",
            ],
        )
    factors = [
        1.0 if count <= slot else min(math.ceil(count / slot * 1000) / 1000, max_speed)
        for count, slot in zip(natural, slots, strict=True)
    ]

    def targets(values: list[float]) -> list[int]:
        return [
            max(1, math.ceil(count / factor) + (tolerance_samples if factor > 1 else 0))
            for count, factor in zip(natural, values, strict=True)
        ]

    def placements(sizes: list[int]) -> list[int]:
        start = 0
        result_starts = []
        for index, (cue_start, size) in enumerate(zip(starts, sizes, strict=True)):
            start = max(cue_start, start if index == 0 else start + gap_samples)
            result_starts.append(start)
            start += size
        return result_starts

    feasible = False
    for _ in range(4000):
        sizes = targets(factors)
        result_starts = placements(sizes)
        overflow = result_starts[-1] + sizes[-1] - timeline_samples
        if overflow <= 0:
            feasible = True
            break
        candidates = [
            index
            for index, factor in enumerate(factors)
            if natural[index] > slots[index] and factor < max_speed - 1e-9
        ]
        if not candidates:
            break
        index = candidates[-1]
        factors[index] = min(max_speed, round(factors[index] + 0.005, 6))
    sizes = targets(factors)
    result_starts = placements(sizes)
    early_final = 0
    overflow = result_starts[-1] + sizes[-1] - timeline_samples
    if overflow > 0 and len(cues) > 1:
        # The last passage may use real silence before its cue rather than being
        # forced past the ceiling or past the end of the excerpt.
        previous_end = result_starts[-2] + sizes[-2]
        room = result_starts[-1] - (previous_end + gap_samples)
        if room >= overflow:
            result_starts[-1] -= overflow
            early_final = overflow
            overflow = 0
    feasible = overflow <= 0
    items = []
    for index, cue in enumerate(cues):
        own_start = starts[index]
        shift = result_starts[index] - own_start
        early = early_final if index == len(cues) - 1 else 0
        shift = max(shift, 0)
        if factors[index] <= 1.0:
            decision = (
                "natural_early" if early else "natural_fits" if shift == 0 else "natural_shifted"
            )
        else:
            decision = (
                "speed_fit_early" if early else "speed_fit" if shift == 0 else "speed_fit_shifted"
            )
        items.append(
            ResultFitItem(
                segment_id=cue.segment_id,
                source_audio=audio[cue.segment_id],
                natural_samples=natural[index],
                slot_samples=slots[index],
                cue_start_sample=own_start,
                factor=factors[index],
                target_samples=sizes[index],
                decision=decision,
                shift_samples=shift,
                early_samples=early,
            )
        )
    return ResultFitPlan(
        request_digest=digest(request),
        result_digest=digest(result),
        sample_rate=rate,
        timeline_samples=timeline_samples,
        gap_samples=gap_samples,
        tolerance_samples=tolerance_samples,
        max_speed=max_speed,
        feasible=feasible,
        items=items,
        notes=[
            "Gaps and trailing silence are allowed; overlap, truncation and global speed "
            "changes are not.",
            "A factor above 1 is a technical candidate pending content and listening review.",
            "Shifts are measured against the approved cue starts; only the final passage "
            "may start early, and only inside measured silence bounded by the previous end.",
        ],
    )


def fit_result_segment(
    request_root: Path,
    result_root: Path,
    plan: ResultFitPlan,
    segment_id: str,
    policy: SpeedFitPolicy,
    destination: Path,
) -> SpeedFitReport:
    """Measure a fitting tempo candidate for one planned passage.

    The plan target (not the original slot) is the budget, so a shifted passage is
    fitted only as much as the policy allows. Natural-fit passages are not transformed.
    """
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    if plan.request_digest != digest(request) or plan.result_digest != digest(result):
        raise ValueError("fit plan belongs to a different request or result")
    item = next((row for row in plan.items if row.segment_id == segment_id), None)
    if item is None:
        raise ValueError("segment is not in the fit plan")
    if item.factor <= 1.0:
        raise ValueError("planned passage already fits naturally; no speed fit is required")
    if policy.maximum_factor != plan.max_speed:
        raise ValueError("fit policy ceiling differs from the plan")
    return fit_speed(
        audio_root=result_root,
        audio=item.source_audio,
        request_digest=plan.request_digest,
        segment_id=segment_id,
        slot_samples=item.target_samples,
        policy=policy,
        destination=destination,
    )


def verify_fit_report(plan: ResultFitPlan, item: ResultFitItem, root: Path) -> SpeedFitReport:
    """Validate one fit report and its selected candidate against the plan."""
    report = read_record(root / "speed-fit.json", SpeedFitReport)
    if (
        report.segment_id != item.segment_id
        or report.request_digest != plan.request_digest
        or report.source_audio != item.source_audio
        or report.slot_samples != item.target_samples
        or report.policy.maximum_factor != plan.max_speed
        or item.factor <= 1.0
    ):
        raise ValueError("fit report does not match the plan or source audio")
    index = report.selected_candidate_index
    if report.status != "candidate_fits" or index is None:
        raise ValueError("fit report has no selected candidate")
    if not 0 <= index < len(report.candidates):
        raise ValueError("fit report candidate index is invalid")
    candidate = report.candidates[index]
    if (
        not candidate.fits
        or candidate.factor <= 1.0
        or candidate.factor > plan.max_speed
        or candidate.audio.sample_count > item.target_samples
        or describe_audio(root, candidate.audio.path) != candidate.audio
    ):
        raise ValueError("fitted candidate is invalid or changed")
    return report


def _verified_reports(
    request: SynthesisRequest,
    result,
    plan: ResultFitPlan,
    fit_roots: list[Path],
) -> dict[str, tuple[Path, SpeedFitReport, AudioAsset]]:
    items = {item.segment_id: item for item in plan.items}
    reports: dict[str, tuple[Path, SpeedFitReport, AudioAsset]] = {}
    for root in fit_roots:
        report = read_record(root / "speed-fit.json", SpeedFitReport)
        if report.segment_id in reports or report.segment_id not in items:
            raise ValueError("duplicate or unknown fit segment")
        report = verify_fit_report(plan, items[report.segment_id], root)
        reports[report.segment_id] = (
            root,
            report,
            report.candidates[report.selected_candidate_index].audio,
        )
    required = {item.segment_id for item in plan.items if item.factor > 1.0}
    if set(reports) != required:
        raise ValueError("fitted segments differ from the plan")
    return reports


def assemble_fitted_result_track(
    request_root: Path,
    result_root: Path,
    plan_path: Path,
    fit_roots: list[Path],
    destination: Path,
) -> FittedResultTimelineTrack:
    """Assemble the planned candidates sequentially, preserving exact samples."""
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    plan = read_record(plan_path, ResultFitPlan)
    if (
        plan.request_digest != digest(request)
        or plan.result_digest != digest(result)
        or not plan.feasible
    ):
        raise ValueError("fit plan is not feasible or belongs to other inputs")
    for root in (request_root, result_root, plan_path, *fit_roots):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("timeline output must not modify input directories")
    if destination.exists() or destination.is_symlink():
        raise ValueError("timeline destination already exists")
    reports = _verified_reports(request, result, plan, fit_roots)
    items = {item.segment_id: item for item in plan.items}
    rate = plan.sample_rate
    gaps = plan.gap_samples

    staged = {}
    for segment in request.segments.segments:
        item = items[segment.segment_id]
        if segment.segment_id in reports:
            root, _, candidate = reports[segment.segment_id]
            source = contained_file(root, candidate.path)
            expected = candidate
        else:
            source = contained_file(result_root, result_by_id(result, segment.segment_id).path)
            expected = item.source_audio
        staged[segment.segment_id] = (source, expected)

    measured = {sid: expected.sample_count for sid, (_, expected) in staged.items()}
    starts = []
    cursor = 0
    if plan.strict_slots:
        for segment in request.segments.segments:
            item = items[segment.segment_id]
            size = measured[segment.segment_id]
            if size > item.slot_samples:
                raise ValueError(
                    f"passage {segment.segment_id} exceeds its strict slot by "
                    f"{size - item.slot_samples} samples"
                )
            start = item.cue_start_sample
            if start < cursor:
                raise ValueError("strict slot placements overlap")
            starts.append(start)
            cursor = start + size
    else:
        for index, segment in enumerate(request.segments.segments):
            item = items[segment.segment_id]
            start = max(
                item.cue_start_sample - item.early_samples,
                0 if index == 0 else cursor + gaps,
            )
            starts.append(start)
            cursor = start + measured[segment.segment_id]
    if cursor > plan.timeline_samples:
        raise ValueError("measured fits escape the excerpt; re-plan with a higher ceiling")

    destination.mkdir(parents=True, exist_ok=False)
    try:
        track_path = destination / "speech.wav"
        placements = []
        texts = {row.segment_id: row.text for row in request.translation.translations}
        with wave.open(str(track_path), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            position = 0
            for segment, start in zip(request.segments.segments, starts, strict=True):
                size = measured[segment.segment_id]
                _zeros(output, start - position, 2)
                source_path, expected = staged[segment.segment_id]
                with wave.open(str(source_path), "rb") as source:
                    if source.getparams()[:4] != (1, 2, rate, expected.sample_count):
                        raise ValueError("candidate header differs from its asset")
                    while data := source.readframes(65536):
                        output.writeframesraw(data)
                position = start + size
                start_ms = _milliseconds(start, rate)
                end_ms = _milliseconds(position, rate)
                placements.append(
                    TimelinePlacement(
                        segment_id=segment.segment_id,
                        audio_sha256=expected.sha256,
                        source_start_seconds=segment.start_seconds,
                        excerpt_start_sample=start,
                        excerpt_end_sample=position,
                        cue_start_milliseconds=start_ms,
                        cue_end_milliseconds=end_ms,
                        text=texts[segment.segment_id],
                    )
                )
            _zeros(output, plan.timeline_samples - position, 2)
        track = describe_audio(destination, "speech.wav")
        if track.sample_count != plan.timeline_samples:
            raise ValueError("assembled PCM differs from the excerpt length")
        cues = "".join(
            f"{index}\n{_srt_time(row.cue_start_milliseconds)} --> "
            f"{_srt_time(row.cue_end_milliseconds)}\n{' '.join(row.text.split())}\n\n"
            for index, row in enumerate(placements, 1)
        )
        (destination / "subtitles.en.srt").write_text(cues, encoding="utf-8")
        placements_record = ResultFitPlacements(
            request_digest=digest(request),
            result_digest=digest(result),
            fit_plan_digest=digest(plan),
            placements=placements,
        )
        write_record_new(destination / "placements.json", placements_record)
        receipt = {
            "record_type": "maya_fitted_result_receipt",
            "schema_version": "1.0",
            "request_digest": digest(request),
            "result_digest": digest(result),
            "fit_plan_digest": digest(plan),
            "timeline_digest": digest(track),
            "fit_reports": [report.model_dump(mode="json") for _, report, _ in reports.values()],
            "review_required": True,
        }
        (destination / "fit-receipts.json").write_text(json.dumps(receipt, indent=2) + "\n")
        record = FittedResultTimelineTrack(
            schema_version="1.0",
            record_type="maya_fitted_result_timeline_track",
            status="diagnostic_track_complete",
            job_id=request.job_id,
            attempt_id=request.attempt_id,
            source_sha256=request.source.source_sha256,
            request_digest=digest(request),
            result_digest=digest(result),
            timeline=request.source.excerpt,
            sample_rate=rate,
            placements=placements,
            track=track,
            subtitles=describe_file(destination, "subtitles.en.srt"),
            timing_report=describe_file(destination, "placements.json"),
            timing_review_required=True,
            speech_only_replacement=True,
            audio_samples_modified=False,
            video_muxed=False,
            source_timing_basis=(
                "reviewed_strict_fixed_slots"
                if plan.strict_slots
                else "reviewed_speed_fit_sequential_no_overlap"
            ),
            perceptual_sync_verified=False,
            fit_plan_digest=digest(plan),
            fit_receipts_sha256=describe_file(destination, "fit-receipts.json").sha256,
        )
        write_record_new(destination / "timeline.json", record)
        return record
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def result_by_id(result, segment_id: str) -> AudioAsset:
    for segment in result.segments:
        if segment.segment_id == segment_id:
            return segment.audio
    raise ValueError("result is missing a requested segment")


def mux_fitted_result_preview(
    job: Path,
    request_root: Path,
    result_root: Path,
    plan_path: Path,
    fit_roots: list[Path],
    track_root: Path,
    destination: Path,
    config,
):
    """Rebuild a fitted natural track from its plan/receipts, then mux the ingested picture."""
    import tempfile

    from maya_dub.media import IngestRecord
    from maya_dub.video_preview import _mux_verified_preview

    request = validate_request_bundle(request_root)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != request.source or job.name != request.job_id:
        raise ValueError("job source differs from approved request")
    if describe_file(job, ingest.source_copy.path) != ingest.source_copy:
        raise ValueError("source snapshot changed")
    if describe_file(job, ingest.preview.path) != ingest.preview:
        raise ValueError("ingested preview changed")
    timeline = read_record(track_root / "timeline.json", FittedResultTimelineTrack)
    receipt = describe_file(track_root, "fit-receipts.json")
    for root in (job, request_root, result_root, track_root, *fit_roots):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("preview output must not modify input directories")

    def check_inputs() -> None:
        if read_record(track_root / "timeline.json", FittedResultTimelineTrack) != timeline:
            raise ValueError("timeline changed during preview")
        if describe_audio(track_root, timeline.track.path) != timeline.track:
            raise ValueError("speech track differs from timeline record")
        if describe_file(track_root, timeline.subtitles.path) != timeline.subtitles:
            raise ValueError("subtitle file differs from timeline record")
        if describe_file(track_root, timeline.timing_report.path) != timeline.timing_report:
            raise ValueError("placement record differs from timeline record")
        if describe_file(track_root, "fit-receipts.json") != receipt:
            raise ValueError("fit receipts changed during preview")
        with tempfile.TemporaryDirectory(prefix="maya-fitted-result-recheck-") as temp:
            rebuilt_path = Path(temp) / "track"
            rebuilt = assemble_fitted_result_track(
                request_root, result_root, plan_path, fit_roots, rebuilt_path
            )
            if rebuilt != timeline or describe_file(rebuilt_path, "fit-receipts.json") != receipt:
                raise ValueError("fitted timeline or receipts differ from verified inputs")

    check_inputs()

    preview = _mux_verified_preview(
        job,
        request,
        ingest,
        track_root,
        timeline,
        destination,
        config,
        preview_class=FittedResultVideoPreview,
        extra_fields={
            "record_type": "maya_fitted_result_video_preview",
            "fit_plan_digest": timeline.fit_plan_digest,
            "fit_receipts_sha256": receipt.sha256,
        },
        revalidate=check_inputs,
    )
    return preview


# Plan segment fit against approved slots without asserting spoken-content quality


class FitPlanItem(Contract):
    segment_id: Identifier
    audio_sha256: Sha256
    audio_samples: Annotated[int, Field(gt=0)]
    slot_samples: Annotated[int, Field(gt=0)]
    sample_rate: Annotated[int, Field(gt=0)]
    minimum_estimated_speed: Annotated[float, Field(gt=0)]
    decision: Literal["natural_fits", "speed_candidate", "exceeds_policy"]
    transcript_reviewed: Literal[True] = True
    generated_content_verified: Literal[False] = False


class FitPlan(Contract):
    record_type: Literal["maya_segment_fit_plan"] = "maya_segment_fit_plan"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    mixed_digest: Sha256
    max_speed: Annotated[float, Field(ge=1.0, le=1.5)]
    items: list[FitPlanItem]
    listening_review_required: Literal[True] = True
    estimates_are_measured_outputs: Literal[False] = False


def plan_mixed_fit(mixed_root: Path, max_speed: float) -> FitPlan:
    """Compute conservative per-cue starting ratios using the approved request.

    No model or transformation runs here.  User-reviewed text does not imply that
    generated audio contains those words; callers must obtain content evidence.
    """
    manifest = validate_mixed_result(mixed_root)
    request = validate_request_bundle(mixed_root / "target_request")
    if not 1.0 <= max_speed <= 1.5:
        raise ValueError("maximum speed must be between 1 and 1.5")
    segments = {item.segment_id: item for item in manifest.segments}
    rows = []
    origin = request.source.excerpt.start_seconds
    for cue in request.segments.segments:
        audio = segments[cue.segment_id].audio
        start = _sample(cue.start_seconds, origin, audio.sample_rate)
        end = _sample(cue.slot_end_seconds, origin, audio.sample_rate)
        budget = end - start
        if budget <= 0:
            raise ValueError("slot collapses at audio sample rate")
        ratio = audio.sample_count / budget
        decision = (
            "natural_fits"
            if audio.sample_count <= budget
            else "speed_candidate"
            if ratio <= max_speed
            else "exceeds_policy"
        )
        rows.append(
            FitPlanItem(
                segment_id=cue.segment_id,
                audio_sha256=audio.sha256,
                audio_samples=audio.sample_count,
                slot_samples=budget,
                sample_rate=audio.sample_rate,
                minimum_estimated_speed=ratio,
                decision=decision,
            )
        )
    return FitPlan(
        request_digest=digest(request),
        mixed_digest=digest(manifest),
        max_speed=max_speed,
        items=rows,
    )


def fit_mixed_segment(mixed_root: Path, segment_id: str, policy, destination: Path):
    """Prepare a measured speed candidate from a verified mixed result and cue.

    This is a technical candidate only. Spoken content and listening still need
    verification, including after any waveform transformation.
    """
    from maya_dub.contracts import AudioAsset
    from maya_dub.timing import SpeedFitPolicy, fit_speed

    policy = SpeedFitPolicy.model_validate_json(policy.model_dump_json())
    plan = plan_mixed_fit(mixed_root, policy.maximum_factor)
    item = next((row for row in plan.items if row.segment_id == segment_id), None)
    if item is None:
        raise ValueError("segment is not in the verified request")
    manifest = validate_mixed_result(mixed_root)
    segment = next(row for row in manifest.segments if row.segment_id == segment_id)
    prefix = "source_result" if segment.origin == "source_result" else "retry"
    audio = segment.audio.model_dump(mode="json")
    audio["path"] = f"{prefix}/{segment.audio.path}"
    return fit_speed(
        audio_root=mixed_root,
        audio=AudioAsset.model_validate(audio),
        request_digest=plan.request_digest,
        segment_id=segment_id,
        slot_samples=item.slot_samples,
        policy=policy,
        destination=destination,
    )
