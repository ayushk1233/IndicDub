"""Review-only tempo proposals based on verified source VAD and result audio.

This plans from measured input WAV lengths. It does not stretch or trim audio,
verify a phrase boundary, authorize borrowing, or establish perceptual quality.
Any candidate must be measured and its actual placement independently checked.
"""

import math
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.bundles.io import (
    describe_audio,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import AudioAsset, Contract, Identifier, Sha256, digest
from maya_dub.rubberband import RubberbandBackend, stretch_rubberband
from maya_dub.slack_placement import (
    SamplePlacement,
    SlackEvidence,
    SlackPlacementCheck,
    _sample,
    check_slack_placements,
    validate_slack_observation,
)
from maya_dub.speech_activity import SpeechActivityResult


class SourceSlackFitItem(Contract):
    segment_id: Identifier
    source_audio: AudioAsset
    slot_start_sample: Annotated[int, Field(ge=0)]
    slot_end_sample: Annotated[int, Field(gt=0)]
    max_borrow_samples: Annotated[int, Field(ge=0)]
    placement_start_sample: int | None = None
    predicted_end_sample: int | None = None
    predicted_borrow_samples: int | None = None
    previous_tempo: float | None = None
    proposed_tempo: float | None = None
    status: Literal["unchanged", "stretch", "needs_compact", "infeasible", "blocked"]


class SourceSlackFitPlan(Contract):
    record_type: Literal["maya_source_slack_fit_plan"] = "maya_source_slack_fit_plan"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    excerpt_audio_sha256: Sha256
    vad_observation_sha256: Sha256
    sample_rate: Annotated[int, Field(gt=0)]
    items: list[SourceSlackFitItem]
    feasible: bool
    requires_review: Literal[True] = True
    note: Literal[
        "Prediction only: VAD may miss speech; measure every candidate and review timing."
    ] = "Prediction only: VAD may miss speech; measure every candidate and review timing."


def plan_source_slack_fit(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    *,
    derived_root: Path | None = None,
) -> SourceSlackFitPlan:
    """Propose no-slowdown primary tempos using inward-rounded, source-bound slack.

    Fit limits are 1.18x maximum and 0.10 adjacent delta. This plans source
    originals only; text variants must be synthesized and validated separately.
    The next start can move later to avoid a collision, which is review-only.
    """
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    evidence = validate_slack_observation(
        request_root, job, activity, evidence, derived_root=derived_root
    )
    audio_by_id = {item.segment_id: item.audio for item in result.segments}
    if any(audio is None for audio in audio_by_id.values()):
        raise ValueError("result has missing audio")
    formats = {
        (audio.sample_rate, audio.channels, audio.sample_width_bytes)
        for audio in audio_by_id.values()
    }
    if len(formats) != 1:
        raise ValueError("result audio must use one common format")
    rate, channels, width = formats.pop()
    if channels != 1 or width != 2:
        raise ValueError("result audio must be mono PCM16")
    origin = request.source.excerpt.start_seconds
    previous_end = 0
    previous_tempo = None
    blocked = False
    items = []
    for segment, observation in zip(request.segments.segments, evidence.observations, strict=True):
        audio = audio_by_id[segment.segment_id]
        slot_start = _sample(segment.start_seconds, origin, rate, ceiling=True)
        slot_end = _sample(segment.slot_end_seconds, origin, rate)
        max_borrow = int(
            (Decimal(str(observation.max_candidate_borrow_seconds)) * rate).to_integral_value(
                rounding=ROUND_FLOOR
            )
        )
        common = dict(
            segment_id=segment.segment_id,
            source_audio=audio,
            slot_start_sample=slot_start,
            slot_end_sample=slot_end,
            max_borrow_samples=max_borrow,
            previous_tempo=previous_tempo,
        )
        if blocked:
            items.append(SourceSlackFitItem(**common, status="blocked"))
            continue
        island = next(
            (
                interval
                for interval in activity.intervals
                if interval.end > segment.start_seconds
                and interval.start < segment.slot_end_seconds
            ),
            None,
        )
        if island is None:
            raise ValueError(f"{segment.segment_id}: no observed source speech onset")
        onset = max(segment.start_seconds, island.start)
        start = max(_sample(onset, origin, rate, ceiling=True), previous_end)
        capacity = slot_end + max_borrow - start
        if start >= slot_end or capacity <= 0:
            items.append(
                SourceSlackFitItem(**common, placement_start_sample=start, status="infeasible")
            )
            blocked = True
            continue
        needed = audio.sample_count / capacity
        if needed > 1.18:
            items.append(
                SourceSlackFitItem(**common, placement_start_sample=start, status="needs_compact")
            )
            blocked = True
            continue
        if audio.sample_count <= capacity:
            tempo = 1.0
            if previous_tempo is not None and previous_tempo - tempo > 0.1 + 1e-12:
                items.append(
                    SourceSlackFitItem(**common, placement_start_sample=start, status="infeasible")
                )
                blocked = True
                continue
        else:
            low = max(1.0, previous_tempo - 0.1) if previous_tempo is not None else 1.0
            high = min(1.18, previous_tempo + 0.1) if previous_tempo is not None else 1.18
            tempo = max(needed, low)
            if tempo > high + 1e-12:
                items.append(
                    SourceSlackFitItem(**common, placement_start_sample=start, status="infeasible")
                )
                blocked = True
                continue
        samples = math.ceil(audio.sample_count / tempo)
        end = start + samples
        if end > slot_end + max_borrow:
            raise ValueError("predicted fit exceeds conservative sample budget")
        items.append(
            SourceSlackFitItem(
                **common,
                placement_start_sample=start,
                predicted_end_sample=end,
                predicted_borrow_samples=max(0, end - slot_end),
                proposed_tempo=tempo,
                status="unchanged" if tempo == 1.0 else "stretch",
            )
        )
        previous_end, previous_tempo = end, tempo
    if not blocked:
        check_slack_placements(
            request_root,
            job,
            activity,
            evidence,
            sample_rate=rate,
            placements=tuple(
                SamplePlacement(x.segment_id, x.placement_start_sample, x.predicted_end_sample)
                for x in items
            ),
            derived_root=derived_root,
        )
    if validate_result_bundle(request, result_root, require_complete=True) != result:
        raise ValueError("result changed during planning")
    validate_slack_observation(request_root, job, activity, evidence, derived_root=derived_root)
    return SourceSlackFitPlan(
        request_digest=digest(request),
        result_digest=digest(result),
        excerpt_audio_sha256=evidence.excerpt_audio_sha256,
        vad_observation_sha256=evidence.vad_observation_sha256,
        sample_rate=rate,
        items=items,
        feasible=not blocked,
    )


def validate_source_slack_fit_plan(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    plan: SourceSlackFitPlan,
    *,
    derived_root: Path | None = None,
) -> SourceSlackFitPlan:
    proposed = SourceSlackFitPlan.model_validate_json(plan.model_dump_json())
    if proposed != plan_source_slack_fit(
        request_root, result_root, job, activity, evidence, derived_root=derived_root
    ):
        raise ValueError("source-bound slack fit plan differs from verified inputs")
    return proposed


# Measure and verify the planned fits.


class SourceSlackMeasuredReceipt(Contract):
    record_type: Literal["maya_source_slack_measured"] = "maya_source_slack_measured"
    schema_version: Literal["1.0"] = "1.0"
    plan_digest: Sha256
    request_digest: Sha256
    result_digest: Sha256
    segment_id: Identifier
    input_audio: AudioAsset
    output_audio: AudioAsset
    placement_start_sample: int
    placement_end_sample: int
    tempo: float
    transformation: Literal["unchanged", "ffmpeg", "cli", "pyrubberband"]
    backend_version: str | None = None
    requires_review: Literal[True] = True


def measure_source_slack_segment(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    plan: SourceSlackFitPlan,
    segment_id: str,
    destination: Path,
    *,
    backend: RubberbandBackend = "auto",
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 600,
    derived_root: Path | None = None,
) -> SourceSlackMeasuredReceipt:
    """Write an immutable candidate receipt after measuring, not predicting, length.

    A segment fitting individually can still overlap a neighbor: callers must
    call ``verify_source_slack_receipts`` over the complete set before assembly.
    """
    plan = validate_source_slack_fit_plan(
        request_root, result_root, job, activity, evidence, plan, derived_root=derived_root
    )
    if not plan.feasible:
        raise ValueError("cannot measure an infeasible plan")
    item = next((item for item in plan.items if item.segment_id == segment_id), None)
    if item is None or item.status not in ("unchanged", "stretch"):
        raise ValueError("segment has no measurable plan item")
    if any(
        destination.resolve().is_relative_to(root.resolve())
        for root in (request_root, result_root, job, *([derived_root] if derived_root else []))
    ):
        raise ValueError("measurement destination must be outside input roots")
    if describe_audio(result_root, item.source_audio.path) != item.source_audio:
        raise ValueError("source audio differs from verified result")
    start, tempo = item.placement_start_sample, item.proposed_tempo
    if start is None or tempo is None:
        raise ValueError("plan item has no placement or tempo")
    destination.mkdir(parents=False, exist_ok=False)
    if item.status == "unchanged":
        output, transformation, version = item.source_audio, "unchanged", None
    else:
        stretched = stretch_rubberband(
            audio_root=result_root,
            audio=item.source_audio,
            destination=destination / "audio",
            tempo=tempo,
            backend=backend,
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            timeout_seconds=timeout_seconds,
        )
        observed = describe_audio(destination / "audio", stretched.audio.path)
        if (
            observed != stretched.audio
            or stretched.tempo != tempo
            or stretched.pitch_semitones != 0.0
            or not stretched.ffmpeg_version
            or (observed.sample_rate, observed.channels, observed.sample_width_bytes)
            != (
                item.source_audio.sample_rate,
                item.source_audio.channels,
                item.source_audio.sample_width_bytes,
            )
        ):
            raise ValueError("measured candidate differs from planned transformation")
        output = observed.model_copy(update={"path": f"audio/{observed.path}"})
        transformation, version = stretched.backend, stretched.ffmpeg_version
    end = start + output.sample_count
    if end > item.slot_end_sample + item.max_borrow_samples:
        raise ValueError("measured candidate exceeds source-bound slack")
    validate_source_slack_fit_plan(
        request_root, result_root, job, activity, evidence, plan, derived_root=derived_root
    )
    receipt = SourceSlackMeasuredReceipt(
        plan_digest=digest(plan),
        request_digest=plan.request_digest,
        result_digest=plan.result_digest,
        segment_id=segment_id,
        input_audio=item.source_audio,
        output_audio=output,
        placement_start_sample=start,
        placement_end_sample=end,
        tempo=tempo,
        transformation=transformation,
        backend_version=version,
    )
    write_record_new(destination / "source-slack-measured.json", receipt)
    return receipt


def verify_source_slack_receipts(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    plan: SourceSlackFitPlan,
    receipt_roots: list[Path],
    *,
    derived_root: Path | None = None,
) -> tuple[dict[str, SourceSlackMeasuredReceipt], SlackPlacementCheck]:
    """Verify every measured WAV and its real placement against the source bounds."""
    plan = validate_source_slack_fit_plan(
        request_root, result_root, job, activity, evidence, plan, derived_root=derived_root
    )
    if not plan.feasible:
        raise ValueError("cannot verify an infeasible plan")
    receipts: dict[str, tuple[Path, SourceSlackMeasuredReceipt]] = {}
    for root in receipt_roots:
        receipt = read_record(root / "source-slack-measured.json", SourceSlackMeasuredReceipt)
        if receipt.segment_id in receipts:
            raise ValueError("duplicate measured receipt")
        receipts[receipt.segment_id] = (root, receipt)
    if set(receipts) != {item.segment_id for item in plan.items}:
        raise ValueError("measured receipts differ from planned segments")
    placements = []
    verified = {}
    for item in plan.items:
        root, receipt = receipts[item.segment_id]
        if (
            receipt.plan_digest != digest(plan)
            or receipt.request_digest != plan.request_digest
            or receipt.result_digest != plan.result_digest
            or receipt.input_audio != item.source_audio
            or receipt.placement_start_sample != item.placement_start_sample
            or receipt.tempo != item.proposed_tempo
            or receipt.placement_end_sample
            != receipt.placement_start_sample + receipt.output_audio.sample_count
        ):
            raise ValueError("measured receipt differs from plan")
        if item.status == "unchanged":
            if (
                receipt.transformation != "unchanged"
                or receipt.backend_version is not None
                or receipt.output_audio != item.source_audio
            ):
                raise ValueError("unchanged receipt differs from original audio")
            output_root = result_root
        elif item.status == "stretch":
            if (
                receipt.transformation not in ("ffmpeg", "cli", "pyrubberband")
                or not receipt.backend_version
            ):
                raise ValueError("stretched receipt lacks backend evidence")
            output_root = root
        else:
            raise ValueError("plan contains an unresolved item")
        output = receipt.output_audio
        if (output.sample_rate, output.channels, output.sample_width_bytes) != (
            item.source_audio.sample_rate,
            item.source_audio.channels,
            item.source_audio.sample_width_bytes,
        ) or describe_audio(output_root, output.path) != output:
            raise ValueError("measured output changed or has a different format")
        placements.append(
            SamplePlacement(
                item.segment_id, receipt.placement_start_sample, receipt.placement_end_sample
            )
        )
        verified[item.segment_id] = receipt
    checked = check_slack_placements(
        request_root,
        job,
        activity,
        evidence,
        sample_rate=plan.sample_rate,
        placements=tuple(placements),
        derived_root=derived_root,
    )
    validate_source_slack_fit_plan(
        request_root, result_root, job, activity, evidence, plan, derived_root=derived_root
    )
    for segment_id, (root, receipt) in receipts.items():
        if read_record(root / "source-slack-measured.json", SourceSlackMeasuredReceipt) != receipt:
            raise ValueError(f"{segment_id}: measured receipt changed during verification")
        output_root = result_root if receipt.transformation == "unchanged" else root
        if describe_audio(output_root, receipt.output_audio.path) != receipt.output_audio:
            raise ValueError(f"{segment_id}: measured audio changed during verification")
    return verified, checked
