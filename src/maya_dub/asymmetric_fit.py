"""Plan strict-slot tempo adjustments and measure and verify the fitted audio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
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
from maya_dub.timing import _sample_offset as _sample


class FitStatus(StrEnum):
    UNCHANGED = "unchanged"
    STRETCH = "stretch"
    OVERFLOW_NEEDS_COMPACT = "overflow_needs_compact"
    INFEASIBLE = "infeasible"


@dataclass(frozen=True)
class VadOnsetAlignment:
    onset_offset_samples: int
    onset_offset_seconds: float
    trailing_silence_samples: int
    slot_samples: int
    speech_samples: int


@dataclass(frozen=True)
class FitPlan:
    status: FitStatus
    tempo: float | None
    required_tempo: float
    slot_samples: int
    emergency: bool = False
    reason: str = ""
    borrowed_samples: int = 0
    borrowed_seconds: float = 0.0
    effective_slot_samples: int | None = None
    onset_offset_samples: int = 0
    onset_offset_seconds: float = 0.0
    trailing_silence_samples: int = 0


def _validate_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def align_underfill_to_vad_onset(
    *,
    audio_samples: int,
    slot_samples: int,
    sample_rate: int = 24000,
    vad_onset_offset_s: float = 0.0,
) -> VadOnsetAlignment:
    """Align 1.00x under-filled speech to original VAD onset, leaving trailing silence."""
    _validate_positive_int(audio_samples, "audio sample count")
    _validate_positive_int(slot_samples, "slot sample count")
    _validate_positive_int(sample_rate, "sample rate")
    if not math.isfinite(vad_onset_offset_s) or vad_onset_offset_s < 0.0:
        raise ValueError("vad_onset_offset_s must be finite and nonnegative")
    if audio_samples > slot_samples:
        raise ValueError("audio_samples must not exceed slot_samples for underfill alignment")
    spare_samples = slot_samples - audio_samples
    requested_onset = round(vad_onset_offset_s * sample_rate)
    onset_samples = min(requested_onset, spare_samples)
    trailing_samples = spare_samples - onset_samples
    return VadOnsetAlignment(
        onset_offset_samples=onset_samples,
        onset_offset_seconds=onset_samples / sample_rate,
        trailing_silence_samples=trailing_samples,
        slot_samples=slot_samples,
        speech_samples=audio_samples,
    )


def plan_asymmetric_fit(
    *,
    audio_samples: int,
    slot_samples: int,
    previous_tempo: float | None = None,
    compact: bool = False,
    max_tempo_delta: float = 0.10,
    next_gap_s: float = 0.0,
    sample_rate: int = 24000,
    vad_onset_offset_s: float = 0.0,
) -> FitPlan:
    """Plan a natural-speed or acceleration-only candidate within the slot (or opt-in slack).

    By default (next_gap_s=0.0), fitting is strictly bounded to slot_samples.
    When next_gap_s > 0.12, up to min(max(0.0, next_gap_s - 0.12), 0.50) seconds
    of following silence slack may be borrowed before stretching or requesting
    a compact variant. A primary over 1.18 requests a compact revision. A compact
    candidate can use up to 1.22, with an emergency warning. Continuity is a hard
    limit: no clamp may produce a tempo too slow to fit or silently slow
    underfilled audio. Actual stretched samples can differ from the estimate;
    callers must measure output before accepting it.
    """
    if (
        isinstance(audio_samples, bool)
        or isinstance(slot_samples, bool)
        or not isinstance(audio_samples, int)
        or not isinstance(slot_samples, int)
        or audio_samples <= 0
        or slot_samples <= 0
    ):
        raise ValueError("audio and slot sample counts must be positive integers")
    _validate_positive_int(sample_rate, "sample rate")
    if not math.isfinite(max_tempo_delta) or not 0 <= max_tempo_delta <= 0.10:
        raise ValueError("tempo delta must be finite and between 0 and 0.10")
    if previous_tempo is not None and (
        not math.isfinite(previous_tempo) or not 1.0 <= previous_tempo <= 1.22
    ):
        raise ValueError("previous tempo must be finite and between 1.0 and 1.22")
    if not math.isfinite(next_gap_s) or next_gap_s < 0.0:
        raise ValueError("next_gap_s must be finite and nonnegative")
    if not math.isfinite(vad_onset_offset_s) or vad_onset_offset_s < 0.0:
        raise ValueError("vad_onset_offset_s must be finite and nonnegative")

    raw_required = audio_samples / slot_samples
    if raw_required <= 1.0:
        alignment = align_underfill_to_vad_onset(
            audio_samples=audio_samples,
            slot_samples=slot_samples,
            sample_rate=sample_rate,
            vad_onset_offset_s=vad_onset_offset_s,
        )
        if previous_tempo is not None and abs(previous_tempo - 1.0) > max_tempo_delta + 1e-12:
            return FitPlan(
                FitStatus.INFEASIBLE,
                None,
                raw_required,
                slot_samples,
                reason="natural speed would exceed adjacent tempo continuity limit",
                effective_slot_samples=slot_samples,
            )
        return FitPlan(
            FitStatus.UNCHANGED,
            1.0,
            raw_required,
            slot_samples,
            effective_slot_samples=slot_samples,
            onset_offset_samples=alignment.onset_offset_samples,
            onset_offset_seconds=alignment.onset_offset_seconds,
            trailing_silence_samples=alignment.trailing_silence_samples,
        )

    borrow_s = min(max(0.0, next_gap_s - 0.12), 0.50)
    max_borrow_samples = round(borrow_s * sample_rate)
    continuity_allows_one = (
        previous_tempo is None or abs(previous_tempo - 1.0) <= max_tempo_delta + 1e-12
    )
    if continuity_allows_one and audio_samples <= slot_samples + max_borrow_samples:
        borrowed = audio_samples - slot_samples
        effective_slot = slot_samples + borrowed
        return FitPlan(
            FitStatus.UNCHANGED,
            1.0,
            audio_samples / effective_slot,
            slot_samples,
            borrowed_samples=borrowed,
            borrowed_seconds=borrowed / sample_rate,
            effective_slot_samples=effective_slot,
        )

    effective_budget = slot_samples + max_borrow_samples
    required = audio_samples / effective_budget
    limit = 1.22 if compact else 1.18
    if required > limit + 1e-12:
        return FitPlan(
            FitStatus.INFEASIBLE if compact else FitStatus.OVERFLOW_NEEDS_COMPACT,
            None,
            required,
            slot_samples,
            reason="required tempo exceeds compact ceiling" if compact else "compact text required",
            effective_slot_samples=slot_samples,
        )
    if previous_tempo is not None:
        low = max(1.0, previous_tempo - max_tempo_delta)
        high = min(limit, previous_tempo + max_tempo_delta)
    else:
        low, high = 1.0, limit
    tempo = max(required, low)
    if tempo > high + 1e-12:
        return FitPlan(
            FitStatus.INFEASIBLE,
            None,
            required,
            slot_samples,
            reason="cannot meet slot and adjacent tempo continuity limit",
            effective_slot_samples=slot_samples,
        )
    needed_samples = math.ceil(audio_samples / tempo)
    borrowed = max(0, min(max_borrow_samples, needed_samples - slot_samples))
    effective_slot = slot_samples + borrowed
    emergency = compact and tempo > 1.18
    return FitPlan(
        FitStatus.STRETCH,
        tempo,
        required,
        slot_samples,
        emergency,
        "emergency compact tempo requires listening review" if emergency else "",
        borrowed_samples=borrowed,
        borrowed_seconds=borrowed / sample_rate,
        effective_slot_samples=effective_slot,
    )


# Opt-in, strict-slot plan bound to a validated synthesis request and result


class AsymmetricPlanItem(Contract):
    segment_id: Identifier
    source_audio: AudioAsset
    trim_provenance: Literal["untrimmed_original"] = "untrimmed_original"
    slot_start_sample: Annotated[int, Field(ge=0)]
    slot_samples: Annotated[int, Field(gt=0)]
    previous_tempo: float | None
    predicted_tempo: float | None
    status: Literal["unchanged", "stretch", "overflow_needs_compact", "infeasible", "blocked"]


class AsymmetricResultPlan(Contract):
    record_type: Literal["maya_asymmetric_result_plan"] = "maya_asymmetric_result_plan"
    schema_version: Literal["1.0"] = "1.0"
    backend: Literal["rubberband_formant_strict"] = "rubberband_formant_strict"
    request_digest: Sha256
    result_digest: Sha256
    sample_rate: Annotated[int, Field(gt=0)]
    max_tempo_delta: Literal[0.1] = 0.1
    max_primary_tempo: Literal[1.18] = 1.18
    strict_slots: Literal[True] = True
    feasible: bool
    items: list[AsymmetricPlanItem]
    note: Literal[
        "Untrimmed originals only. Predicted fit requires measured output and review."
    ] = "Untrimmed originals only. Predicted fit requires measured output and review."


def plan_asymmetric_result(request_root: Path, result_root: Path) -> AsymmetricResultPlan:
    """Plan primary texts against original slots without trimming or compact substitution."""
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    audio = {s.segment_id: s.audio for s in result.segments}
    segments = request.segments.segments
    if set(audio) != {s.segment_id for s in segments} or any(a is None for a in audio.values()):
        raise ValueError("result does not contain exactly the request segments")
    formats = {(a.sample_rate, a.channels, a.sample_width_bytes) for a in audio.values()}
    if len(formats) != 1:
        raise ValueError("result has inconsistent audio formats")
    rate, channels, width = formats.pop()
    if channels != 1 or width != 2:
        raise ValueError("result must contain mono PCM16 audio")
    origin = request.source.excerpt.start_seconds
    timeline_end = _sample(request.source.excerpt.end_seconds, origin, rate)
    previous = None
    blocked = False
    previous_end = 0
    items = []
    for segment in segments:
        source_audio = audio[segment.segment_id]
        start = _sample(segment.start_seconds, origin, rate)
        end = _sample(segment.slot_end_seconds, origin, rate)
        if start < previous_end or end <= start or end > timeline_end:
            raise ValueError("approved slots overlap, collapse or escape the excerpt")
        previous_end = end
        if blocked:
            status, tempo = "blocked", None
        else:
            proposed = plan_asymmetric_fit(
                audio_samples=source_audio.sample_count,
                slot_samples=end - start,
                previous_tempo=previous,
            )
            status, tempo = proposed.status.value, proposed.tempo
            if proposed.status in (FitStatus.OVERFLOW_NEEDS_COMPACT, FitStatus.INFEASIBLE):
                blocked = True
        items.append(
            AsymmetricPlanItem(
                segment_id=segment.segment_id,
                source_audio=source_audio,
                slot_start_sample=start,
                slot_samples=end - start,
                previous_tempo=previous,
                predicted_tempo=tempo,
                status=status,
            )
        )
        previous = tempo
    return AsymmetricResultPlan(
        request_digest=digest(request),
        result_digest=digest(result),
        sample_rate=rate,
        feasible=not blocked,
        items=items,
    )


def validate_asymmetric_result_plan(
    request_root: Path, result_root: Path, plan: AsymmetricResultPlan
) -> AsymmetricResultPlan:
    """Rebuild the deterministic plan to reject stale or altered persisted fields."""
    proposed = AsymmetricResultPlan.model_validate_json(plan.model_dump_json())
    expected = plan_asymmetric_result(request_root, result_root)
    if proposed != expected:
        raise ValueError("asymmetric fit plan differs from verified inputs or policy")
    return proposed


class SlackAsymmetricPlanItem(Contract):
    segment_id: Identifier
    source_audio: AudioAsset
    trim_provenance: Literal["untrimmed_original"] = "untrimmed_original"
    slot_start_sample: Annotated[int, Field(ge=0)]
    slot_samples: Annotated[int, Field(gt=0)]
    next_gap_seconds: Annotated[float, Field(ge=0)]
    borrowed_samples: Annotated[int, Field(ge=0)] = 0
    borrowed_seconds: Annotated[float, Field(ge=0)] = 0.0
    effective_slot_samples: Annotated[int, Field(gt=0)]
    onset_offset_samples: Annotated[int, Field(ge=0)] = 0
    trailing_silence_samples: Annotated[int, Field(ge=0)] = 0
    previous_tempo: float | None
    predicted_tempo: float | None
    status: Literal["unchanged", "stretch", "overflow_needs_compact", "infeasible", "blocked"]


class SlackAsymmetricResultPlan(Contract):
    record_type: Literal["maya_asymmetric_slack_result_plan"] = "maya_asymmetric_slack_result_plan"
    schema_version: Literal["1.0"] = "1.0"
    backend: Literal["rubberband_formant_flexible"] = "rubberband_formant_flexible"
    request_digest: Sha256
    result_digest: Sha256
    sample_rate: Annotated[int, Field(gt=0)]
    max_tempo_delta: Literal[0.1] = 0.1
    max_primary_tempo: Literal[1.18] = 1.18
    strict_slots: bool = False
    allow_slack_borrowing: bool = True
    feasible: bool
    items: list[SlackAsymmetricPlanItem]
    note: Literal[
        "Untrimmed originals with opt-in gap slack borrowing. "
        "Predicted fit requires measured output and review."
    ] = (
        "Untrimmed originals with opt-in gap slack borrowing. "
        "Predicted fit requires measured output and review."
    )


def plan_asymmetric_result_with_slack(
    request_root: Path,
    result_root: Path,
    *,
    allow_slack_borrowing: bool = True,
    vad_onset_offsets_s: dict[str, float] | None = None,
) -> SlackAsymmetricResultPlan:
    """Plan primary texts with opt-in following-gap slack borrowing and VAD onset alignment."""
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    audio = {s.segment_id: s.audio for s in result.segments}
    segments = request.segments.segments
    if set(audio) != {s.segment_id for s in segments} or any(a is None for a in audio.values()):
        raise ValueError("result does not contain exactly the request segments")
    formats = {(a.sample_rate, a.channels, a.sample_width_bytes) for a in audio.values()}
    if len(formats) != 1:
        raise ValueError("result has inconsistent audio formats")
    rate, channels, width = formats.pop()
    if channels != 1 or width != 2:
        raise ValueError("result must contain mono PCM16 audio")
    origin = request.source.excerpt.start_seconds
    excerpt_end = request.source.excerpt.end_seconds
    timeline_end = _sample(excerpt_end, origin, rate)
    onset_map = vad_onset_offsets_s or {}
    previous = None
    blocked = False
    previous_end = 0
    items = []
    for index, segment in enumerate(segments):
        source_audio = audio[segment.segment_id]
        start = _sample(segment.start_seconds, origin, rate)
        end = _sample(segment.slot_end_seconds, origin, rate)
        if start < previous_end or end <= start or end > timeline_end:
            raise ValueError("approved slots overlap, collapse or escape the excerpt")
        previous_end = end
        if index + 1 < len(segments):
            next_gap_s = max(0.0, segments[index + 1].start_seconds - segment.slot_end_seconds)
        else:
            next_gap_s = max(0.0, excerpt_end - segment.slot_end_seconds)
        effective_gap_s = next_gap_s if allow_slack_borrowing else 0.0
        vad_onset_s = onset_map.get(segment.segment_id, 0.0)
        slot_samples = end - start
        if blocked:
            status, tempo = "blocked", None
            borrowed_samples = 0
            borrowed_seconds = 0.0
            effective_slot = slot_samples
            onset_samples = 0
            trailing_samples = 0
        else:
            proposed = plan_asymmetric_fit(
                audio_samples=source_audio.sample_count,
                slot_samples=slot_samples,
                previous_tempo=previous,
                next_gap_s=effective_gap_s,
                sample_rate=rate,
                vad_onset_offset_s=vad_onset_s,
            )
            status, tempo = proposed.status.value, proposed.tempo
            borrowed_samples = proposed.borrowed_samples
            borrowed_seconds = proposed.borrowed_seconds
            effective_slot = proposed.effective_slot_samples or slot_samples
            onset_samples = proposed.onset_offset_samples
            trailing_samples = proposed.trailing_silence_samples
            if proposed.status in (FitStatus.OVERFLOW_NEEDS_COMPACT, FitStatus.INFEASIBLE):
                blocked = True
        items.append(
            SlackAsymmetricPlanItem(
                segment_id=segment.segment_id,
                source_audio=source_audio,
                slot_start_sample=start,
                slot_samples=slot_samples,
                next_gap_seconds=effective_gap_s,
                borrowed_samples=borrowed_samples,
                borrowed_seconds=borrowed_seconds,
                effective_slot_samples=effective_slot,
                onset_offset_samples=onset_samples,
                trailing_silence_samples=trailing_samples,
                previous_tempo=previous,
                predicted_tempo=tempo,
                status=status,
            )
        )
        previous = tempo
    return SlackAsymmetricResultPlan(
        request_digest=digest(request),
        result_digest=digest(result),
        sample_rate=rate,
        strict_slots=not allow_slack_borrowing,
        allow_slack_borrowing=allow_slack_borrowing,
        feasible=not blocked,
        items=items,
    )


# Experimental measured strict-slot fitter; not wired into production assembly


class MeasuredAsymmetricFit(Contract):
    record_type: Literal["maya_asymmetric_fit"] = "maya_asymmetric_fit"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256 | None = None
    plan_digest: Sha256 | None = None
    previous_tempo: float | None = None
    transformation: (
        Literal[
            "ffmpeg_rubberband_formant_preserved",
            "rubberband_cli_formant_preserved",
            "pyrubberband_formant_preserved",
        ]
        | None
    ) = None
    segment_id: Identifier
    source_audio: AudioAsset
    slot_samples: Annotated[int, Field(gt=0)]
    borrowed_samples: Annotated[int, Field(ge=0)] = 0
    onset_offset_samples: Annotated[int, Field(ge=0)] = 0
    status: Literal[
        "unchanged_fits", "candidate_fits", "needs_compact", "infeasible", "measured_overflow"
    ]
    required_tempo: float
    attempted_tempo: float | None
    compact: bool
    emergency: bool
    candidate: AudioAsset | None = None
    ffmpeg_version: str | None = None
    content_verified: Literal[False] = False
    listening_verified: Literal[False] = False
    note: str


_BACKEND_TRANSFORMATION = {
    "ffmpeg": "ffmpeg_rubberband_formant_preserved",
    "cli": "rubberband_cli_formant_preserved",
    "pyrubberband": "pyrubberband_formant_preserved",
}


def measure_asymmetric_fit(
    *,
    audio_root: Path,
    audio: AudioAsset,
    request_digest: str,
    segment_id: str,
    slot_samples: int,
    destination: Path,
    previous_tempo: float | None = None,
    compact: bool = False,
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    backend: Literal["auto", "ffmpeg", "cli", "pyrubberband"] = "auto",
    timeout_seconds: float = 600,
    result_digest: str | None = None,
    plan_digest: str | None = None,
    next_gap_s: float = 0.0,
    vad_onset_offset_s: float = 0.0,
) -> MeasuredAsymmetricFit:
    """Write a new candidate and receipt, accepting fit only from measured samples.

    Input is expected to be the already-trimmed WAV. By default (next_gap_s=0.0)
    no slot borrowing occurs; callers may opt into gap slack borrowing via
    next_gap_s and VAD onset alignment via vad_onset_offset_s. Failures preserve
    source and leave any candidate as an unapproved diagnostic in the new directory.
    """
    audio = AudioAsset.model_validate_json(audio.model_dump_json())

    # Validate all identity and policy arguments before creating an output.
    class Identity(Contract):
        request_digest: Sha256
        result_digest: Sha256 | None
        plan_digest: Sha256 | None
        segment_id: Identifier

    Identity(
        request_digest=request_digest,
        result_digest=result_digest,
        plan_digest=plan_digest,
        segment_id=segment_id,
    )
    plan = plan_asymmetric_fit(
        audio_samples=audio.sample_count,
        slot_samples=slot_samples,
        previous_tempo=previous_tempo,
        compact=compact,
        next_gap_s=next_gap_s,
        sample_rate=audio.sample_rate,
        vad_onset_offset_s=vad_onset_offset_s,
    )
    if audio.channels != 1 or audio.sample_width_bytes != 2:
        raise ValueError("fit requires mono PCM16 audio")
    if destination.resolve().is_relative_to(audio_root.resolve()):
        raise ValueError("fit output must be outside the input bundle")
    if describe_audio(audio_root, audio.path) != audio:
        raise ValueError("source audio differs from its asset record")
    destination.mkdir(parents=False, exist_ok=False)
    candidate = None
    version = None
    transformation = None
    tempo = plan.tempo
    effective_slot = slot_samples + plan.borrowed_samples
    if plan.status is FitStatus.UNCHANGED:
        status = "unchanged_fits"
    elif plan.status is FitStatus.OVERFLOW_NEEDS_COMPACT:
        status = "needs_compact"
    elif plan.status is FitStatus.INFEASIBLE:
        status = "infeasible"
    else:
        assert tempo is not None
        stretched = stretch_rubberband(
            audio_root=audio_root,
            audio=audio,
            destination=destination / "stretch",
            tempo=tempo,
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            backend=backend,
            timeout_seconds=timeout_seconds,
        )
        # The primitive returns an asset relative to its own output root.
        observed = describe_audio(destination / "stretch", stretched.audio.path)
        if observed != stretched.audio:
            raise ValueError("stretched candidate differs from its asset record")
        if (observed.sample_rate, observed.channels, observed.sample_width_bytes) != (
            audio.sample_rate,
            audio.channels,
            audio.sample_width_bytes,
        ):
            raise ValueError("stretched candidate format differs from source")
        if stretched.tempo != tempo:
            raise ValueError("stretched candidate tempo differs from plan")
        candidate = observed.model_copy(update={"path": f"stretch/{observed.path}"})
        version = stretched.ffmpeg_version
        transformation = _BACKEND_TRANSFORMATION[stretched.backend]
        status = (
            "candidate_fits" if observed.sample_count <= effective_slot else "measured_overflow"
        )
    if describe_audio(audio_root, audio.path) != audio:
        raise ValueError("source audio changed during fit")
    if plan.borrowed_samples > 0:
        borrow_note = f"Borrowed {plan.borrowed_samples} samples of following-gap slack."
    else:
        borrow_note = "Measured overflow is not an acceptable fit; no adjacent slot was borrowed."
    report = MeasuredAsymmetricFit(
        request_digest=request_digest,
        result_digest=result_digest,
        plan_digest=plan_digest,
        previous_tempo=previous_tempo,
        transformation=transformation,
        segment_id=segment_id,
        source_audio=audio,
        slot_samples=slot_samples,
        borrowed_samples=plan.borrowed_samples,
        onset_offset_samples=plan.onset_offset_samples,
        status=status,
        required_tempo=plan.required_tempo,
        attempted_tempo=tempo,
        compact=compact,
        emergency=plan.emergency,
        candidate=candidate,
        ffmpeg_version=version,
        note=(
            "Experimental candidate only; requires actual content and listening review. "
            + borrow_note
        ),
    )
    write_record_new(destination / "asymmetric-fit.json", report)
    return report


# Bind measured candidates and receipts to their plans.


_ALLOWED_TRANSFORMATIONS = frozenset(
    {
        "ffmpeg_rubberband_formant_preserved",
        "rubberband_cli_formant_preserved",
        "pyrubberband_formant_preserved",
    }
)


def _validate_slack_asymmetric_result_plan(
    request_root: Path,
    result_root: Path,
    plan: SlackAsymmetricResultPlan,
) -> SlackAsymmetricResultPlan:
    """Rebuild the deterministic slack plan to reject stale or altered persisted fields."""
    proposed = SlackAsymmetricResultPlan.model_validate_json(plan.model_dump_json())
    onset_offsets = {
        item.segment_id: item.onset_offset_samples / proposed.sample_rate
        for item in proposed.items
        if item.onset_offset_samples > 0
    }
    expected = plan_asymmetric_result_with_slack(
        request_root,
        result_root,
        allow_slack_borrowing=proposed.allow_slack_borrowing,
        vad_onset_offsets_s=onset_offsets or None,
    )
    if proposed != expected:
        raise ValueError("asymmetric fit plan differs from verified inputs or policy")
    return proposed


def measure_planned_asymmetric_segment(
    request_root: Path,
    result_root: Path,
    plan: AsymmetricResultPlan | SlackAsymmetricResultPlan,
    segment_id: str,
    destination: Path,
    *,
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    backend: RubberbandBackend = "auto",
) -> MeasuredAsymmetricFit:
    """Measure a planned stretch against untrimmed source; preserves the input bundle."""
    if isinstance(plan, SlackAsymmetricResultPlan):
        plan = _validate_slack_asymmetric_result_plan(request_root, result_root, plan)
    else:
        plan = validate_asymmetric_result_plan(request_root, result_root, plan)
    if destination.resolve().is_relative_to(request_root.resolve()):
        raise ValueError("fit output must be outside the request bundle")
    if not plan.feasible:
        raise ValueError("asymmetric plan contains unresolved segments")
    item = next((item for item in plan.items if item.segment_id == segment_id), None)
    if item is None or item.status != "stretch":
        raise ValueError("segment has no planned stretch")
    next_gap_s = item.next_gap_seconds if isinstance(plan, SlackAsymmetricResultPlan) else 0.0
    vad_onset_s = (
        item.onset_offset_samples / plan.sample_rate
        if isinstance(plan, SlackAsymmetricResultPlan)
        else 0.0
    )
    return measure_asymmetric_fit(
        audio_root=result_root,
        audio=item.source_audio,
        request_digest=plan.request_digest,
        result_digest=plan.result_digest,
        plan_digest=digest(plan),
        segment_id=item.segment_id,
        slot_samples=item.slot_samples,
        previous_tempo=item.previous_tempo,
        destination=destination,
        ffmpeg=ffmpeg,
        rubberband_cli=rubberband_cli,
        backend=backend,
        next_gap_s=next_gap_s,
        vad_onset_offset_s=vad_onset_s,
    )


def _read_fit_reports(
    fit_roots: list[Path],
    required: set[str],
) -> dict[str, tuple[Path, MeasuredAsymmetricFit]]:
    reports: dict[str, tuple[Path, MeasuredAsymmetricFit]] = {}
    for root in fit_roots:
        report = read_record(root / "asymmetric-fit.json", MeasuredAsymmetricFit)
        if report.segment_id in reports:
            raise ValueError("duplicate fit receipt")
        reports[report.segment_id] = (root, report)
    if set(reports) != required:
        raise ValueError("fit receipts differ from planned stretch segments")
    return reports


def _verify_slack_receipts(
    request_root: Path,
    result_root: Path,
    plan: SlackAsymmetricResultPlan,
    fit_roots: list[Path],
) -> dict[str, MeasuredAsymmetricFit]:
    plan = _validate_slack_asymmetric_result_plan(request_root, result_root, plan)
    if not plan.feasible:
        raise ValueError("asymmetric plan contains unresolved segments")
    required = {item.segment_id for item in plan.items if item.status == "stretch"}
    reports = _read_fit_reports(fit_roots, required)
    request = validate_request_bundle(request_root)
    origin = request.source.excerpt.start_seconds
    timeline_end = _sample(request.source.excerpt.end_seconds, origin, plan.sample_rate)
    previous = None
    previous_placement_end = 0
    verified: dict[str, MeasuredAsymmetricFit] = {}
    for item in plan.items:
        if item.previous_tempo != previous or item.trim_provenance != "untrimmed_original":
            raise ValueError("plan continuity or trim provenance differs")
        effective_slot = item.slot_samples + item.borrowed_samples
        if item.effective_slot_samples != effective_slot:
            raise ValueError("effective slot samples must equal slot_samples + borrowed_samples")
        if not plan.allow_slack_borrowing and (
            item.borrowed_samples != 0 or item.next_gap_seconds != 0.0
        ):
            raise ValueError("slack borrowing disabled by plan policy")
        if item.status == "unchanged":
            if item.source_audio.sample_count > effective_slot or item.predicted_tempo != 1.0:
                raise ValueError("unchanged audio exceeds slot or has invalid tempo")
            if (
                item.onset_offset_samples > 0
                and item.onset_offset_samples + item.source_audio.sample_count > effective_slot
            ):
                raise ValueError("unchanged audio with onset offset exceeds effective slot")
            placement_start = item.slot_start_sample + item.onset_offset_samples
            placement_end = placement_start + item.source_audio.sample_count
        elif item.status == "stretch":
            root, report = reports[item.segment_id]
            if (
                report.request_digest != plan.request_digest
                or report.result_digest != plan.result_digest
                or report.plan_digest != digest(plan)
                or report.source_audio != item.source_audio
                or report.slot_samples != item.slot_samples
                or report.borrowed_samples != item.borrowed_samples
                or report.onset_offset_samples != item.onset_offset_samples
                or report.previous_tempo != previous
                or report.attempted_tempo != item.predicted_tempo
                or report.status != "candidate_fits"
                or report.compact
                or report.emergency
                or report.transformation not in _ALLOWED_TRANSFORMATIONS
                or not report.ffmpeg_version
                or report.candidate is None
            ):
                raise ValueError("asymmetric fit receipt differs from plan or is not verifiable")
            audio = report.candidate
            if (
                audio.sample_count > effective_slot
                or (audio.sample_rate, audio.channels, audio.sample_width_bytes)
                != (
                    item.source_audio.sample_rate,
                    item.source_audio.channels,
                    item.source_audio.sample_width_bytes,
                )
                or describe_audio(root, audio.path) != audio
            ):
                raise ValueError("asymmetric candidate changed or exceeds its effective slot")
            placement_start = item.slot_start_sample + item.onset_offset_samples
            placement_end = placement_start + audio.sample_count
            if placement_end > item.slot_start_sample + effective_slot:
                raise ValueError("asymmetric candidate with onset offset exceeds effective slot")
            verified[item.segment_id] = report
        else:
            raise ValueError("unresolved asymmetric segment cannot be verified")
        if placement_start < previous_placement_end or placement_end > timeline_end:
            raise ValueError("asymmetric placements overlap or escape the excerpt")
        previous_placement_end = placement_end
        previous = item.predicted_tempo
    return verified


def verify_asymmetric_receipts(
    request_root: Path,
    result_root: Path,
    plan: AsymmetricResultPlan | SlackAsymmetricResultPlan,
    fit_roots: list[Path],
) -> dict[str, MeasuredAsymmetricFit]:
    """Validate all planned stages in sequence, including every measured candidate.

    Receipt metadata establishes recorded settings and hashes, not cryptographic
    attestation that the selected processing executable was trustworthy. The result requires
    content, listening and provenance review and is not an approved delivery.
    """
    if isinstance(plan, SlackAsymmetricResultPlan):
        return _verify_slack_receipts(request_root, result_root, plan, fit_roots)
    plan = validate_asymmetric_result_plan(request_root, result_root, plan)
    if not plan.feasible:
        raise ValueError("asymmetric plan contains unresolved segments")
    required = {item.segment_id for item in plan.items if item.status == "stretch"}
    reports = _read_fit_reports(fit_roots, required)
    previous = None
    verified = {}
    for item in plan.items:
        if item.previous_tempo != previous or item.trim_provenance != "untrimmed_original":
            raise ValueError("plan continuity or trim provenance differs")
        if item.status == "unchanged":
            if item.source_audio.sample_count > item.slot_samples or item.predicted_tempo != 1.0:
                raise ValueError("unchanged audio exceeds slot or has invalid tempo")
        elif item.status == "stretch":
            root, report = reports[item.segment_id]
            if (
                report.request_digest != plan.request_digest
                or report.result_digest != plan.result_digest
                or report.plan_digest != digest(plan)
                or report.source_audio != item.source_audio
                or report.slot_samples != item.slot_samples
                or report.previous_tempo != previous
                or report.attempted_tempo != item.predicted_tempo
                or report.status != "candidate_fits"
                or report.compact
                or report.emergency
                or report.transformation not in _ALLOWED_TRANSFORMATIONS
                or not report.ffmpeg_version
                or report.candidate is None
            ):
                raise ValueError("asymmetric fit receipt differs from plan or is not verifiable")
            audio = report.candidate
            if (
                audio.sample_count > item.slot_samples
                or (audio.sample_rate, audio.channels, audio.sample_width_bytes)
                != (
                    item.source_audio.sample_rate,
                    item.source_audio.channels,
                    item.source_audio.sample_width_bytes,
                )
                or describe_audio(root, audio.path) != audio
            ):
                raise ValueError("asymmetric candidate changed or exceeds its approved slot")
            verified[item.segment_id] = report
        else:
            raise ValueError("unresolved asymmetric segment cannot be verified")
        previous = item.predicted_tempo
    return verified
