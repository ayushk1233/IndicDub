"""Observe source slack and propose placements for measured speech candidates.

This does not assemble audio, verify a WAV, or establish that VAD found every
word. Callers must separately verify measured candidate identities and actual
PCM placement. All reports require human timing and content review.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

from maya_dub.asymmetric_fit import (
    AsymmetricResultPlan,
    MeasuredAsymmetricFit,
    SlackAsymmetricResultPlan,
    verify_asymmetric_receipts,
)
from maya_dub.bundles.io import (
    describe_audio,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
)
from maya_dub.contracts import AudioAsset, digest
from maya_dub.speech_activity import SpeechActivityResult, verify_derived_vad_audio
from maya_dub.transcription import _verified_ingest

# Observe usable slack in verified source audio.


@dataclass(frozen=True)
class SlackObservation:
    """Source interval after a passage and the reason its measured slack ends."""

    segment_id: str
    next_segment_id: str | None
    next_detected_start_seconds: float | None
    max_candidate_borrow_seconds: float


@dataclass(frozen=True)
class SlackEvidence:
    """Source, VAD, and interval evidence used to validate proposed placements."""

    request_digest: str
    source_sha256: str
    excerpt_audio_sha256: str
    model_identity: str
    vad_observation_sha256: str
    observations: tuple[SlackObservation, ...]
    requires_review: bool = True
    vad_audio_sha256: str | None = None


def observe_slack(
    request_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    *,
    derived_root: Path | None = None,
) -> SlackEvidence:
    """Bind full-excerpt VAD observations to a verified ingest and reviewed request.

    An uncovered excerpt, unknown following speech, changed input, or activity
    intersecting the boundary never yields a positive candidate slack. Reported
    values are only VAD-based suggestions; a trusted review and actual sample
    placement checks are required before use.
    """
    request = validate_request_bundle(request_root)
    source, ingest = _verified_ingest(job)
    if source != request.source:
        raise ValueError("ingested source differs from reviewed request")
    audio = ingest.excerpt_audio
    vad_audio = audio
    if derived_root is not None:
        vad_audio = verify_derived_vad_audio(job, derived_root).output
    if (
        activity.audio_sha256 != vad_audio.sha256
        or activity.sample_rate != 16000
        or vad_audio.sample_rate != 16000
        or activity.sample_count != vad_audio.sample_count
        or activity.original_start_seconds != source.excerpt.start_seconds
        or abs(activity.original_end_seconds - source.excerpt.end_seconds) > 1 / 16000
    ):
        raise ValueError("VAD must cover the exact verified excerpt audio")
    if not isinstance(activity.model_identity, str) or not activity.model_identity.strip():
        raise ValueError("VAD model identity is required")
    if not math.isfinite(activity.original_start_seconds):
        raise ValueError("VAD start must be finite")
    prev = activity.original_start_seconds
    for interval in activity.intervals:
        if interval.start < prev or interval.end > activity.original_end_seconds:
            raise ValueError("VAD intervals must be ordered, disjoint and within coverage")
        prev = interval.end

    segments = request.segments.segments
    observations = []
    for index, segment in enumerate(segments):
        following = segments[index + 1] if index + 1 < len(segments) else None
        if following is None:
            observations.append(SlackObservation(segment.segment_id, None, None, 0.0))
            continue
        boundary = segment.slot_end_seconds
        # The next utterance must actually have a detected speech island. VAD
        # cannot establish safe slack when the subsequent utterance is unseen.
        next_island = next(
            (
                interval
                for interval in activity.intervals
                if interval.end > following.start_seconds
                and interval.start < following.slot_end_seconds
            ),
            None,
        )
        if next_island is None:
            observations.append(
                SlackObservation(segment.segment_id, following.segment_id, None, 0.0)
            )
            continue
        # Never borrow past the earliest detected activity after the slot, even
        # when that activity lies in the gap before the following segment.
        first_after = next(
            (interval for interval in activity.intervals if interval.end > boundary), None
        )
        assert first_after is not None
        onset = max(boundary, first_after.start)
        available = min(0.5, max(0.0, onset - boundary - 0.12))
        observations.append(
            SlackObservation(segment.segment_id, following.segment_id, onset, available)
        )
    if validate_request_bundle(request_root) != request or _verified_ingest(job) != (
        source,
        ingest,
    ):
        raise ValueError("request or ingested media changed during VAD observation")
    if derived_root is not None and verify_derived_vad_audio(job, derived_root).output != vad_audio:
        raise ValueError("derived VAD audio changed during observation")
    observation_data = {
        "audio_sha256": activity.audio_sha256,
        "sample_rate": activity.sample_rate,
        "sample_count": activity.sample_count,
        "original_start_seconds": activity.original_start_seconds,
        "model_identity": activity.model_identity,
        "intervals": [[interval.start, interval.end] for interval in activity.intervals],
    }
    observation_hash = hashlib.sha256(
        json.dumps(
            observation_data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return SlackEvidence(
        request_digest=digest(request),
        source_sha256=source.source_sha256,
        excerpt_audio_sha256=audio.sha256,
        model_identity=activity.model_identity,
        vad_observation_sha256=observation_hash,
        observations=tuple(observations),
        vad_audio_sha256=vad_audio.sha256,
    )


def validate_slack_observation(
    request_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    *,
    derived_root: Path | None = None,
) -> SlackEvidence:
    """Rebuild a report to reject altered or stale observations; not an approval."""
    expected = observe_slack(request_root, job, activity, derived_root=derived_root)
    if evidence != expected:
        raise ValueError("slack observation differs from verified inputs")
    return expected


# Check placements against source-backed slack.


@dataclass(frozen=True)
class SamplePlacement:
    """Sample coordinates for one passage on the target timeline."""

    segment_id: str
    start_sample: int
    end_sample: int


@dataclass(frozen=True)
class SlackPlacementCheck:
    """Results of comparing proposed placements with the source slack bounds."""

    request_digest: str
    vad_observation_sha256: str
    excerpt_audio_sha256: str
    sample_rate: int
    placements: tuple[SamplePlacement, ...]
    borrowed_samples: tuple[int, ...]
    requires_review: bool = True


def _sample(time_s: float, origin_s: float, rate: int, *, ceiling: bool = False) -> int:
    samples = (Decimal(str(time_s)) - Decimal(str(origin_s))) * rate
    return int(samples.to_integral_value(rounding=ROUND_CEILING if ceiling else ROUND_FLOOR))


def check_slack_placements(
    request_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    *,
    sample_rate: int,
    placements: tuple[SamplePlacement, ...],
    derived_root: Path | None = None,
) -> SlackPlacementCheck:
    """Check ordered placements against verified VAD-derived candidate bounds.

    Borrowing into a following slot can be considered only up to the observed
    conservative bound, and cannot overlap the following actual placement.
    Bounds are rounded inward to avoid a sub-sample VAD boundary becoming
    additional allowed time. This check alone is not authorization to borrow.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample rate must be a positive integer")
    request = validate_request_bundle(request_root)
    evidence = validate_slack_observation(
        request_root, job, activity, evidence, derived_root=derived_root
    )
    segments = request.segments.segments
    if len(placements) != len(segments) or tuple(p.segment_id for p in placements) != tuple(
        s.segment_id for s in segments
    ):
        raise ValueError("placements must cover request segments in order")
    origin = request.source.excerpt.start_seconds
    excerpt_end = _sample(request.source.excerpt.end_seconds, origin, sample_rate)
    previous_end = 0
    borrowed = []
    for segment, placement, observation in zip(
        segments, placements, evidence.observations, strict=True
    ):
        start, end = placement.start_sample, placement.end_sample
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end)):
            raise ValueError("placement boundaries must be integer samples")
        slot_start = _sample(segment.start_seconds, origin, sample_rate, ceiling=True)
        # Floor the slot end to avoid overstating its bound.
        slot_end = _sample(segment.slot_end_seconds, origin, sample_rate)
        if (
            start < max(slot_start, previous_end)
            or start >= slot_end
            or end <= start
            or end > excerpt_end
        ):
            raise ValueError("placements overlap, escape their start bounds, or exceed excerpt")
        amount = max(0, end - slot_end)
        allowed = int(
            (
                Decimal(str(observation.max_candidate_borrow_seconds)) * sample_rate
            ).to_integral_value(rounding=ROUND_FLOOR)
        )
        if amount > allowed:
            raise ValueError("placement exceeds source-bound candidate slack")
        borrowed.append(amount)
        previous_end = end
    if validate_request_bundle(request_root) != request:
        raise ValueError("request changed during placement checking")
    validate_slack_observation(request_root, job, activity, evidence, derived_root=derived_root)
    return SlackPlacementCheck(
        request_digest=evidence.request_digest,
        vad_observation_sha256=evidence.vad_observation_sha256,
        excerpt_audio_sha256=evidence.excerpt_audio_sha256,
        sample_rate=sample_rate,
        placements=placements,
        borrowed_samples=tuple(borrowed),
    )


# Propose placements from candidate audio lengths.


@dataclass(frozen=True)
class MeasuredSlackCandidate:
    """Candidate audio supplied for placement against the source bounds."""

    segment_id: str
    audio_root: Path
    audio: AudioAsset


@dataclass(frozen=True)
class SlackProposal:
    """A set of proposed placements produced from one source observation."""

    placement_check: SlackPlacementCheck
    # Ordered by request segment; the audio identities are observations only.
    candidate_audio: tuple[tuple[str, AudioAsset], ...]
    requires_review: bool = True


def propose_slack_placements(
    request_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    candidates: tuple[MeasuredSlackCandidate, ...],
    *,
    derived_root: Path | None = None,
) -> SlackProposal:
    """Propose at observed onsets, checking measured audio and VAD slack.

    All source intervals must have detected activity. Audio and source evidence
    are checked again before return; any infeasible placement fails rather than
    silently changing tempo, clipping a clip or inferring additional silence.
    """
    request = validate_request_bundle(request_root)
    validate_slack_observation(request_root, job, activity, evidence, derived_root=derived_root)
    segments = request.segments.segments
    if len(candidates) != len(segments) or tuple(c.segment_id for c in candidates) != tuple(
        s.segment_id for s in segments
    ):
        raise ValueError("candidates must cover request segments in order")
    if not candidates:
        raise ValueError("no measured candidates")
    rate = candidates[0].audio.sample_rate
    if rate <= 0:
        raise ValueError("candidate sample rate must be positive")
    for candidate in candidates:
        audio = candidate.audio
        if (audio.sample_rate, audio.channels, audio.sample_width_bytes) != (rate, 1, 2):
            raise ValueError("candidate audio must have one common mono PCM16 format")
        if describe_audio(candidate.audio_root, audio.path) != audio:
            raise ValueError("candidate audio differs from its measured identity")

    origin = request.source.excerpt.start_seconds
    placements = []
    previous_end = 0
    for segment, candidate in zip(segments, candidates, strict=True):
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
        end = start + candidate.audio.sample_count
        placements.append(SamplePlacement(segment.segment_id, start, end))
        previous_end = end

    checked = check_slack_placements(
        request_root,
        job,
        activity,
        evidence,
        sample_rate=rate,
        placements=tuple(placements),
        derived_root=derived_root,
    )
    for candidate in candidates:
        if describe_audio(candidate.audio_root, candidate.audio.path) != candidate.audio:
            raise ValueError("candidate audio changed during placement planning")
    if validate_request_bundle(request_root) != request:
        raise ValueError("request changed during placement planning")
    validate_slack_observation(request_root, job, activity, evidence, derived_root=derived_root)
    return SlackProposal(
        placement_check=checked,
        candidate_audio=tuple((candidate.segment_id, candidate.audio) for candidate in candidates),
    )


# Verify the receipts that bind candidates to source and request.


@dataclass(frozen=True)
class BoundSlackProposal:
    """A proposal whose measured candidate receipts match the request and source."""

    request_digest: str
    result_digest: str
    fit_plan_digest: str | None
    proposal: SlackProposal
    requires_review: bool = True


def _validate_bindings(
    request_root: Path,
    result_root: Path,
    candidates: tuple[MeasuredSlackCandidate, ...],
    plan: AsymmetricResultPlan | SlackAsymmetricResultPlan | None,
    fit_roots: tuple[Path, ...],
) -> tuple[str, str, str | None]:
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    result_audio = {item.segment_id: item.audio for item in result.segments}
    if len(candidates) != len(result_audio) or {c.segment_id for c in candidates} != set(
        result_audio
    ):
        raise ValueError("candidates must match all result segments exactly")

    verified = {}
    roots = {}
    if plan is not None:
        if plan.request_digest != digest(request) or plan.result_digest != digest(result):
            raise ValueError("fit plan differs from validated request or result")
        verified = verify_asymmetric_receipts(request_root, result_root, plan, list(fit_roots))
        for root in fit_roots:
            receipt = read_record(root / "asymmetric-fit.json", MeasuredAsymmetricFit)
            roots[receipt.segment_id] = root.resolve()
    elif fit_roots:
        raise ValueError("fit receipts require their verified plan")

    for candidate in candidates:
        segment_id = candidate.segment_id
        root = candidate.audio_root.resolve()
        is_result = root == result_root.resolve() and candidate.audio == result_audio[segment_id]
        fit = verified.get(segment_id)
        is_fit = (
            fit is not None
            and root == roots.get(segment_id)
            and fit.candidate is not None
            and candidate.audio == fit.candidate
        )
        if not is_result and not is_fit:
            raise ValueError(f"{segment_id}: candidate is not bound to result or verified fit")
    return digest(request), digest(result), digest(plan) if plan is not None else None


def propose_bound_slack_placements(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    candidates: tuple[MeasuredSlackCandidate, ...],
    *,
    plan: AsymmetricResultPlan | SlackAsymmetricResultPlan | None = None,
    fit_roots: tuple[Path, ...] = (),
    derived_root: Path | None = None,
) -> BoundSlackProposal:
    """Build a review-only proposal from sealed originals or verified fit candidates.

    This validates identities and positions, not linguistic fidelity, speaker
    quality, model execution, VAD completeness, or authorization to borrow.
    """
    identities = _validate_bindings(request_root, result_root, candidates, plan, fit_roots)
    proposal = propose_slack_placements(
        request_root, job, activity, evidence, candidates, derived_root=derived_root
    )
    if _validate_bindings(request_root, result_root, candidates, plan, fit_roots) != identities:
        raise ValueError("bound proposal inputs changed during planning")
    return BoundSlackProposal(
        request_digest=identities[0],
        result_digest=identities[1],
        fit_plan_digest=identities[2],
        proposal=proposal,
    )
