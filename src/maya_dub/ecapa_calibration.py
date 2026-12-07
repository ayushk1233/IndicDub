"""Estimate speaker-similarity thresholds from labeled, speaker-disjoint data.

The report is evidence for an operator, not a policy update: voice similarity is
not speech quality, and this module neither loads models nor modifies defaults.
Use independently labeled examples, including impostors and held-out speakers.
"""

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from maya_dub.languages import LANG_REGISTRY


@dataclass(frozen=True)
class SpeakerScore:
    """A similarity observation from one fixed verifier and preprocessing recipe."""

    sample_id: str
    source_language: str
    target_language: str
    model_revision: str
    preprocessing_id: str
    split: Literal["train", "heldout"]
    reference_speaker: str
    candidate_speaker: str
    similarity: float


@dataclass(frozen=True)
class CalibrationPolicy:
    """Minimum evidence and the maximum empirical false-acceptance rate."""

    minimum_speakers_per_split: int = 5
    minimum_positive_per_split: int = 10
    minimum_negative_per_split: int = 30
    maximum_false_accept_rate: float = 0.05


@dataclass(frozen=True)
class ScoreRates:
    positives: int
    negatives: int
    speakers: int
    false_rejections: int
    false_acceptances: int
    false_rejection_rate: float
    false_acceptance_rate: float


@dataclass(frozen=True)
class CalibrationReport:
    source_language: str
    target_language: str
    model_revision: str
    preprocessing_id: str
    status: Literal["insufficient_evidence", "no_candidate", "heldout_failed", "evaluated"]
    threshold: float | None
    training: ScoreRates | None
    heldout: ScoreRates | None
    limitations: str = (
        "Empirical speaker-identity classification only; not a voice-quality guarantee. "
        "Confidence depends on independent speakers, labels and representative samples. "
        "No runtime floor is changed."
    )


def _speaker_set(scores: list[SpeakerScore]) -> set[str]:
    return {s for score in scores for s in (score.reference_speaker, score.candidate_speaker)}


def _rates(scores: list[SpeakerScore], threshold: float) -> ScoreRates:
    positives = [x for x in scores if x.reference_speaker == x.candidate_speaker]
    negatives = [x for x in scores if x.reference_speaker != x.candidate_speaker]
    false_rejections = sum(x.similarity < threshold for x in positives)
    false_acceptances = sum(x.similarity >= threshold for x in negatives)
    return ScoreRates(
        positives=len(positives),
        negatives=len(negatives),
        speakers=len(_speaker_set(scores)),
        false_rejections=false_rejections,
        false_acceptances=false_acceptances,
        false_rejection_rate=false_rejections / len(positives),
        false_acceptance_rate=false_acceptances / len(negatives),
    )


def calibrate_ecapa_floor(
    scores: list[SpeakerScore], *, policy: CalibrationPolicy = CalibrationPolicy()
) -> CalibrationReport:
    """Select a training threshold and evaluate it once on held-out speakers.

    All examples must share the exact directional language pair, verifier model
    revision, and preprocessing recipe. Multiple segments from the same speaker
    do not create independent speakers. No threshold is returned until both splits
    contain positive and negative examples from the required number of speakers.
    """
    limits = (
        policy.minimum_speakers_per_split,
        policy.minimum_positive_per_split,
        policy.minimum_negative_per_split,
    )
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in limits):
        raise ValueError("calibration minimums must be positive integers")
    if not math.isfinite(policy.maximum_false_accept_rate) or not (
        0 <= policy.maximum_false_accept_rate < 1
    ):
        raise ValueError("maximum false acceptance rate must be finite and in [0, 1)")
    if not scores:
        raise ValueError("at least one score is required to identify the calibration scope")
    ids: set[str] = set()
    first = scores[0]
    scope = (
        first.source_language,
        first.target_language,
        first.model_revision,
        first.preprocessing_id,
    )
    if first.source_language not in LANG_REGISTRY or first.target_language not in LANG_REGISTRY:
        raise ValueError("unsupported calibration language")
    if not first.model_revision.strip() or not first.preprocessing_id.strip():
        raise ValueError("model revision and preprocessing identity are required")
    for x in scores:
        if (x.source_language, x.target_language, x.model_revision, x.preprocessing_id) != scope:
            raise ValueError(
                "all scores must share one language direction, model and preprocessing"
            )
        if not x.sample_id.strip() or x.sample_id in ids:
            raise ValueError("sample IDs must be nonempty and unique")
        ids.add(x.sample_id)
        if not x.reference_speaker.strip() or not x.candidate_speaker.strip():
            raise ValueError("speaker identities are required")
        if x.split not in ("train", "heldout"):
            raise ValueError("split must be train or heldout")
        if not math.isfinite(x.similarity) or not -1 <= x.similarity <= 1:
            raise ValueError("similarity must be finite and between -1 and 1")
    train = [x for x in scores if x.split == "train"]
    heldout = [x for x in scores if x.split == "heldout"]
    if _speaker_set(train) & _speaker_set(heldout):
        raise ValueError("train and held-out speakers must be disjoint")

    def enough(items: list[SpeakerScore]) -> bool:
        positive = sum(x.reference_speaker == x.candidate_speaker for x in items)
        return (
            len(_speaker_set(items)) >= policy.minimum_speakers_per_split
            and positive >= policy.minimum_positive_per_split
            and len(items) - positive >= policy.minimum_negative_per_split
        )

    def report(status, threshold=None, training=None, heldout_rates=None):
        return CalibrationReport(*scope, status, threshold, training, heldout_rates)

    if not enough(train) or not enough(heldout):
        return report("insufficient_evidence")

    # Every change in decisions occurs at an observed score or immediately
    # above one. Include both to represent thresholds that reject tied negatives.
    candidates = {-1.0, 1.0}
    for x in train:
        candidates.add(x.similarity)
        above = math.nextafter(x.similarity, math.inf)
        if above <= 1:
            candidates.add(above)
    scored = [(threshold, _rates(train, threshold)) for threshold in candidates]
    eligible = [
        (threshold, metrics)
        for threshold, metrics in scored
        if metrics.false_acceptance_rate <= policy.maximum_false_accept_rate
        and metrics.false_rejections < metrics.positives
    ]
    if not eligible:
        return report("no_candidate")
    threshold, training = min(
        eligible,
        key=lambda item: (item[1].false_rejection_rate, item[1].false_acceptance_rate, -item[0]),
    )
    heldout_rates = _rates(heldout, threshold)
    status = (
        "evaluated"
        if heldout_rates.false_acceptance_rate <= policy.maximum_false_accept_rate
        else "heldout_failed"
    )
    return report(status, threshold, training, heldout_rates)


@dataclass(frozen=True)
class CalibrationSample:
    """Legacy single-identity observation; impostor identity is not recorded."""

    speaker_id: str
    is_same_speaker: bool
    cos_sim: float


@dataclass(frozen=True)
class EcapaCalibrationResult:
    """Exploratory result; this legacy schema cannot prove speaker-disjoint pairs."""

    recommended_threshold: float | None
    false_reject_rate: float | None
    false_accept_rate: float | None
    eer: float | None
    speaker_count: int
    same_speaker_count: int
    different_speaker_count: int
    warning: str | None = None
    pair_disjointness_verified: bool = False
    limitations: str = (
        "Exploratory only: impostor identities are absent, so speaker-disjoint pairs "
        "cannot be verified. EER is optimized retrospectively on evaluation scores. "
        "Use SpeakerScore with both speaker identities for calibration; no runtime "
        "floor is changed."
    )


def _validate_samples(samples: Sequence[CalibrationSample]) -> list[CalibrationSample]:
    validated: list[CalibrationSample] = []
    for sample in samples:
        if not isinstance(sample.speaker_id, str) or not sample.speaker_id.strip():
            raise ValueError("speaker_id must be a nonempty string")
        if not isinstance(sample.is_same_speaker, bool):
            raise ValueError("is_same_speaker must be a bool")
        if not math.isfinite(sample.cos_sim) or not -1.0 <= sample.cos_sim <= 1.0:
            raise ValueError("cos_sim must be finite and in [-1.0, 1.0]")
        validated.append(sample)
    return validated


def _sample_rates(
    positives: Sequence[CalibrationSample],
    negatives: Sequence[CalibrationSample],
    threshold: float,
) -> tuple[float, float]:
    frr = sum(s.cos_sim < threshold for s in positives) / len(positives)
    far = sum(s.cos_sim >= threshold for s in negatives) / len(negatives)
    return frr, far


def _compute_eer(
    positives: Sequence[CalibrationSample],
    negatives: Sequence[CalibrationSample],
    candidates: Sequence[float],
) -> float:
    best_diff = math.inf
    best_eer = 1.0
    for threshold in candidates:
        frr, far = _sample_rates(positives, negatives, threshold)
        diff = abs(far - frr)
        mean_rate = (far + frr) / 2.0
        if diff < best_diff or (diff == best_diff and mean_rate < best_eer):
            best_diff = diff
            best_eer = mean_rate
    return best_eer


def calibrate_ecapa_threshold(
    samples: Sequence[CalibrationSample],
    *,
    heldout_samples: Sequence[CalibrationSample] | None = None,
    max_false_accept_rate: float = 0.05,
    min_speakers: int = 2,
) -> EcapaCalibrationResult:
    """Evaluate candidate ECAPA thresholds on labeled same/different-speaker pairs.

    When ``heldout_samples`` is provided, the threshold is selected on ``samples``
    and evaluated on ``heldout_samples`` whose recorded speaker IDs are disjoint.
    Impostor IDs are absent, so full speaker disjointness cannot be verified.
    """
    if isinstance(min_speakers, bool) or not isinstance(min_speakers, int) or min_speakers < 1:
        raise ValueError("min_speakers must be a positive integer")
    if not math.isfinite(max_false_accept_rate) or not 0.0 <= max_false_accept_rate < 1.0:
        raise ValueError("max_false_accept_rate must be finite and in [0.0, 1.0)")

    train = _validate_samples(samples)
    train_speakers = {s.speaker_id for s in train}
    train_pos = [s for s in train if s.is_same_speaker]
    train_neg = [s for s in train if not s.is_same_speaker]

    if len(train_speakers) < min_speakers:
        return EcapaCalibrationResult(
            recommended_threshold=None,
            false_reject_rate=None,
            false_accept_rate=None,
            eer=None,
            speaker_count=len(train_speakers),
            same_speaker_count=len(train_pos),
            different_speaker_count=len(train_neg),
            warning=(
                f"Insufficient independent speakers ({len(train_speakers)} < {min_speakers}); "
                "cannot calibrate reliable ECAPA threshold."
            ),
        )
    if not train_pos or not train_neg:
        return EcapaCalibrationResult(
            recommended_threshold=None,
            false_reject_rate=None,
            false_accept_rate=None,
            eer=None,
            speaker_count=len(train_speakers),
            same_speaker_count=len(train_pos),
            different_speaker_count=len(train_neg),
            warning="Both same-speaker and different-speaker samples are required.",
        )

    eval_samples = train
    if heldout_samples is not None:
        heldout = _validate_samples(heldout_samples)
        heldout_speakers = {s.speaker_id for s in heldout}
        if train_speakers & heldout_speakers:
            raise ValueError("train and held-out speakers must be disjoint")
        heldout_pos = [s for s in heldout if s.is_same_speaker]
        heldout_neg = [s for s in heldout if not s.is_same_speaker]
        if len(heldout_speakers) < min_speakers or not heldout_pos or not heldout_neg:
            return EcapaCalibrationResult(
                recommended_threshold=None,
                false_reject_rate=None,
                false_accept_rate=None,
                eer=None,
                speaker_count=len(heldout_speakers),
                same_speaker_count=len(heldout_pos),
                different_speaker_count=len(heldout_neg),
                warning=(
                    "Held-out split has insufficient independent speakers or missing "
                    "same/different-speaker pairs."
                ),
            )
        eval_samples = heldout

    candidates_set = {-1.0, 1.0}
    for sample in train:
        candidates_set.add(sample.cos_sim)
        above = math.nextafter(sample.cos_sim, math.inf)
        if above <= 1.0:
            candidates_set.add(above)
    candidates = sorted(candidates_set)

    eligible: list[tuple[float, float, float]] = []
    for threshold in candidates:
        frr, far = _sample_rates(train_pos, train_neg, threshold)
        if far <= max_false_accept_rate and frr < 1.0:
            eligible.append((threshold, frr, far))

    eval_pos = [s for s in eval_samples if s.is_same_speaker]
    eval_neg = [s for s in eval_samples if not s.is_same_speaker]
    eval_speakers = {s.speaker_id for s in eval_samples}
    eval_candidates = sorted(
        {-1.0, 1.0}
        | {s.cos_sim for s in eval_samples}
        | {above for s in eval_samples if (above := math.nextafter(s.cos_sim, math.inf)) <= 1.0}
    )
    eer = _compute_eer(eval_pos, eval_neg, eval_candidates)

    if not eligible:
        return EcapaCalibrationResult(
            recommended_threshold=None,
            false_reject_rate=None,
            false_accept_rate=None,
            eer=eer,
            speaker_count=len(eval_speakers),
            same_speaker_count=len(eval_pos),
            different_speaker_count=len(eval_neg),
            warning=(
                f"No threshold satisfies max_false_accept_rate <= {max_false_accept_rate:.3f} "
                "without rejecting all same-speaker samples."
            ),
        )

    best_threshold, _, _ = min(eligible, key=lambda item: (item[1], item[2], -item[0]))
    eval_frr, eval_far = _sample_rates(eval_pos, eval_neg, best_threshold)
    warning = None
    if heldout_samples is not None and eval_far > max_false_accept_rate:
        warning = (
            f"Held-out false_accept_rate ({eval_far:.3f}) exceeded "
            f"max_false_accept_rate ({max_false_accept_rate:.3f})."
        )

    return EcapaCalibrationResult(
        recommended_threshold=best_threshold,
        false_reject_rate=eval_frr,
        false_accept_rate=eval_far,
        eer=eer,
        speaker_count=len(eval_speakers),
        same_speaker_count=len(eval_pos),
        different_speaker_count=len(eval_neg),
        warning=warning,
    )


FLOOR_TABLE_RECORD_TYPE = "maya_ecapa_floor_table"


def build_floor_table(reports: Sequence[object]) -> dict[str, object]:
    """Build a direction-scoped floor table from evaluated calibration reports.

    Only reports whose held-out evaluation produced ``status == "evaluated"`` may
    contribute a threshold. A direction without such evidence is simply absent, so
    runtime resolves it to ``uncalibrated`` instead of inheriting a prior.
    """
    directions: dict[str, dict[str, object]] = {}
    for report in reports:
        if not isinstance(report, dict):
            raise ValueError("each calibration report must be a JSON object")
        if report.get("record_type") != "maya_ecapa_calibration_report":
            raise ValueError("input is not a maya_ecapa_calibration_report")
        calibration = report.get("calibration")
        if not isinstance(calibration, dict):
            raise ValueError("calibration report is missing its calibration record")
        if calibration.get("status") != "evaluated":
            continue
        source = calibration.get("source_language")
        target = calibration.get("target_language")
        threshold = calibration.get("threshold")
        if source not in LANG_REGISTRY or target not in LANG_REGISTRY:
            raise ValueError("calibration report names an unsupported language")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not -1 <= threshold <= 1
        ):
            raise ValueError("evaluated calibration report is missing a valid threshold")
        heldout = calibration.get("heldout")
        false_acceptance = (
            heldout.get("false_acceptance_rate") if isinstance(heldout, dict) else None
        )
        key = f"{source}->{target}"
        entry = {
            "threshold": float(threshold),
            "status": "calibrated",
            "heldout_false_acceptance_rate": false_acceptance,
            "model_revision": calibration.get("model_revision"),
            "preprocessing_id": calibration.get("preprocessing_id"),
        }
        existing = directions.get(key)
        if existing is not None and existing["threshold"] != entry["threshold"]:
            raise ValueError(f"conflicting calibrated thresholds for {key}")
        directions[key] = entry
    if not directions:
        raise ValueError("no evaluated calibration report contributed a direction")
    return {
        "record_type": FLOOR_TABLE_RECORD_TYPE,
        "schema_version": "1.0",
        "limitations": (
            "Thresholds are empirical speaker-identity decisions for the recorded "
            "direction, model and preprocessing only. They are not voice-quality "
            "evidence, and absent directions remain uncalibrated."
        ),
        "directions": directions,
    }


def load_floor_table(path: Path) -> dict[str, float]:
    """Read a floor table into the ``source->target`` mapping the worker expects."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("floor table must be a JSON object")
    if payload.get("record_type") != FLOOR_TABLE_RECORD_TYPE:
        raise ValueError("input is not a maya_ecapa_floor_table")
    if payload.get("schema_version") != "1.0":
        raise ValueError("unsupported floor table schema version")
    directions = payload.get("directions")
    if not isinstance(directions, dict) or not directions:
        raise ValueError("floor table must contain at least one direction")
    floors: dict[str, float] = {}
    for key, entry in directions.items():
        if not isinstance(key, str) or key.count("->") != 1:
            raise ValueError("floor table keys must use source->target")
        source, target = key.split("->")
        if source not in LANG_REGISTRY or target not in LANG_REGISTRY:
            raise ValueError(f"floor table direction {key!r} uses an unsupported language")
        if not isinstance(entry, dict) or entry.get("status") != "calibrated":
            raise ValueError(f"floor table direction {key!r} is not calibrated")
        threshold = entry.get("threshold")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not -1 <= threshold <= 1
        ):
            raise ValueError(f"floor table direction {key!r} has an invalid threshold")
        floors[key] = float(threshold)
    return floors


def main(argv: list[str] | None = None) -> int:
    """Create a new offline report from JSON scores without changing runtime policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with scores and optional policy")
    parser.add_argument("output", type=Path, help="new JSON report; never overwrites")
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        parser.error("output must differ from input")
    try:
        content = args.input.read_bytes()
        payload = json.loads(content)
        if not isinstance(payload, dict) or set(payload) - {"scores", "policy"}:
            raise ValueError("input must contain scores and optionally policy")
        rows = payload.get("scores")
        policy_data = payload.get("policy", {})
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("scores must be a list of objects")
        if not isinstance(policy_data, dict):
            raise ValueError("policy must be an object")
        scores = [SpeakerScore(**row) for row in rows]
        policy = CalibrationPolicy(**policy_data)
        result = calibrate_ecapa_floor(scores, policy=policy)
        counts = {}
        for split in ("train", "heldout"):
            subset = [score for score in scores if score.split == split]
            positives = sum(item.reference_speaker == item.candidate_speaker for item in subset)
            counts[split] = {
                "samples": len(subset),
                "same_speaker": positives,
                "different_speaker": len(subset) - positives,
                "distinct_speakers": len(_speaker_set(subset)),
            }
        report = {
            "record_type": "maya_ecapa_calibration_report",
            "schema_version": "1.0",
            "input_sha256": hashlib.sha256(content).hexdigest(),
            "policy": asdict(policy),
            "coverage": counts,
            "runtime_floor_updated": False,
            "calibration": asdict(result),
        }
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output}; runtime floor was not updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
