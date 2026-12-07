"""Predict Maya speech duration before synthesis.

Maya3 does not expose a target-duration or speaking-rate parameter: it generates
frames until the model emits its own end-of-speech token. The engine does ship a
per-language affine duration prior fitted on its training corpus, and uses that
same prior for its duration guard. We reuse the exact coefficients so the planner
agrees with the engine without importing Maya or torch.

Model form (``maya3/assets/duration_prior.json``, Apache-2.0)::

    seconds = c0 + c1*indic_letters + c2*latin_letters + c3*pauses + c4*digits

The observed/predicted ratio quantiles are the engine's own corpus measurements.
They give a per-passage interval and a one-shot fit probability instead of a
single optimistic number."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.bundles.io import (
    contained_file,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
)
from maya_dub.contracts import (
    Contract,
    Identifier,
    Language,
    ReviewInputs,
    Sha256,
    SynthesisRequest,
    SynthesisResult,
    Versioned,
    digest,
)

PAUSE = re.compile(r"[,;:.!?।॥…\-]")

# Maya3 supports these 11 Indic languages plus English. A target outside this set
# cannot be synthesized by the pinned engine, regardless of translation support.
MAYA_LANGUAGES = (
    "as",
    "bn",
    "en",
    "gu",
    "hi",
    "kn",
    "ml",
    "mr",
    "or",
    "pa",
    "ta",
    "te",
)


@dataclass(frozen=True)
class LanguagePrior:
    intercept: float
    indic_letters: float
    latin_letters: float
    pauses: float
    digits: float
    samples: int
    ratio_p50: float
    ratio_p99: float


# Copied from maya3/assets/duration_prior.json at engine revision c6b3768.
PRIORS: dict[str, LanguagePrior] = {
    "as": LanguagePrior(0.0, 0.07962, 0.17764, 0.53121, 0.62254, 598, 0.937, 1.388),
    "bn": LanguagePrior(0.71369, 0.06604, 0.04537, 0.49869, 0.23288, 804, 0.974, 1.445),
    "en": LanguagePrior(2.87006, 0.01, 0.04601, 0.40336, 0.06541, 463, 0.959, 1.626),
    "gu": LanguagePrior(0.54378, 0.07044, 0.01, 0.50786, 0.24873, 534, 0.966, 1.511),
    "hi": LanguagePrior(2.44169, 0.05329, 0.02187, 0.43341, 0.37052, 506, 0.961, 1.622),
    "kn": LanguagePrior(1.71201, 0.06651, 0.01, 0.45228, 0.5053, 691, 0.968, 1.543),
    "ml": LanguagePrior(0.92428, 0.05706, 0.11842, 0.52651, 0.41106, 867, 0.98, 1.509),
    "mr": LanguagePrior(1.44052, 0.0719, 0.03206, 0.30526, 0.28705, 423, 0.962, 1.379),
    "or": LanguagePrior(0.0, 0.08134, 0.12578, 0.43209, 0.23588, 940, 0.947, 1.414),
    "pa": LanguagePrior(0.57673, 0.07431, 0.01, 0.39355, 0.37283, 529, 0.962, 1.536),
    "ta": LanguagePrior(2.05273, 0.05244, 0.01, 0.47524, 0.45486, 843, 0.96, 1.452),
    "te": LanguagePrior(0.45026, 0.07269, 0.0576, 0.46093, 0.39692, 703, 0.969, 1.487),
}


@dataclass(frozen=True)
class PriorCalibration:
    """Measured multiplicative correction and residual tail for a prior language."""

    factor: float
    ratio_p99: float
    passages: int
    source: str


# Measured native passages through this runtime. The engine prior is kept as the
# shape; a multiplicative factor corrects its language-level bias, and the residual
# p99 caps the slow tail used for target word counts.
PRIOR_CALIBRATION: dict[str, PriorCalibration] = {
    "as": PriorCalibration(
        factor=1.073,
        ratio_p99=1.40,
        passages=8,
        source="measured FLORES-200 Assamese passages through the pinned Maya runtime",
    ),
    "bn": PriorCalibration(
        factor=1.059,
        ratio_p99=1.35,
        passages=4,
        source="measured native Bengali passages through the pinned Maya runtime",
    ),
    "gu": PriorCalibration(
        factor=1.227,
        ratio_p99=1.45,
        passages=8,
        source="measured FLORES-200 Gujarati passages through the pinned Maya runtime",
    ),
    "kn": PriorCalibration(
        factor=1.017,
        ratio_p99=1.30,
        passages=8,
        source="measured FLORES-200 Kannada passages through the pinned Maya runtime",
    ),
    "ml": PriorCalibration(
        factor=1.114,
        ratio_p99=1.30,
        passages=8,
        source="measured FLORES-200 Malayalam passages through the pinned Maya runtime",
    ),
    "mr": PriorCalibration(
        factor=0.998,
        ratio_p99=1.35,
        passages=8,
        source="measured FLORES-200 Marathi passages through the pinned Maya runtime",
    ),
    "or": PriorCalibration(
        factor=1.257,
        ratio_p99=1.40,
        passages=8,
        source="measured FLORES-200 Odia passages through the pinned Maya runtime",
    ),
    "pa": PriorCalibration(
        factor=1.040,
        ratio_p99=1.45,
        passages=8,
        source="measured FLORES-200 Punjabi passages through the pinned Maya runtime",
    ),
    "ta": PriorCalibration(
        factor=1.082,
        ratio_p99=1.40,
        passages=5,
        source="measured native Tamil passages through the pinned Maya runtime",
    ),
    "te": PriorCalibration(
        factor=1.105,
        ratio_p99=1.45,
        passages=8,
        source="measured FLORES-200 Telugu passages through the pinned Maya runtime",
    ),
}


@dataclass(frozen=True)
class RateCalibration:
    """Measured words-per-second model for one language."""

    words_per_second: float
    digits_weight: float
    ratio_p50: float
    ratio_p99: float
    passages: int
    source: str

    def predict(self, text: str) -> float:
        units = len(text.split()) + self.digits_weight * sum(char.isdigit() for char in text)
        return max(0.35, units / self.words_per_second)


# Nine unique Hindi passages measured through this runtime. Median error is 1%,
# p90 27%, maximum 42%; digits are spoken as multi-word numbers, so they count as
# extra units. This is deliberately a rate model: Maya's engine prior under-predicts
# long Hindi passages by about 20-30% because its intercept absorbs short prompts.
RATE_CALIBRATION: dict[str, RateCalibration] = {
    "hi": RateCalibration(
        words_per_second=2.38,
        digits_weight=0.9,
        ratio_p50=1.0,
        ratio_p99=1.5,
        passages=9,
        source="measured Hindi passages through the pinned Maya runtime",
    ),
}


@dataclass(frozen=True)
class Calibration:
    """Measured English ridge on absolute speech duration."""

    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    ratio_p50: float
    ratio_p99: float
    passages: int
    source: str

    def predict(self, features: tuple[float, ...]) -> float:
        total = self.intercept
        for value, mean, scale, coefficient in zip(
            features, self.mean, self.scale, self.coef, strict=True
        ):
            total += coefficient * ((value - mean) / scale)
        return max(0.35, total)


# Fitted on 168 unique English passages measured through this exact Maya runtime.
# Five-fold held-out relative error: 10% median, 35% p90 overall; 7%/22% for
# passages of eight seconds or longer. Hindi has only nine unique passages, so it
# intentionally stays on the engine prior until more speakers are measured.
CALIBRATION: dict[str, Calibration] = {
    "en": Calibration(
        mean=(
            20.2083333333,
            90.4880952381,
            4.4882348281,
            4.3245410698,
            2.2081383744,
            9.375,
            36.0476190476,
            1.7792746243,
            1.5892857143,
            1.2380952381,
            0.0833333333,
            3.0297619048,
            0.195185184,
            109.6130952381,
        ),
        scale=(
            10.022506914,
            46.3637260838,
            0.6448791856,
            0.6367991661,
            0.528189823,
            1.9293704253,
            18.8858757768,
            0.2904618645,
            0.9656625972,
            1.2920917668,
            0.4930066486,
            1.9682769696,
            0.1377243181,
            56.0857045698,
        ),
        coef=(
            -0.0496233066,
            2.1679022087,
            -0.2083361654,
            -0.0733805855,
            -0.2268602031,
            0.1584055289,
            -0.1512610241,
            0.2153313698,
            -0.0704441571,
            0.3684008661,
            0.0295878131,
            -0.0563789906,
            0.2406753808,
            1.7420339125,
        ),
        intercept=8.0323809524,
        ratio_p50=1.0,
        ratio_p99=1.6,
        passages=168,
        source="measured English passages through the pinned Maya runtime",
    ),
}

# Count-like features scale with the chosen word count; per-word and per-character
# features stay fixed when we estimate a reworded passage.
_RIDGE_COUNT_FEATURES = frozenset({0, 1, 6, 8, 9, 10, 11, 13})


def _ridge_features(text: str) -> tuple[float, ...]:
    words = re.findall(r"[A-Za-z']+", text)
    count = len(words)
    chars = len(text.replace(" ", ""))
    lengths = [len(word) for word in words] or [0]
    mean_length = sum(lengths) / len(lengths)
    variance = sum((length - mean_length) ** 2 for length in lengths) / len(lengths)
    vowels = sum(1 for char in text.lower() if char in "aeiouy")
    return (
        float(count),
        float(chars),
        chars / max(count, 1),
        mean_length,
        math.sqrt(variance),
        float(max(lengths)),
        float(vowels),
        vowels / max(count, 1),
        float(len(re.findall(r"[.!?]+", text))),
        float(len(re.findall(r"[,;:]", text))),
        float(sum(char.isdigit() for char in text)),
        float(len(PAUSE.findall(text))),
        sum(1 for word in words if word[:1].isupper()) / max(count, 1),
        float(len(text)),
    )


class DurationPolicy(Contract):
    min_speed: Annotated[float, Field(ge=0.7, le=1.0)] = 0.7
    max_speed: Annotated[float, Field(ge=1.0, le=1.5)] = 1.5
    max_gap_seconds: Annotated[float, Field(ge=0.0, le=5.0)] = 1.5
    target_gap_seconds: Annotated[float, Field(ge=0.0, le=2.0)] = 0.5


class PassageDuration(Contract):
    segment_id: str
    language: str
    calibration: Literal["measured", "engine-prior"]
    slot_seconds: float
    current_words: int
    predicted_seconds: float
    predicted_speed: float
    predicted_gap_seconds: float
    verdict: Literal["fits", "too_long", "too_short"]
    slow_seconds_p99: float
    fast_seconds_p01: float
    one_shot_probability: float
    target_words: int


class DurationPlan(Versioned):
    record_type: Literal["maya_duration_plan"] = "maya_duration_plan"
    model: Literal["maya2-native-duration-prior"] = "maya2-native-duration-prior"
    language: str
    policy: DurationPolicy
    passages: list[PassageDuration]
    counts: dict[Literal["fits", "too_long", "too_short"], int]
    mean_one_shot_probability: float
    notes: list[str]


def require_prior(language: str) -> LanguagePrior:
    try:
        return PRIORS[language]
    except KeyError as error:
        raise ValueError(
            f"Maya has no duration prior for {language!r}; "
            f"supported targets: {', '.join(MAYA_LANGUAGES)}"
        ) from error


def _features(text: str) -> tuple[int, int, int, int]:
    letters = sum(1 for char in text if char.isalpha() or 0x900 <= ord(char) <= 0xDFF)
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    return letters - latin, latin, len(PAUSE.findall(text)), sum(char.isdigit() for char in text)


def _raw_seconds(text: str, language: str) -> float:
    prior = require_prior(language)
    indic, latin, pauses, digits = _features(text)
    seconds = (
        prior.intercept
        + prior.indic_letters * indic
        + prior.latin_letters * latin
        + prior.pauses * pauses
        + prior.digits * digits
    )
    return max(0.35, seconds)


def estimate_seconds(text: str, language: str) -> float:
    """Best single estimate of Maya speech duration, before generation."""
    calibration = CALIBRATION.get(language)
    if calibration is not None:
        return calibration.predict(_ridge_features(text))
    rate = RATE_CALIBRATION.get(language)
    if rate is not None:
        return rate.predict(text)
    prior_calibration = PRIOR_CALIBRATION.get(language)
    raw = _raw_seconds(text, language)
    if prior_calibration is not None:
        return raw * prior_calibration.factor
    return raw


def _quantiles(language: str) -> tuple[float, float]:
    calibration = CALIBRATION.get(language)
    if calibration is not None:
        return calibration.ratio_p50, calibration.ratio_p99
    rate = RATE_CALIBRATION.get(language)
    if rate is not None:
        return rate.ratio_p50, rate.ratio_p99
    prior_calibration = PRIOR_CALIBRATION.get(language)
    if prior_calibration is not None:
        return 1.0, prior_calibration.ratio_p99
    prior = require_prior(language)
    return prior.ratio_p50, prior.ratio_p99


def _sigma(language: str) -> float:
    p50, p99 = _quantiles(language)
    return math.log(p99 / p50) / 2.3263478740408408


def _probability(predicted: float, language: str, slot: float, policy: DurationPolicy) -> float:
    """Share of the measured pace distribution that lands inside the slot."""
    low = policy.min_speed * max(0.0, slot - policy.max_gap_seconds)
    high = policy.max_speed * slot
    if low >= high or predicted <= 0:
        return 0.0
    p50, _ = _quantiles(language)
    centre = math.log(predicted * p50)
    sigma = _sigma(language)
    normal = NormalDist()
    return max(
        0.0,
        min(
            1.0,
            normal.cdf((math.log(high) - centre) / sigma)
            - normal.cdf((math.log(max(low, 0.05)) - centre) / sigma),
        ),
    )


def target_word_count(text: str, language: str, slot: float, policy: DurationPolicy) -> int:
    """Words that place the median measured duration just before the slot end.

    The result is capped so that the slow tail of the measured pace distribution
    still fits under ``max_speed``. Without that cap, a model that under-predicts
    long text can recommend so many words that the next real call overshoots.
    """
    words = text.split()
    if not words:
        return 1
    p50, p99 = _quantiles(language)
    calibration = CALIBRATION.get(language)
    if calibration is not None:
        wanted = min(
            max(0.35, slot - policy.target_gap_seconds),
            policy.max_speed * slot / p99,
        )
        features = _ridge_features(text)
        count = len(words)
        upper = max(2, count * 3)
        for candidate in range(1, upper + 1):
            ratio = candidate / count
            scaled = tuple(
                value * ratio if index in _RIDGE_COUNT_FEATURES else value
                for index, value in enumerate(features)
            )
            if calibration.predict(scaled) >= wanted:
                return candidate
        return upper
    rate = RATE_CALIBRATION.get(language)
    if rate is not None:
        wanted = min(
            max(0.35, slot - policy.target_gap_seconds),
            policy.max_speed * slot / p99,
        )
        digits = sum(char.isdigit() for char in text)
        return max(1, round(wanted * rate.words_per_second - rate.digits_weight * digits))
    prior = require_prior(language)
    desired = min(
        max(0.35, slot - policy.target_gap_seconds) / p50,
        policy.max_speed * slot / p99,
    )
    prior_calibration = PRIOR_CALIBRATION.get(language)
    if prior_calibration is not None:
        # `desired` is in corrected seconds; invert the measured bias factor.
        desired = desired / prior_calibration.factor
    indic, latin, pauses, digits = _features(text)
    per_word = (
        (prior.indic_letters * indic + prior.latin_letters * latin) / len(words)
        + prior.pauses * pauses / len(words)
        + prior.digits * digits / len(words)
    )
    if per_word <= 0 or desired <= prior.intercept:
        return 1
    return max(1, round((desired - prior.intercept) / per_word))


def passage_duration(
    segment_id: str,
    text: str,
    language: str,
    slot_seconds: float,
    policy: DurationPolicy | None = None,
) -> PassageDuration:
    policy = policy or DurationPolicy()
    if slot_seconds <= 0:
        raise ValueError(f"{segment_id}: slot must be positive")
    require_prior(language)
    predicted = estimate_seconds(text, language)
    desired_duration = max(slot_seconds - policy.target_gap_seconds, 0.001)
    speed = max(policy.min_speed, min(1.0, predicted / desired_duration))
    if predicted > slot_seconds:
        speed = predicted / slot_seconds
    adjusted = predicted / speed
    if predicted > policy.max_speed * slot_seconds:
        verdict = "too_long"
    elif slot_seconds - adjusted >= policy.max_gap_seconds:
        verdict = "too_short"
    else:
        verdict = "fits"
    p50, p99 = _quantiles(language)
    ratio_low = p50 * math.exp(-2.3263478740408408 * _sigma(language))
    return PassageDuration(
        segment_id=segment_id,
        language=language,
        calibration="measured"
        if language in CALIBRATION or language in RATE_CALIBRATION or language in PRIOR_CALIBRATION
        else "engine-prior",
        slot_seconds=round(slot_seconds, 3),
        current_words=len(text.split()),
        predicted_seconds=round(predicted, 3),
        predicted_speed=round(speed, 3),
        predicted_gap_seconds=round(max(0.0, slot_seconds - adjusted), 3),
        verdict=verdict,
        slow_seconds_p99=round(predicted * p99, 3),
        fast_seconds_p01=round(predicted * ratio_low, 3),
        one_shot_probability=round(_probability(predicted, language, slot_seconds, policy), 3),
        target_words=(
            len(text.split())
            if verdict == "fits"
            else target_word_count(text, language, slot_seconds, policy)
        ),
    )


def plan_durations(inputs: ReviewInputs, policy: DurationPolicy | None = None) -> DurationPlan:
    """Predict every passage of a review or request before any GPU work."""
    policy = policy or DurationPolicy()
    language = inputs.translation.target_language
    texts = {row.segment_id: row.text for row in inputs.translation.translations}
    passages = [
        passage_duration(
            segment.segment_id,
            texts[segment.segment_id],
            language,
            segment.slot_end_seconds - segment.start_seconds,
            policy,
        )
        for segment in inputs.segments.segments
    ]
    counts: dict[Literal["fits", "too_long", "too_short"], int] = {
        "fits": 0,
        "too_long": 0,
        "too_short": 0,
    }
    for passage in passages:
        counts[passage.verdict] += 1
    return DurationPlan(
        schema_version="1.0",
        language=language,
        policy=policy,
        passages=passages,
        counts=counts,
        mean_one_shot_probability=round(
            sum(passage.one_shot_probability for passage in passages) / len(passages), 3
        ),
        notes=[
            "Prediction uses Maya's own per-language duration prior, not measured audio.",
            "English uses a ridge measured on 168 unique passages; Hindi uses a measured rate.",
            "Bengali and Tamil keep the engine prior with measured residual quantiles.",
            "Other targets stay on the engine prior until enough unique passages are measured.",
            "Maya has no speed or target-duration parameter; pace is fixed per text and seed.",
            "A too-short passage leaves silence; a too-long passage needs a reworded text.",
        ],
    )


# Measure the duration predictor against real Maya results


class DurationSample(Contract):
    language: str
    text: str
    slot_seconds: float
    actual_seconds: float
    predicted_seconds: float
    relative_error: float
    predicted_verdict: Literal["fits", "too_long", "too_short"]
    actual_verdict: Literal["fits", "too_long", "too_short"]
    attempts: int


class LanguageCalibration(Contract):
    language: str
    passages: int
    attempts: int
    mae_seconds: float
    median_relative_error: float
    p90_relative_error: float
    mean_signed_ratio: float
    predicted_too_long: int
    blocked_correctly: int
    blocked_wrongly: int
    flagged_short_correctly: int
    actual_fits: int
    actual_too_long: int
    actual_too_short: int


class DurationCalibrationReport(Versioned):
    record_type: Literal["maya_duration_calibration"] = "maya_duration_calibration"
    policy: DurationPolicy
    languages: list[LanguageCalibration]
    samples: list[DurationSample]
    skipped_results: int
    notes: list[str]


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def collect(root: Path, policy: DurationPolicy | None = None) -> DurationCalibrationReport:
    policy = policy or DurationPolicy()
    requests: dict[str, SynthesisRequest] = {}
    for path in root.rglob("request.json"):
        try:
            request = read_record(path, SynthesisRequest)
        except (ValueError, OSError):
            continue
        requests[digest(request)] = request
    grouped: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    skipped = 0
    for path in root.rglob("result.json"):
        try:
            result = read_record(path, SynthesisResult)
        except (ValueError, OSError):
            skipped += 1
            continue
        request = requests.get(result.request_digest)
        if request is None or result.status != "complete":
            skipped += 1
            continue
        texts = {row.segment_id: row.text for row in request.translation.translations}
        segments = {row.segment_id: row for row in request.segments.segments}
        for segment in result.segments:
            if segment.status != "succeeded" or segment.audio is None:
                continue
            text = texts.get(segment.segment_id)
            source = segments.get(segment.segment_id)
            if not text or source is None:
                continue
            slot = round(source.slot_end_seconds - source.start_seconds, 3)
            grouped[(request.translation.target_language, text, slot)].append(
                segment.audio.duration_seconds
            )
    samples = []
    for (language, text, slot), durations in grouped.items():
        actual = sorted(durations)[len(durations) // 2]
        prediction = passage_duration("sample", text, language, slot, policy)
        if actual > policy.max_speed * slot:
            actual_verdict = "too_long"
        elif slot - actual / policy.min_speed >= policy.max_gap_seconds:
            actual_verdict = "too_short"
        else:
            actual_verdict = "fits"
        samples.append(
            DurationSample(
                language=language,
                text=text,
                slot_seconds=slot,
                actual_seconds=round(actual, 3),
                predicted_seconds=prediction.predicted_seconds,
                relative_error=round(abs(prediction.predicted_seconds - actual) / actual, 4),
                predicted_verdict=prediction.verdict,
                actual_verdict=actual_verdict,
                attempts=len(durations),
            )
        )
    samples.sort(key=lambda sample: (sample.language, -sample.relative_error))
    by_language: dict[str, list[DurationSample]] = defaultdict(list)
    for sample in samples:
        by_language[sample.language].append(sample)
    languages = []
    for language, rows in sorted(by_language.items()):
        relative = [row.relative_error for row in rows]
        ratios = [row.predicted_seconds / row.actual_seconds for row in rows]
        languages.append(
            LanguageCalibration(
                language=language,
                passages=len(rows),
                attempts=sum(row.attempts for row in rows),
                mae_seconds=round(
                    sum(abs(row.predicted_seconds - row.actual_seconds) for row in rows)
                    / len(rows),
                    3,
                ),
                median_relative_error=round(_percentile(relative, 0.5), 4),
                p90_relative_error=round(_percentile(relative, 0.9), 4),
                mean_signed_ratio=round(sum(ratios) / len(ratios), 4),
                predicted_too_long=sum(row.predicted_verdict == "too_long" for row in rows),
                blocked_correctly=sum(
                    row.predicted_verdict == "too_long" and row.actual_verdict == "too_long"
                    for row in rows
                ),
                blocked_wrongly=sum(
                    row.predicted_verdict == "too_long" and row.actual_verdict != "too_long"
                    for row in rows
                ),
                flagged_short_correctly=sum(
                    row.predicted_verdict == "too_short" and row.actual_verdict == "too_short"
                    for row in rows
                ),
                actual_fits=sum(row.actual_verdict == "fits" for row in rows),
                actual_too_long=sum(row.actual_verdict == "too_long" for row in rows),
                actual_too_short=sum(row.actual_verdict == "too_short" for row in rows),
            )
        )
    return DurationCalibrationReport(
        schema_version="1.0",
        policy=policy,
        languages=languages,
        samples=samples,
        skipped_results=skipped,
        notes=[
            "Durations are deduplicated by language, exact text and slot.",
            "Actual fit uses the measured WAV duration, split into fits, too long and too short.",
            "Only verified natural result WAVs are included.",
            "A large p90 error or few passages means that language is not calibrated.",
        ],
    )


def write_report(report: DurationCalibrationReport, destination: Path) -> None:
    destination.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n")


# Compare advisory predictions with verified original synthesis audio


class MeasuredDurationItem(Contract):
    segment_id: Identifier
    text: str
    selected_variant: Literal["primary", "compact"]
    slot_seconds: float
    predicted_seconds: float
    measured_seconds: float
    duration_error_seconds: float
    required_tempo: float
    measured_overflow: bool
    audio_sha256: Sha256

    @property
    def error_seconds(self) -> float:
        return self.duration_error_seconds


class MeasuredDurationReport(Contract):
    record_type: Literal["maya_measured_duration_comparison"] = "maya_measured_duration_comparison"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    source_digest: Sha256
    transcript_digest: Sha256
    segments_digest: Sha256
    target_language: Language
    max_tempo: Literal[1.18, 1.23] = 1.23
    passages: list[MeasuredDurationItem]
    note: Literal["Strict original slots; source-bound slack requires separate review."] = (
        "Strict original slots; source-bound slack requires separate review."
    )


def compare_measured_durations(request_root: Path, result_root: Path) -> MeasuredDurationReport:
    """Verify the bundle identities and compare estimates to natural WAV durations.

    This diagnostic never authorizes text or placement. Overflow refers only to
    the approved original slot; a separately reviewed slack plan can differ.
    """
    from maya_dub.worker import SegmentReceipt, conditioning_identity

    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    texts = {row.segment_id: row for row in request.translation.translations}
    audio = {row.segment_id: row.audio for row in result.segments}
    evidence = {asset.path for asset in result.recovery_receipts}
    policy = DurationPolicy(min_speed=1.0, max_speed=1.23, max_gap_seconds=1.0)
    rows = []
    for segment in request.segments.segments:
        asset = audio[segment.segment_id]
        if asset is None:
            raise ValueError(f"missing audio for {segment.segment_id}")
        slot = segment.slot_end_seconds - segment.start_seconds
        item = texts[segment.segment_id]
        receipt_path = f"receipts/{segment.segment_id}.json"
        if receipt_path not in evidence:
            raise ValueError(f"missing sealed generation receipt for {segment.segment_id}")
        receipt = read_record(contained_file(result_root, receipt_path), SegmentReceipt)
        if (
            receipt.request_digest != digest(request)
            or receipt.conditioning_identity != conditioning_identity(request)
            or receipt.segment_id != segment.segment_id
            or receipt.audio != asset
        ):
            raise ValueError(f"generation receipt identity differs for {segment.segment_id}")
        qc = receipt.qc_report
        if qc is None:
            if item.compact_text is not None:
                raise ValueError(f"selected wording is not recorded for {segment.segment_id}")
            variant = "primary"
            text = item.text
        else:
            variant = qc.get("selected_variant")
            if variant not in ("primary", "compact") or qc.get("segment_id") != segment.segment_id:
                raise ValueError(f"invalid selected variant for {segment.segment_id}")
            text = item.text if variant == "primary" else item.compact_text
            if (
                text is None
                or qc.get("selected_text") != text
                or qc.get("selected_text_sha256")
                != hashlib.sha256(text.encode("utf-8")).hexdigest()
            ):
                raise ValueError(
                    f"selected text differs from approved wording for {segment.segment_id}"
                )
        predicted = passage_duration(
            segment.segment_id, text, request.translation.target_language, slot, policy
        ).predicted_seconds
        actual = asset.sample_count / asset.sample_rate
        rows.append(
            MeasuredDurationItem(
                segment_id=segment.segment_id,
                text=text,
                selected_variant=variant,
                slot_seconds=slot,
                predicted_seconds=predicted,
                measured_seconds=round(actual, 6),
                duration_error_seconds=round(actual - predicted, 6),
                required_tempo=round(max(1.0, actual / slot), 6),
                measured_overflow=actual > slot * 1.23,
                audio_sha256=asset.sha256,
            )
        )
    return MeasuredDurationReport(
        request_digest=digest(request),
        result_digest=digest(result),
        source_digest=digest(request.source),
        transcript_digest=digest(request.transcript),
        segments_digest=digest(request.segments),
        target_language=request.translation.target_language,
        passages=rows,
    )


# Compare machine translations with human target text before enabling a pair

_DIGITS = re.compile(r"\d+")


class TranslationSample(Contract):
    segment_id: str
    source: str
    reference: str
    candidate: str
    slot_seconds: float


class TranslationEvaluation(Versioned):
    record_type: Literal["maya_translation_evaluation"] = "maya_translation_evaluation"
    language: str
    candidate_name: str
    samples: int
    chrf: float
    length_ratio: float
    digit_f1: float
    glossary_recall: float
    fits: int
    too_long: int
    too_short: int
    mean_speed: float
    max_speed: float
    max_gap_seconds: float
    notes: list[str]


def _digit_f1(reference: str, candidate: str) -> float:
    expected = set(_DIGITS.findall(reference))
    actual = set(_DIGITS.findall(candidate))
    if not expected and not actual:
        return 1.0
    if not expected or not actual:
        return 0.0
    overlap = len(expected & actual)
    precision = overlap / len(actual)
    recall = overlap / len(expected)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _chrf(references: list[str], candidates: list[str]) -> float:
    try:
        from sacrebleu.metrics import CHRF
    except ImportError as error:
        raise ValueError("translation evaluation requires sacrebleu") from error
    return round(CHRF().corpus_score(candidates, [references]).score, 3)


def evaluate_translation(
    language: str,
    candidate_name: str,
    samples: list[TranslationSample],
    *,
    glossary: tuple[str, ...] = (),
    policy: DurationPolicy | None = None,
) -> TranslationEvaluation:
    if not samples:
        raise ValueError("translation evaluation needs at least one sample")
    policy = policy or DurationPolicy()
    references = [sample.reference for sample in samples]
    candidates = [sample.candidate for sample in samples]
    chrf = _chrf(references, candidates)
    reference_words = sum(len(reference.split()) for reference in references)
    candidate_words = sum(len(candidate.split()) for candidate in candidates)
    length_ratio = round(candidate_words / reference_words, 4) if reference_words else 0.0
    digit_f1 = round(
        sum(_digit_f1(sample.reference, sample.candidate) for sample in samples) / len(samples), 4
    )
    present = [term for term in glossary if any(term in sample.reference for sample in samples)]
    glossary_recall = (
        round(
            sum(
                1
                for term in present
                if all(term in sample.candidate for sample in samples if term in sample.reference)
            )
            / len(present),
            4,
        )
        if present
        else 1.0
    )
    fits = too_long = too_short = 0
    speeds = []
    gaps = []
    for sample in samples:
        result = passage_duration(
            sample.segment_id,
            sample.candidate,
            language,
            sample.slot_seconds,
            policy,
        )
        fits += result.verdict == "fits"
        too_long += result.verdict == "too_long"
        too_short += result.verdict == "too_short"
        speeds.append(result.predicted_speed)
        gaps.append(result.predicted_gap_seconds)
    return TranslationEvaluation(
        schema_version="1.0",
        language=language,
        candidate_name=candidate_name,
        samples=len(samples),
        chrf=chrf,
        length_ratio=length_ratio,
        digit_f1=digit_f1,
        glossary_recall=glossary_recall,
        fits=fits,
        too_long=too_long,
        too_short=too_short,
        mean_speed=round(sum(speeds) / len(speeds), 4),
        max_speed=round(max(speeds), 4),
        max_gap_seconds=round(max(gaps), 4),
        notes=[
            "chrF is a surface similarity screen, not proof of meaning.",
            "digit F1 compares digit tokens only; spelled-out numbers are not normalized.",
            "glossary recall is exact string matching against the supplied target terms.",
            "Fit uses the calibrated duration predictor, not measured audio.",
        ],
    )
