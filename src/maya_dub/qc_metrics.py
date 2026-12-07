"""CPU-only, opt-in measurements for checking generated speech.

Speaker verification is injected by the caller: this module never downloads models.
A missing measurement is reported as unavailable, not as a passing check.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from maya_dub.languages import LANG_REGISTRY

Samples = TypeVar("Samples", bound=Sequence[float])
SpeakerFloorStatus = Literal["calibrated", "language_default", "uncalibrated", "skipped"]


class SpeakerVerifier(Protocol):
    """Compare speech with a reference embedding using an initialized local verifier."""

    def similarity(self, wav: Sequence[float], sample_rate: int, reference: object) -> float: ...


@dataclass(frozen=True)
class SpeakerFloor:
    """A threshold plus how far its evidence actually reaches.

    ``calibrated`` means an empirical, direction-scoped calibration selected the
    threshold. ``language_default`` is the unspecific per-language prior.
    ``uncalibrated`` means no direction-scoped threshold exists, so a measured
    similarity is recorded but must not be scored as a pass or a fail.
    """

    value: float | None
    status: SpeakerFloorStatus
    direction: str
    note: str

    @property
    def blocks(self) -> bool:
        return self.value is not None and self.status not in ("uncalibrated", "skipped")


@dataclass(frozen=True)
class VoiceReference:
    f0_median_hz: float | None = None
    embedding: object | None = None


@dataclass(frozen=True)
class ChunkEvaluation:
    trimmed_duration_s: float
    f0_median_hz: float | None
    f0_relative_error: float | None
    speaker_similarity: float | None
    duration_ok: bool
    pitch_ok: bool | None
    speaker_ok: bool | None
    speaker_floor: float | None = None
    speaker_floor_status: str | None = None

    @property
    def passed(self) -> bool:
        speaker_allows = self.speaker_ok is True or (
            self.speaker_ok is None and self.speaker_floor_status in ("uncalibrated", "skipped")
        )
        return self.duration_ok and self.pitch_ok is True and speaker_allows

    @property
    def review_required(self) -> bool:
        return not self.passed or self.speaker_ok is None


def trim_silence(wav: Samples, sr: int, pad_ms: float = 30, threshold: float = 0.001) -> Samples:
    """Trim samples below an absolute amplitude threshold, retaining edge padding.

    All-silent input becomes empty. Samples are assumed to be normalized mono audio.
    """
    if sr <= 0 or pad_ms < 0 or threshold < 0:
        raise ValueError("invalid silence trimming parameters")
    if not math.isfinite(pad_ms) or not math.isfinite(threshold):
        raise ValueError("silence trimming parameters must be finite")
    first = None
    last = None
    for i, sample in enumerate(wav):
        if not math.isfinite(float(sample)):
            raise ValueError("audio contains non-finite samples")
        if abs(sample) > threshold:
            if first is None:
                first = i
            last = i
    if first is None or last is None:
        return wav[0:0]
    padding = round(sr * pad_ms / 1000)
    return wav[max(0, first - padding) : min(len(wav), last + padding + 1)]


def compute_f0_median(wav: Sequence[float], sr: int) -> float | None:
    """Estimate median periodic F0; return None without enough periodic frames.

    Energy alone cannot distinguish voiced speech from noise. A normalized
    autocorrelation check rejects aperiodic YIN candidates. This remains a
    heuristic, not a validated speaker-identity or voice-activity detector.
    librosa and numpy are optional voice dependencies and imported only on use.
    """
    if sr <= 132:
        raise ValueError("sample rate must support the minimum pitch")
    import librosa
    import numpy as np

    y = np.asarray(wav, dtype=float)
    if y.ndim != 1 or not np.all(np.isfinite(y)):
        raise ValueError("audio must be finite mono samples")
    frame_length = 2048
    if len(y) < frame_length or np.max(np.abs(y), initial=0) <= 0.001:
        return None
    hop = 256
    f0 = librosa.yin(
        y,
        fmin=65,
        fmax=min(450, sr / 2 - 1),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop,
        center=False,
    )
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop, center=False)[0]
    periodic = []
    for index, candidate in enumerate(f0):
        if rms[index] <= 0.005 or not np.isfinite(candidate) or candidate <= 0:
            continue
        frame = y[index * hop : index * hop + frame_length]
        frame = frame - np.mean(frame)
        lag = round(sr / candidate)
        if lag <= 0 or lag >= frame_length:
            continue
        left, right = frame[:-lag], frame[lag:]
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        if denominator > 0 and np.dot(left, right) / denominator >= 0.5:
            periodic.append(float(candidate))
    return float(np.median(periodic)) if len(periodic) >= 3 else None


def ecapa_floor_for_language(tgt_lang: str) -> float:
    """Return the canonical ECAPA cosine similarity floor for a Maya synthesis target."""
    language = LANG_REGISTRY.get(tgt_lang)
    if language is None:
        raise ValueError(f"unsupported target language for QC: {tgt_lang!r}")
    return language.ecapa_floor


def resolve_speaker_floor(
    source_language: str,
    target_language: str,
    *,
    override: float | None = None,
    calibrated: Mapping[str, float] | None = None,
) -> SpeakerFloor:
    """Resolve the speaker-similarity threshold for one dubbing direction.

    Only a direction-scoped, empirically calibrated threshold may block a
    candidate. The per-language prior is reported for same-language work but is
    not evidence for a cross-lingual direction, which therefore stays
    uncalibrated instead of failing every genuine speaker.
    """
    for code in (source_language, target_language):
        if code not in LANG_REGISTRY:
            raise ValueError(f"unsupported language for speaker QC: {code!r}")
    direction = f"{source_language}->{target_language}"
    if override is not None:
        if (
            isinstance(override, bool)
            or not isinstance(override, (int, float))
            or not math.isfinite(override)
            or not -1 <= override <= 1
        ):
            raise ValueError("speaker floor must be finite and between -1 and 1")
        return SpeakerFloor(float(override), "calibrated", direction, "operator-supplied floor")
    if calibrated:
        value = calibrated.get(direction)
        if value is not None:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not -1 <= value <= 1
            ):
                raise ValueError("calibrated speaker floor must be finite and between -1 and 1")
            return SpeakerFloor(
                float(value),
                "calibrated",
                direction,
                "direction-scoped empirical calibration",
            )
    if source_language == target_language:
        return SpeakerFloor(
            ecapa_floor_for_language(target_language),
            "language_default",
            direction,
            "same-language prior; not validated per speaker or recording",
        )
    return SpeakerFloor(
        None,
        "uncalibrated",
        direction,
        "no direction-scoped calibration; similarity is reported for review only",
    )


def score_qc_candidate(evaluation: ChunkEvaluation) -> float:
    """Rank failed candidates; omit skipped or uncalibrated speaker scores."""
    cos_sim = (
        float(evaluation.speaker_similarity)
        if evaluation.speaker_similarity is not None
        and evaluation.speaker_floor_status not in ("skipped", "uncalibrated")
        else 0.0
    )
    f0_term = (
        1.0 - float(evaluation.f0_relative_error)
        if evaluation.f0_relative_error is not None
        else 0.0
    )
    return 0.6 * cos_sim + 0.4 * f0_term


def evaluate_tts_chunk(
    tts_wav: Sequence[float],
    sr: int,
    voice: VoiceReference,
    expected_dur_s: float,
    *,
    speaker_floor: float | None = None,
    tgt_lang: str | None = None,
    verifier: SpeakerVerifier | None = None,
    speaker_floor_status: SpeakerFloorStatus | None = None,
) -> ChunkEvaluation:
    """Evaluate available evidence; missing reference/verifier cannot pass the gate.

    ``speaker_floor_status="uncalibrated"`` records the measured similarity but
    leaves ``speaker_ok`` undefined instead of rejecting a genuine speaker against
    a threshold that was never validated for this direction.
    """
    uncalibrated = speaker_floor_status in ("uncalibrated", "skipped")
    if speaker_floor is None and not uncalibrated:
        speaker_floor = ecapa_floor_for_language(tgt_lang) if tgt_lang is not None else 0.65
    resolved_status: SpeakerFloorStatus = (
        speaker_floor_status
        if speaker_floor_status is not None
        else ("uncalibrated" if speaker_floor is None else "language_default")
    )
    if not math.isfinite(expected_dur_s) or expected_dur_s <= 0:
        raise ValueError("expected duration must be positive and finite")
    if speaker_floor is not None and (
        not math.isfinite(speaker_floor) or not -1 <= speaker_floor <= 1
    ):
        raise ValueError("invalid speaker similarity floor")
    trimmed = trim_silence(tts_wav, sr)
    duration = len(trimmed) / sr
    pitch = compute_f0_median(trimmed, sr) if len(trimmed) else None
    ref_pitch = voice.f0_median_hz
    if ref_pitch is not None and (not math.isfinite(ref_pitch) or ref_pitch <= 0):
        raise ValueError("reference pitch must be positive and finite")
    pitch_error = abs(pitch - ref_pitch) / ref_pitch if pitch is not None and ref_pitch else None
    similarity = None
    if verifier is not None and voice.embedding is not None and len(trimmed):
        similarity = float(verifier.similarity(trimmed, sr, voice.embedding))
        if not math.isfinite(similarity) or not -1 <= similarity <= 1:
            raise ValueError("invalid speaker similarity")
    if uncalibrated or speaker_floor is None:
        speaker_ok = None
    else:
        speaker_ok = similarity >= speaker_floor if similarity is not None else None
    return ChunkEvaluation(
        trimmed_duration_s=duration,
        f0_median_hz=pitch,
        f0_relative_error=pitch_error,
        speaker_similarity=similarity,
        duration_ok=0.45 * expected_dur_s <= duration <= 1.45 * expected_dur_s,
        pitch_ok=pitch_error <= 0.30 if pitch_error is not None else None,
        speaker_ok=speaker_ok,
        speaker_floor=speaker_floor,
        speaker_floor_status=resolved_status,
    )
