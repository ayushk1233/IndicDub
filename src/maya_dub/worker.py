"""CPU-testable sequential synthesis orchestration; adapters own model execution.

This module does not load Maya or provide an executable GPU entry point. A real
adapter must independently verify the runtime it reports before calling this layer.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from pydantic import Field, JsonValue, field_validator

from maya_dub.asymmetric_fit import FitStatus, plan_asymmetric_fit
from maya_dub.backend_identity import BackendCapabilities, inspect_backend_capabilities
from maya_dub.bundles.io import describe_audio, validate_request_bundle, write_record_new
from maya_dub.config import AppConfig
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    Identifier,
    RuntimeReceipt,
    Segment,
    Sha256,
    SynthesisRequest,
    canonical_bytes,
    digest,
    finite_settings,
)
from maya_dub.mlx_backend import MlxEngineAdapter, MlxTts
from maya_dub.qc_metrics import (
    ChunkEvaluation,
    SpeakerFloorStatus,
    SpeakerVerifier,
    VoiceReference,
    evaluate_tts_chunk,
    resolve_speaker_floor,
    score_qc_candidate,
    trim_silence,
)

logger = logging.getLogger(__name__)
_PAUSE_TAG_RE = re.compile(r"\[pause\s+[^\]]*\]", re.IGNORECASE)


class Engine(Protocol):
    def runtime_receipt(self) -> RuntimeReceipt: ...

    def register_reference(self, audio: Path, text: str, language: str) -> None: ...

    def generate(
        self, text: str, language: str, destination: Path
    ) -> dict[str, JsonValue] | None: ...


class SegmentReceipt(Contract):
    request_digest: Sha256
    conditioning_identity: Sha256
    segment_id: Identifier
    audio: AudioAsset
    generation_seconds: Annotated[float, Field(ge=0)]
    engine_info: dict[str, JsonValue] | None = None
    qc_report: dict[str, JsonValue] | None = None

    @field_validator("engine_info", "qc_report")
    @classmethod
    def finite_info(cls, value):
        return finite_settings(value) if value is not None else None


@dataclass(frozen=True)
class Utterance:
    """Pre-synthesis utterance unit eligible for short-utterance merging."""

    segment_id: str
    start_seconds: float
    end_seconds: float
    text: str
    speaker_id: str = "default"
    slot_end_seconds: float | None = None
    compact_text: str | None = None
    active_speech_seconds: float | None = None
    merged_segment_ids: tuple[str, ...] = ()

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class QCPolicy:
    """Opt-in post-TTS voice/pitch/duration QC retry policy."""

    enabled: bool = True
    speaker_similarity_mode: Literal["skip", "observe", "enforce"] = "skip"
    speaker_floor: float | None = None
    calibrated_floors: Mapping[str, float] | None = None
    ref_text_trusted: bool = True
    allow_spk_fallback: bool = True
    max_retries: int = 2
    attempt2_temp_delta: float = 0.10
    attempt2_min_temp: float = 0.65
    attempt3_temp: float = 0.70
    seed_stride: int = 1009


@dataclass(frozen=True)
class _CandidateAttempt:
    attempt: int
    mode: Literal["icl_spk", "spk"]
    seed: int
    temperature: float
    path: Path
    sr: int
    generation_seconds: float
    engine_info: dict[str, JsonValue] | None
    evaluation: ChunkEvaluation
    score: float


@dataclass(frozen=True)
class _VariantOutcome:
    variant: Literal["primary", "compact"]
    text: str
    chosen: _CandidateAttempt
    attempts: tuple[_CandidateAttempt, ...]
    passed_qc: bool
    warnings: tuple[dict[str, JsonValue], ...]


def _spoken_word_count(text: str) -> int:
    stripped = _PAUSE_TAG_RE.sub(" ", text)
    return len(stripped.split())


def _format_pause_tag(gap_seconds: float) -> str:
    clamped = max(0.0, round(gap_seconds, 2))
    formatted = f"{clamped:.2f}".rstrip("0")
    if formatted.endswith("."):
        formatted += "0"
    return f"[pause {formatted}s]"


def _combine_utterances(left: Utterance, right: Utterance, gap_seconds: float) -> Utterance:
    pause_tag = _format_pause_tag(gap_seconds)
    text = f"{left.text.strip()} {pause_tag} {right.text.strip()}"
    if left.compact_text is not None or right.compact_text is not None:
        left_compact = (left.compact_text if left.compact_text is not None else left.text).strip()
        right_compact = (
            right.compact_text if right.compact_text is not None else right.text
        ).strip()
        compact_text: str | None = f"{left_compact} {pause_tag} {right_compact}"
    else:
        compact_text = None
    if left.active_speech_seconds is not None or right.active_speech_seconds is not None:
        left_active = (
            left.active_speech_seconds
            if left.active_speech_seconds is not None
            else left.duration_seconds
        )
        right_active = (
            right.active_speech_seconds
            if right.active_speech_seconds is not None
            else right.duration_seconds
        )
        active_speech: float | None = left_active + right_active
    else:
        active_speech = None
    left_ids = left.merged_segment_ids or (left.segment_id,)
    right_ids = right.merged_segment_ids or (right.segment_id,)
    return Utterance(
        segment_id=left.segment_id,
        start_seconds=left.start_seconds,
        end_seconds=right.end_seconds,
        text=text,
        speaker_id=left.speaker_id,
        slot_end_seconds=(
            right.slot_end_seconds if right.slot_end_seconds is not None else left.slot_end_seconds
        ),
        compact_text=compact_text,
        active_speech_seconds=active_speech,
        merged_segment_ids=(*left_ids, *right_ids),
    )


def merge_short_utterances(
    utterances: Sequence[Utterance],
    *,
    max_words: int = 3,
    max_duration_s: float = 1.5,
    max_gap_s: float = 0.6,
) -> list[Utterance]:
    """Merge short utterances (<3 words and <1.5s) into adjacent same-speaker neighbors."""
    if max_words < 1 or not math.isfinite(max_duration_s) or max_duration_s <= 0:
        raise ValueError("invalid short-utterance merge thresholds")
    if not math.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be positive and finite")
    items = list(utterances)
    for idx, item in enumerate(items):
        if (
            not math.isfinite(item.start_seconds)
            or not math.isfinite(item.end_seconds)
            or item.start_seconds < 0
            or item.end_seconds <= item.start_seconds
        ):
            raise ValueError(f"invalid utterance interval for {item.segment_id!r}")
        if idx > 0 and item.start_seconds < items[idx - 1].end_seconds - 1e-9:
            raise ValueError("utterances must be ordered and non-overlapping")

    changed = True
    while changed:
        changed = False
        for idx, current in enumerate(items):
            if (
                _spoken_word_count(current.text) >= max_words
                or current.duration_seconds >= max_duration_s
            ):
                continue
            left_gap: float | None = None
            right_gap: float | None = None
            if idx > 0 and items[idx - 1].speaker_id == current.speaker_id:
                gap = max(0.0, current.start_seconds - items[idx - 1].end_seconds)
                if gap < max_gap_s:
                    left_gap = gap
            if idx + 1 < len(items) and items[idx + 1].speaker_id == current.speaker_id:
                gap = max(0.0, items[idx + 1].start_seconds - current.end_seconds)
                if gap < max_gap_s:
                    right_gap = gap
            if left_gap is None and right_gap is None:
                continue
            if left_gap is not None and (right_gap is None or left_gap <= right_gap):
                merged = _combine_utterances(items[idx - 1], current, left_gap)
                items[idx - 1 : idx + 1] = [merged]
            else:
                assert right_gap is not None
                merged = _combine_utterances(current, items[idx + 1], right_gap)
                items[idx : idx + 2] = [merged]
            changed = True
            break
    return items


def conditioning_identity(request: SynthesisRequest) -> str:
    """Bind in-memory conditioning to the entire reference and runtime spec.

    There is no persistent conditioning cache; this identity is recorded to enable
    future validation, not evidence that two different runtimes are equivalent.
    """
    value = {
        "reference": request.reference.model_dump(mode="json"),
        "runtime": request.runtime.model_dump(mode="json"),
        "runtime_payload": [
            asset.model_dump(mode="json")
            for asset in sorted(request.inventory, key=lambda asset: asset.path)
            if asset.path.startswith("runtime/")
        ],
    }
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return hashlib.sha256(data).hexdigest()


def _read_mono_wav(path: Path) -> tuple[list[float], int]:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return audio.mean(axis=1).tolist(), sample_rate


def _supports_spk_fallback(engine: Any) -> bool:
    checker = getattr(engine, "supports_spk_fallback", None)
    if callable(checker):
        return bool(checker())
    return hasattr(engine, "generate_for_voice")


def _synthesize_with_engine(
    engine: Any,
    *,
    text: str,
    language: str,
    destination: Path,
    seed: int | None,
    temperature: float | None,
    mode: Literal["icl_spk", "spk"] | None,
) -> dict[str, JsonValue] | None:
    if hasattr(engine, "generate_for_voice"):
        return engine.generate_for_voice(
            "default",
            text,
            language,
            destination,
            seed=seed,
            temperature=temperature,
            mode=mode,
        )
    return engine.generate(text, language, destination)


def _attempt_to_dict(candidate: _CandidateAttempt) -> dict[str, JsonValue]:
    ev = candidate.evaluation
    return {
        "attempt": candidate.attempt,
        "mode": candidate.mode,
        "seed": candidate.seed,
        "temperature": candidate.temperature,
        "trimmed_duration_s": ev.trimmed_duration_s,
        "f0_median_hz": ev.f0_median_hz,
        "f0_relative_error": ev.f0_relative_error,
        "speaker_similarity": ev.speaker_similarity,
        "speaker_floor": ev.speaker_floor,
        "speaker_floor_status": ev.speaker_floor_status,
        "duration_ok": ev.duration_ok,
        "pitch_ok": ev.pitch_ok,
        "speaker_ok": ev.speaker_ok,
        "passed": ev.passed,
        "score": candidate.score,
    }


def _synthesize_variant_with_qc(
    *,
    engine: Any,
    segment: Segment,
    segment_index: int,
    variant: Literal["primary", "compact"],
    text: str,
    tgt_lang: str,
    expected_dur_s: float,
    voice_ref: VoiceReference,
    speaker_floor: float | None,
    speaker_floor_status: SpeakerFloorStatus,
    verifier: SpeakerVerifier | None,
    qc_policy: QCPolicy,
    base_seed: int,
    base_temp: float,
    default_mode: Literal["icl_spk", "spk"],
    candidates_dir: Path,
) -> _VariantOutcome:
    initial_mode: Literal["icl_spk", "spk"] = (
        "spk" if not qc_policy.ref_text_trusted else default_mode
    )
    variant_offset = 0 if variant == "primary" else 100
    candidates: list[_CandidateAttempt] = []
    warnings: list[dict[str, JsonValue]] = []

    def run_attempt(
        attempt_num: int,
        *,
        mode: Literal["icl_spk", "spk"],
        seed: int,
        temperature: float,
        pass_seed: int | None,
        pass_temp: float | None,
        pass_mode: Literal["icl_spk", "spk"] | None,
    ) -> _CandidateAttempt:
        candidate_path = candidates_dir / f"{segment.segment_id}-{variant}-attempt{attempt_num}.wav"
        start = time.monotonic()
        info = _synthesize_with_engine(
            engine,
            text=text,
            language=tgt_lang,
            destination=candidate_path,
            seed=pass_seed,
            temperature=pass_temp,
            mode=pass_mode,
        )
        elapsed = time.monotonic() - start
        samples, sr = _read_mono_wav(candidate_path)
        evaluation = evaluate_tts_chunk(
            samples,
            sr,
            voice_ref,
            expected_dur_s,
            speaker_floor=speaker_floor,
            speaker_floor_status=speaker_floor_status,
            verifier=verifier,
        )
        candidate = _CandidateAttempt(
            attempt=attempt_num,
            mode=mode,
            seed=seed,
            temperature=temperature,
            path=candidate_path,
            sr=sr,
            generation_seconds=elapsed,
            engine_info=info,
            evaluation=evaluation,
            score=score_qc_candidate(evaluation),
        )
        candidates.append(candidate)
        return candidate

    c1 = run_attempt(
        1,
        mode=initial_mode,
        seed=base_seed,
        temperature=base_temp,
        pass_seed=None,
        pass_temp=None,
        pass_mode=None if initial_mode == default_mode else initial_mode,
    )
    if c1.evaluation.passed:
        return _VariantOutcome(variant, text, c1, tuple(candidates), True, ())

    if qc_policy.max_retries >= 1:
        seed2 = (base_seed + qc_policy.seed_stride + segment_index + variant_offset) % (2**32)
        temp2 = max(
            qc_policy.attempt2_min_temp, round(base_temp - qc_policy.attempt2_temp_delta, 6)
        )
        c2 = run_attempt(
            2,
            mode=initial_mode,
            seed=seed2,
            temperature=temp2,
            pass_seed=seed2,
            pass_temp=temp2,
            pass_mode=None if initial_mode == default_mode else initial_mode,
        )
        if c2.evaluation.passed:
            return _VariantOutcome(variant, text, c2, tuple(candidates), True, ())
        latest = c2
    else:
        latest = c1

    persistent_voice_or_pitch_drift = (
        latest.evaluation.pitch_ok is not True or latest.evaluation.speaker_ok is False
    )
    if (
        qc_policy.max_retries >= 2
        and persistent_voice_or_pitch_drift
        and initial_mode != "spk"
        and qc_policy.allow_spk_fallback
        and _supports_spk_fallback(engine)
    ):
        seed3 = (base_seed + 2 * qc_policy.seed_stride + segment_index + variant_offset) % (2**32)
        temp3 = qc_policy.attempt3_temp
        c3 = run_attempt(
            3,
            mode="spk",
            seed=seed3,
            temperature=temp3,
            pass_seed=seed3,
            pass_temp=temp3,
            pass_mode="spk",
        )
        if c3.evaluation.passed:
            return _VariantOutcome(variant, text, c3, tuple(candidates), True, ())

    chosen = max(candidates, key=lambda c: (c.score, -c.attempt))
    warning: dict[str, JsonValue] = {
        "code": "qc_gate_fallback",
        "segment_id": segment.segment_id,
        "variant": variant,
        "attempts": len(candidates),
        "selected_attempt": chosen.attempt,
        "selected_mode": chosen.mode,
        "selected_score": chosen.score,
        "speaker_similarity": chosen.evaluation.speaker_similarity,
        "f0_relative_error": chosen.evaluation.f0_relative_error,
        "duration_ok": chosen.evaluation.duration_ok,
        "pitch_ok": chosen.evaluation.pitch_ok,
        "speaker_ok": chosen.evaluation.speaker_ok,
    }
    logger.warning(
        "QC gate fallback for segment %s (%s): %s",
        segment.segment_id,
        variant,
        json.dumps(warning, allow_nan=False),
    )
    warnings.append(warning)
    return _VariantOutcome(variant, text, chosen, tuple(candidates), False, tuple(warnings))


def validate_compact_texts(
    request: SynthesisRequest, compact_texts: Mapping[str, str] | None
) -> None:
    """Require every compact substitution to match the reviewed translation record."""
    if compact_texts is None:
        return
    approved = {item.segment_id: item.compact_text for item in request.translation.translations}
    for segment_id, text in compact_texts.items():
        if segment_id not in approved:
            raise ValueError(f"compact text contains unknown segment ID: {segment_id!r}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"compact text for {segment_id!r} must be a non-empty string")
        if approved[segment_id] is None or text != approved[segment_id]:
            raise ValueError(
                f"compact text for {segment_id!r} is not in the approved translation; "
                "review and approve a new request containing the exact compact text"
            )


def run_segments(
    request_dir: Path,
    output_dir: Path,
    engine: Engine,
    *,
    segment_ids: set[str] | None = None,
    expected_request_digest: str | None = None,
    selection_evidence: Contract | None = None,
    dump_raw_tts: bool = False,
    qc_policy: QCPolicy | None = None,
    compact_texts: Mapping[str, str] | None = None,
    verifier: SpeakerVerifier | None = None,
    active_speech_seconds: Mapping[str, float] | None = None,
    fit_checker: Callable[[Segment, Path, float, bool], FitStatus | str] | None = None,
) -> list[SegmentReceipt]:
    """Generate sequentially into a fresh attempt directory, retaining partial work.

    Engine construction/load is intentionally external. A receipt is published only
    after the generated file passes lossless PCM validation; no final result manifest
    is fabricated here. Exceptions propagate, leaving already published receipts intact.
    """
    request = validate_request_bundle(request_dir)
    if expected_request_digest is not None and digest(request) != expected_request_digest:
        raise ValueError("request changed after retry planning")
    requested_ids = {segment.segment_id for segment in request.segments.segments}
    if segment_ids is not None and (not segment_ids or not segment_ids <= requested_ids):
        raise ValueError("selected segments must be a nonempty subset of the request")
    validate_compact_texts(request, compact_texts)
    if canonical_bytes(engine.runtime_receipt()) != canonical_bytes(
        RuntimeReceipt.from_spec(request.runtime)
    ):
        raise ValueError("adapter runtime does not match approved request")
    qc_active = qc_policy is not None and qc_policy.enabled
    reference = request_dir / request.reference.audio.path
    reference_metrics = None
    ref_embedding = None
    voice_ref = VoiceReference()
    speaker_floor: float | None = None
    speaker_floor_status: SpeakerFloorStatus = "skipped"
    speaker_direction = ""
    if dump_raw_tts or qc_active:
        try:
            for package in ("numpy", "soundfile", "librosa"):
                importlib.import_module(package)
        except ImportError as exc:
            raise ValueError("raw TTS diagnostics require the optional voice dependencies") from exc
        from maya_dub.raw_tts_diagnostics import _measure

        reference_metrics = _measure(reference)
        if verifier is not None and (
            dump_raw_tts or (qc_active and qc_policy.speaker_similarity_mode != "skip")
        ):
            ref_samples, ref_sr = _read_mono_wav(reference)
            trimmed_ref = trim_silence(ref_samples, ref_sr)
            if len(trimmed_ref):
                embed_fn = getattr(verifier, "embedding", None)
                if callable(embed_fn):
                    ref_embedding = embed_fn(trimmed_ref, ref_sr)
        if qc_active:
            assert qc_policy is not None
            tgt_lang = request.translation.target_language
            if qc_policy.speaker_similarity_mode not in ("skip", "observe", "enforce"):
                raise ValueError("invalid speaker similarity mode")
            if qc_policy.speaker_similarity_mode == "enforce":
                resolved = resolve_speaker_floor(
                    request.source.source_language,
                    tgt_lang,
                    override=qc_policy.speaker_floor,
                    calibrated=qc_policy.calibrated_floors,
                )
                speaker_floor = resolved.value
                speaker_floor_status = resolved.status
                speaker_direction = resolved.direction
            else:
                if qc_policy.speaker_floor is not None or qc_policy.calibrated_floors is not None:
                    raise ValueError("speaker floors require speaker_similarity_mode='enforce'")
                speaker_direction = f"{request.source.source_language}->{tgt_lang}"
                if qc_policy.speaker_similarity_mode == "observe":
                    if verifier is None or ref_embedding is None:
                        raise ValueError(
                            "speaker observation requires a verifier and reference embedding"
                        )
                    speaker_floor_status = "uncalibrated"
            voice_ref = VoiceReference(
                f0_median_hz=reference_metrics["f0_median_hz"],
                embedding=(ref_embedding if qc_policy.speaker_similarity_mode != "skip" else None),
            )
        if validate_request_bundle(request_dir) != request:
            raise ValueError("request changed during reference diagnostics")

    output_dir.mkdir(parents=False, exist_ok=False)
    (output_dir / "generated").mkdir()
    (output_dir / "receipts").mkdir()
    if qc_active:
        (output_dir / "candidates").mkdir()
    if selection_evidence is not None:
        write_record_new(output_dir / "selection.json", selection_evidence)

    default_mode = request.runtime.inference_settings.get("mode", "icl_spk")
    if default_mode not in ("icl_spk", "spk"):
        default_mode = "icl_spk"
    if qc_active and hasattr(engine, "register_voice") and hasattr(engine, "generate_for_voice"):
        assert qc_policy is not None
        initial_mode: Literal["icl_spk", "spk"] = (
            "spk" if not qc_policy.ref_text_trusted else default_mode
        )
        engine.register_voice(
            "default",
            reference,
            request.reference.transcript,
            request.reference.language,
            mode=initial_mode,
            ref_f0_median_hz=voice_ref.f0_median_hz,
            ref_embedding=voice_ref.embedding,
            ref_text_trusted=qc_policy.ref_text_trusted,
        )
    else:
        engine.register_reference(
            reference, request.reference.transcript, request.reference.language
        )

    identity = conditioning_identity(request)
    translations = {item.segment_id: item.text for item in request.translation.translations}
    base_seed = request.runtime.seed
    base_temp = float(request.runtime.inference_settings.get("temperature", 0.85))
    receipts: list[SegmentReceipt] = []
    diagnostics: list[dict[str, Any]] = []
    qc_segments: list[dict[str, JsonValue]] = []
    all_warnings: list[dict[str, JsonValue]] = []
    previous_tempo: float | None = None

    for seg_index, segment in enumerate(request.segments.segments):
        if segment_ids is not None and segment.segment_id not in segment_ids:
            continue
        relative = f"generated/{segment.segment_id}.wav"
        qc_report_dict: dict[str, JsonValue] | None = None
        if qc_active:
            assert qc_policy is not None
            expected_dur = float(
                active_speech_seconds.get(segment.segment_id, segment.duration_seconds)
                if active_speech_seconds is not None
                else segment.duration_seconds
            )
            primary_outcome = _synthesize_variant_with_qc(
                engine=engine,
                segment=segment,
                segment_index=seg_index,
                variant="primary",
                text=translations[segment.segment_id],
                tgt_lang=request.translation.target_language,
                expected_dur_s=expected_dur,
                voice_ref=voice_ref,
                speaker_floor=speaker_floor,
                speaker_floor_status=speaker_floor_status,
                verifier=verifier,
                qc_policy=qc_policy,
                base_seed=base_seed,
                base_temp=base_temp,
                default_mode=default_mode,
                candidates_dir=output_dir / "candidates",
            )
            final_outcome = primary_outcome
            compact_outcome: _VariantOutcome | None = None
            segment_warnings = list(primary_outcome.warnings)
            compact_text = compact_texts.get(segment.segment_id) if compact_texts else None
            fit_status: FitStatus | None = None
            fit_plan = None
            if fit_checker is not None:
                fit_status = FitStatus(
                    fit_checker(
                        segment,
                        primary_outcome.chosen.path,
                        primary_outcome.chosen.evaluation.trimmed_duration_s,
                        False,
                    )
                )
            elif compact_text is not None:
                sr = primary_outcome.chosen.sr
                fit_plan = plan_asymmetric_fit(
                    audio_samples=max(
                        1, round(primary_outcome.chosen.evaluation.trimmed_duration_s * sr)
                    ),
                    slot_samples=max(1, round(segment.available_seconds * sr)),
                    previous_tempo=previous_tempo,
                    compact=False,
                )
                fit_status = fit_plan.status

            if fit_status is FitStatus.OVERFLOW_NEEDS_COMPACT and compact_text is not None:
                compact_outcome = _synthesize_variant_with_qc(
                    engine=engine,
                    segment=segment,
                    segment_index=seg_index,
                    variant="compact",
                    text=compact_text,
                    tgt_lang=request.translation.target_language,
                    expected_dur_s=expected_dur,
                    voice_ref=voice_ref,
                    speaker_floor=speaker_floor,
                    speaker_floor_status=speaker_floor_status,
                    verifier=verifier,
                    qc_policy=qc_policy,
                    base_seed=base_seed,
                    base_temp=base_temp,
                    default_mode=default_mode,
                    candidates_dir=output_dir / "candidates",
                )
                final_outcome = compact_outcome
                segment_warnings.extend(compact_outcome.warnings)
                if fit_checker is not None:
                    compact_fit = FitStatus(
                        fit_checker(
                            segment,
                            compact_outcome.chosen.path,
                            compact_outcome.chosen.evaluation.trimmed_duration_s,
                            True,
                        )
                    )
                else:
                    sr_c = compact_outcome.chosen.sr
                    compact_plan = plan_asymmetric_fit(
                        audio_samples=max(
                            1, round(compact_outcome.chosen.evaluation.trimmed_duration_s * sr_c)
                        ),
                        slot_samples=max(1, round(segment.available_seconds * sr_c)),
                        previous_tempo=previous_tempo,
                        compact=True,
                    )
                    compact_fit = compact_plan.status
                    if compact_plan.tempo is not None:
                        previous_tempo = compact_plan.tempo
                if compact_fit is FitStatus.INFEASIBLE:
                    overflow_warning: dict[str, JsonValue] = {
                        "code": "compact_overflow_infeasible",
                        "segment_id": segment.segment_id,
                        "trimmed_duration_s": compact_outcome.chosen.evaluation.trimmed_duration_s,
                        "slot_duration_s": segment.available_seconds,
                    }
                    logger.warning(
                        "Compact variant infeasible for segment %s: %s",
                        segment.segment_id,
                        json.dumps(overflow_warning, allow_nan=False),
                    )
                    segment_warnings.append(overflow_warning)
            elif fit_plan is not None and fit_plan.tempo is not None:
                previous_tempo = fit_plan.tempo

            shutil.copyfile(final_outcome.chosen.path, output_dir / relative)
            elapsed = sum(c.generation_seconds for c in primary_outcome.attempts) + (
                sum(c.generation_seconds for c in compact_outcome.attempts)
                if compact_outcome is not None
                else 0.0
            )
            info = final_outcome.chosen.engine_info
            if speaker_floor_status == "skipped":
                segment_warnings.append(
                    {
                        "code": "qc_speaker_similarity_skipped",
                        "segment_id": segment.segment_id,
                        "direction": speaker_direction,
                        "detail": "speaker identity was not verified; voice review required",
                    }
                )
            if (
                speaker_floor_status == "uncalibrated"
                and final_outcome.chosen.evaluation.speaker_similarity is not None
            ):
                uncalibrated_warning: dict[str, JsonValue] = {
                    "code": "qc_speaker_similarity_uncalibrated",
                    "segment_id": segment.segment_id,
                    "direction": speaker_direction,
                    "speaker_similarity": final_outcome.chosen.evaluation.speaker_similarity,
                    "detail": (
                        "no direction-scoped calibration exists; similarity is recorded "
                        "for review and is neither a pass nor a failure"
                    ),
                }
                segment_warnings.append(uncalibrated_warning)
                logger.warning(
                    "Speaker similarity is uncalibrated for %s (%s): %s",
                    segment.segment_id,
                    speaker_direction,
                    json.dumps(uncalibrated_warning, allow_nan=False),
                )
            all_warnings.extend(segment_warnings)
            qc_report_dict = {
                "segment_id": segment.segment_id,
                "selected_variant": final_outcome.variant,
                "selected_text": final_outcome.text,
                "selected_text_sha256": hashlib.sha256(
                    final_outcome.text.encode("utf-8")
                ).hexdigest(),
                "compact_fallback_triggered": compact_outcome is not None,
                "passed_qc": final_outcome.passed_qc,
                "speaker_floor": speaker_floor,
                "speaker_floor_status": speaker_floor_status,
                "speaker_direction": speaker_direction,
                "selected_attempt": _attempt_to_dict(final_outcome.chosen),
                "primary_attempts": [_attempt_to_dict(c) for c in primary_outcome.attempts],
                "compact_attempts": (
                    [_attempt_to_dict(c) for c in compact_outcome.attempts]
                    if compact_outcome is not None
                    else []
                ),
                "warnings": segment_warnings,
            }
            qc_segments.append(qc_report_dict)
        else:
            start = time.monotonic()
            info = engine.generate(
                translations[segment.segment_id],
                request.translation.target_language,
                output_dir / relative,
            )
            elapsed = time.monotonic() - start

        audio = describe_audio(output_dir, relative)
        receipt = SegmentReceipt(
            request_digest=digest(request),
            conditioning_identity=identity,
            segment_id=segment.segment_id,
            audio=audio,
            generation_seconds=elapsed,
            engine_info=info,
            qc_report=qc_report_dict,
        )
        write_record_new(output_dir / "receipts" / f"{segment.segment_id}.json", receipt)
        receipts.append(receipt)
        if dump_raw_tts:
            measured = _measure(output_dir / relative)
            if describe_audio(output_dir, relative) != audio:
                raise ValueError("generated WAV changed during diagnostics")
            seg_similarity: float | None = None
            if verifier is not None and ref_embedding is not None:
                seg_samples, seg_sr = _read_mono_wav(output_dir / relative)
                trimmed_seg = trim_silence(seg_samples, seg_sr)
                if len(trimmed_seg):
                    seg_similarity = float(verifier.similarity(trimmed_seg, seg_sr, ref_embedding))
            diagnostics.append(
                {
                    "segment_id": segment.segment_id,
                    "src_lang": request.translation.source_language,
                    "tgt_lang": request.translation.target_language,
                    "slot_duration_s": segment.available_seconds,
                    "raw_tts_path": relative,
                    "raw_tts_sha256": audio.sha256,
                    "raw_tts_duration_s": audio.duration_seconds,
                    "active_speech_s": None,
                    "trimmed_tts_duration_s": measured["trimmed_duration_s"],
                    "applied_tempo": 1.0,
                    "ref_f0_median_hz": reference_metrics["f0_median_hz"],
                    "tts_f0_median_hz": measured["f0_median_hz"],
                    "ecapa_cos_sim": seg_similarity,
                }
            )
    if qc_active:
        assert qc_policy is not None
        (output_dir / "qc_report.json").write_text(
            json.dumps(
                {
                    "request_digest": digest(request),
                    "target_language": request.translation.target_language,
                    "speaker_direction": speaker_direction,
                    "speaker_floor": speaker_floor,
                    "speaker_floor_status": speaker_floor_status,
                    "ref_f0_median_hz": voice_ref.f0_median_hz,
                    "ref_text_trusted": qc_policy.ref_text_trusted,
                    "segments": qc_segments,
                    "warnings": all_warnings,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    if dump_raw_tts:
        # These are the original validated generation WAVs, not transformed copies.
        # Unknown measurements must not be represented as passing measurements.
        (output_dir / "raw_tts_report.json").write_text(
            json.dumps(
                {
                    "request_digest": digest(request),
                    "method": "YIN, RMS and autocorrelation pitch heuristic; 30 ms silence trim",
                    "limitations": (
                        "Full-clip F0 does not rule out localized pitch drift; "
                        + (
                            "source VAD was not measured."
                            if verifier is not None
                            else "speaker similarity and source VAD were not measured."
                        )
                    ),
                    "segments": diagnostics,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    return receipts


def run_segments_with_qc(
    request_dir: Path,
    output_dir: Path,
    engine: Engine,
    *,
    qc_policy: QCPolicy | None = None,
    compact_texts: Mapping[str, str] | None = None,
    verifier: SpeakerVerifier | None = None,
    active_speech_seconds: Mapping[str, float] | None = None,
    fit_checker: Callable[[Segment, Path, float, bool], FitStatus | str] | None = None,
    segment_ids: set[str] | None = None,
    expected_request_digest: str | None = None,
    selection_evidence: Contract | None = None,
    dump_raw_tts: bool = False,
) -> list[SegmentReceipt]:
    """Run synthesis with the opt-in post-TTS QC retry loop and compact fallback."""
    return run_segments(
        request_dir,
        output_dir,
        engine,
        segment_ids=segment_ids,
        expected_request_digest=expected_request_digest,
        selection_evidence=selection_evidence,
        dump_raw_tts=dump_raw_tts,
        qc_policy=qc_policy if qc_policy is not None else QCPolicy(),
        compact_texts=compact_texts,
        verifier=verifier,
        active_speech_seconds=active_speech_seconds,
        fit_checker=fit_checker,
    )


BackendName = Literal["cuda", "mlx"]


def select_synthesis_engine(
    backend: BackendName,
    runtime: RuntimeReceipt,
    *,
    config: AppConfig | None = None,
    target_language: str | None = None,
    mlx_loader: Callable[[], Any] | None = None,
    cuda_engine_factory: Callable[[RuntimeReceipt], Engine] | None = None,
    capabilities: BackendCapabilities | None = None,
) -> Engine:
    """Construct an explicit ``cuda`` or ``mlx`` synthesis engine after capability checks."""
    if backend not in ("cuda", "mlx"):
        raise ValueError(f"unsupported synthesis backend: {backend!r}")
    resolved = capabilities or inspect_backend_capabilities(
        backend,
        config=config,
        cuda_available=True if cuda_engine_factory is not None else None,
    )
    if target_language is not None:
        resolved.require_reference_clone(target_language)
    elif not resolved.available or not resolved.reference_cloning:
        raise ValueError(resolved.reason or f"{backend} synthesis backend is unavailable")

    if backend == "mlx":
        backbone_bits = config.mlx.backbone_bits if config is not None else 8
        tts = MlxTts(backbone_bits=backbone_bits, loader=mlx_loader)
        return MlxEngineAdapter(tts, runtime)

    if cuda_engine_factory is None:
        raise RuntimeError(
            "CUDA synthesis requires an initialized MayaStreamAdapter via cuda_worker"
        )
    return cuda_engine_factory(runtime)


def run_backend_synthesis(
    request_dir: Path,
    output_dir: Path,
    backend: BackendName,
    *,
    config: AppConfig | None = None,
    mlx_loader: Callable[[], Any] | None = None,
    cuda_engine_factory: Callable[[RuntimeReceipt], Engine] | None = None,
    capabilities: BackendCapabilities | None = None,
    dump_raw_tts: bool = False,
    qc_policy: QCPolicy | None = None,
    compact_texts: Mapping[str, str] | None = None,
    verifier: SpeakerVerifier | None = None,
) -> list[SegmentReceipt]:
    """Validate a request bundle, select an explicit backend engine, and run synthesis."""
    request = validate_request_bundle(request_dir)
    engine = select_synthesis_engine(
        backend,
        RuntimeReceipt.from_spec(request.runtime),
        config=config,
        target_language=request.translation.target_language,
        mlx_loader=mlx_loader,
        cuda_engine_factory=cuda_engine_factory,
        capabilities=capabilities,
    )
    return run_segments(
        request_dir,
        output_dir,
        engine,
        dump_raw_tts=dump_raw_tts,
        qc_policy=qc_policy,
        compact_texts=compact_texts,
        verifier=verifier,
    )
