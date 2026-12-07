"""One-entry local dubbing preview, with explicit model and review boundaries.

This path creates a review-required preview, not an approved synthesis bundle.
Model loading is lazy; importing this module never starts inference or networking.
"""

from __future__ import annotations

import array
import gc
import importlib.util
import json
import math
import os
import shutil
import subprocess
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from maya_dub.config import AppConfig, LocalAsrConfig
from maya_dub.contracts import Interval
from maya_dub.timing_rewrite import LLMRateLimitError


@dataclass
class GroqCallBudget:
    """Per-run cap on Groq calls, with a reserve owned by measured retries.

    Translation polish and v3 rewrites share the non-reserve pool; the reserve
    is only reachable by retries so a polished translation cannot starve a
    measured fit repair.
    """

    total: int = 0
    polish_share: float = 0.4
    retry_reserve: int = 8
    spent: dict[str, int] = field(default_factory=lambda: {"polish": 0, "rewrite": 0, "retry": 0})

    def __post_init__(self) -> None:
        if self.total < 0:
            raise ValueError("Groq budget total must be non-negative")
        if not 0.0 <= self.polish_share <= 1.0:
            raise ValueError("Groq polish share must be between 0 and 1")
        if self.retry_reserve < 0:
            raise ValueError("Groq retry reserve must be non-negative")

    @property
    def limited(self) -> bool:
        return self.total > 0

    @property
    def non_reserve(self) -> int:
        return max(0, self.total - self.retry_reserve) if self.limited else 0

    @property
    def polish_cap(self) -> int:
        return math.floor(self.polish_share * self.non_reserve)

    @property
    def rewrite_cap(self) -> int:
        return self.non_reserve - self.polish_cap

    @property
    def total_spent(self) -> int:
        return sum(self.spent.values())

    def allows(self, stage: str) -> bool:
        if stage not in self.spent:
            raise ValueError(f"unknown Groq budget stage: {stage}")
        if not self.limited:
            return True
        if stage == "polish":
            return self.spent["polish"] < self.polish_cap and self.total_spent < self.non_reserve
        if stage == "rewrite":
            return self.spent["rewrite"] < self.rewrite_cap and self.total_spent < self.non_reserve
        return self.total_spent < self.total

    def spend(self, stage: str) -> None:
        if stage not in self.spent:
            raise ValueError(f"unknown Groq budget stage: {stage}")
        self.spent[stage] += 1

    def summary(self) -> str:
        if not self.limited:
            return "Groq call budget: unlimited."
        retries = min(self.retry_reserve, self.total)
        return (
            f"Groq call budget {self.total}: "
            f"polish {self.spent['polish']}/{self.polish_cap}, "
            f"rewrites {self.spent['rewrite']}/{self.rewrite_cap}, "
            f"retries {self.spent['retry']}/{retries} "
            "(reserve protects measured retries)."
        )


class _BudgetedEditor:
    """Translation editor that refuses calls once the polish share is spent."""

    def __init__(self, editor: Any, budget: GroqCallBudget) -> None:
        self._editor = editor
        self._budget = budget

    def method(self) -> str:
        return self._editor.method()

    def _check(self) -> None:
        if not self._budget.allows("polish"):
            raise LLMRateLimitError("local Groq budget for translation polish is spent")

    def polish(self, targets: list[Any]) -> dict[str, str]:
        self._check()
        proposals = self._editor.polish(targets)
        self._budget.spend("polish")
        return proposals

    def shorten(self, target: Any) -> str:
        self._check()
        text = self._editor.shorten(target)
        self._budget.spend("polish")
        return text

    def lengthen(self, target: Any) -> str:
        self._check()
        text = self._editor.lengthen(target)
        self._budget.spend("polish")
        return text


@dataclass(frozen=True)
class LocalPipelineOptions:
    """Inputs, model paths, authorizations, and settings for one local attempt."""

    video: Path
    output: Path
    source_language: str
    target_language: str
    asr_model: Path
    asr_revision: str
    asr_fallback: Path
    asr_fallback_revision: str
    english_asr: LocalAsrConfig | None = None
    indic_to_english_model: Path | None = None
    indic_to_english_revision: str | None = None
    english_to_indic_model: Path | None = None
    english_to_indic_revision: str | None = None
    translation_python: Path | None = None
    mimi_dir: Path | None = None
    voice_encoder_dir: Path | None = None
    maya_model_dir: Path | None = None
    keep_background: bool = True
    execute_metal: bool = False
    allow_groq: bool = False
    groq_budget: int = 0
    groq_retry_reserve: int = 8
    groq_polish_share: float = 0.4
    groq_polish: Literal["all", "off"] = "all"
    # "source_matched" is the accepted Hindi cleaner default (source-matched
    # loudness, conservative denoising). "continuity" is the older +6 dB
    # ambient / -28 dB source / -16 LUFS profile used by earlier previews and
    # by the 6 December timing comparison.
    mix_profile: Literal["continuity", "source_matched"] = "source_matched"
    reference_denoise: bool = True
    reference_method: Literal["speech_clean", "afftdn"] = "speech_clean"
    reference_mode: Literal["auto", "icl_spk", "spk"] = "auto"
    prosody_merge: bool = True
    background_mode: Literal["legacy", "residual"] = "residual"


@dataclass
class PipelineContext:
    """Carry one attempt's settings, stage outputs, and review warnings."""

    options: LocalPipelineOptions
    config: AppConfig
    data: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


STAGES = ("preprocess", "asr", "translation", "v3_rewrite", "synthesis", "measured_fit", "master")
_MODEL_ENV_LOCK = threading.Lock()

# Review-preview pause policy. The previous 0.45 s per-pause cap truncated most
# source pauses (median 0.45 s, p90 1.30 s) and left audible holes in the dub.
# 1.5 s covers the p90 while still refusing multi-second source silence; the
# item is labelled for listening review, not treated as verified silence.
MAX_PROJECTED_PAUSE_S = 1.5


# Raised once when Groq refuses a rewrite. The flag is sticky for the attempt so
# later passages do not spend the remaining quota on another rejected call.
V3_RATE_LIMIT_WARNING = (
    "Groq rate limit: later v3 rewrites were skipped; existing translation-stage "
    "candidates were used and require review."
)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fit_score(duration_seconds: float, slot_seconds: float, max_speed: float) -> tuple[int, float]:
    """Rank a candidate take for its slot; the lowest score is the best fit.

    Within-policy takes (at most ``max_speed * slot``) are preferred and ranked
    by closeness to the slot, so a slight overflow that only needs 1.05x beats a
    much shorter take that would be slowed to the floor and leave a large
    underfill. Takes beyond policy rank worse and are compared shortest-first so
    the required tempo stays as small as possible.
    """
    if not slot_seconds > 0:
        raise ValueError("slot must be positive")
    if duration_seconds <= max_speed * slot_seconds:
        return (0, abs(duration_seconds - slot_seconds))
    return (1, duration_seconds)


def _predicted_needs_rewrite(
    predicted_seconds: float | None,
    slot_seconds: float,
    rewrite: Any,
    flagged: bool = False,
) -> bool:
    """Whether the planning estimate already asks for a v3 rewrite."""
    return (
        predicted_seconds is None
        or predicted_seconds < rewrite.min_speed * slot_seconds
        or predicted_seconds > rewrite.max_speed * slot_seconds
        or flagged
    )


def _rewrite_priority(translation: Any, slot_seconds: float) -> float:
    """Predicted speed for a passage; higher means it needs shortening sooner."""
    speed = getattr(translation, "predicted_speed", None)
    if speed is None:
        predicted = getattr(translation, "predicted_seconds", None)
        speed = predicted / slot_seconds if predicted is not None and slot_seconds > 0 else 0.0
    return float(speed)


def _ordered_rewrite_records(
    records: dict[str, dict[str, Any]], segments: list[Any]
) -> list[dict[str, Any]]:
    """Emit one record per passage in source order, independent of fetch order."""
    return [records[item.segment_id] for item in segments if item.segment_id in records]


def _status(ctx: PipelineContext, state: str, stage: str | None, error: str | None = None) -> None:
    warnings = list(ctx.warnings)
    budget = ctx.data.get("groq_budget")
    if isinstance(budget, GroqCallBudget) and budget.limited:
        # Computed at write time so the receipt reflects calls spent by every stage.
        warnings.append(budget.summary())
    value = {
        "status": state,
        "stage": stage,
        "review_required": True,
        "human_approved": False,
        "job": str(ctx.data["job"]) if "job" in ctx.data else None,
        "video": str(ctx.data["video"]) if "video" in ctx.data else None,
        "warnings": warnings,
        "error": error,
    }
    temp = ctx.options.output / "status.tmp"
    _write_json(temp, value)
    temp.replace(ctx.options.output / "status.json")


def run_local_pipeline(
    options: LocalPipelineOptions,
    config: AppConfig,
    *,
    services: Any | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Run a new, unapproved local preview; failures leave inspectable evidence.

    The caller must explicitly authorize Metal. Groq editing is an opt-in.
    Results from this entry point always require review.
    """
    from maya_dub.languages import require_local_asr_source, supports_synthesis

    if not options.execute_metal:
        raise ValueError("local synthesis requires explicit --execute-metal authorization")
    if options.source_language != "auto":
        require_local_asr_source(options.source_language)
    if not supports_synthesis(options.target_language):
        raise ValueError("unsupported source or target language")
    if options.source_language == options.target_language:
        raise ValueError("source and target languages must differ")
    budget = GroqCallBudget(
        total=options.groq_budget,
        polish_share=options.groq_polish_share,
        retry_reserve=options.groq_retry_reserve,
    )
    if options.video.is_symlink() or not options.video.is_file():
        raise ValueError("source video must be an existing regular file")
    if options.output.exists() or options.output.is_symlink():
        raise FileExistsError("pipeline output already exists; choose a new attempt directory")
    for path in (options.asr_model, options.asr_fallback):
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"model directory is missing or unsafe: {path}")
    for path in (options.mimi_dir, options.voice_encoder_dir, options.maya_model_dir):
        if path is not None and not path.is_dir():
            raise ValueError(f"Maya component directory is missing: {path}")
    for language, path, revision in (
        (
            options.source_language,
            options.indic_to_english_model,
            options.indic_to_english_revision,
        ),
        (
            options.target_language,
            options.english_to_indic_model,
            options.english_to_indic_revision,
        ),
    ):
        if language not in {"en", "auto"} and (path is None or not path.is_dir() or not revision):
            raise ValueError("local IndicTrans2 model directory and revision are required")
    model_roots = (
        options.asr_model,
        options.asr_fallback,
        options.indic_to_english_model,
        options.english_to_indic_model,
        options.maya_model_dir,
    )
    if options.english_asr is not None:
        model_roots += (options.english_asr.asr_model, options.english_asr.asr_fallback)
    if any(
        path is not None and options.output.resolve().is_relative_to(path.resolve())
        for path in model_roots
    ):
        raise ValueError("pipeline output must be outside all model directories")
    if services is None:
        modules = [
            "torch",
            "torchaudio",
            "silero_vad",
            "onnxruntime",
            "maya2_mlx",
            "librosa",
            "PIL",
        ]
        if options.translation_python is None:
            modules.extend(["transformers", "IndicTransToolkit"])
        elif not options.translation_python.is_file() or not os.access(
            options.translation_python, os.X_OK
        ):
            raise ValueError("translation Python interpreter is missing or not executable")
        else:
            check = subprocess.run(
                [
                    str(options.translation_python.absolute()),
                    "-c",
                    "import importlib.util,sys; "
                    "sys.exit(any(importlib.util.find_spec(x) is None for x in "
                    "('maya_dub','transformers','IndicTransToolkit')))",
                ],
                capture_output=True,
                timeout=15,
                check=False,
            )
            if check.returncode:
                raise ValueError(
                    "translation Python is missing pipeline or IndicTrans2 dependencies"
                )
        if options.keep_background:
            modules.append("demucs")
        missing = [module for module in modules if importlib.util.find_spec(module) is None]
        if missing:
            raise ValueError("local runtime dependencies are missing: " + ", ".join(missing))
        for binary in (config.ffmpeg, config.ffprobe):
            if shutil.which(binary) is None:
                raise ValueError(f"required media tool is unavailable: {binary}")
    options.output.mkdir(parents=True, exist_ok=False)
    ctx = PipelineContext(options, config)
    key = os.environ.get(config.rewrite.api_key_env, "")
    if options.allow_groq and key and not any(char.isspace() for char in key):
        ctx.data["groq_budget"] = budget
    elif options.allow_groq:
        from dataclasses import replace

        ctx.options = replace(options, allow_groq=False)
        ctx.warnings.append("Groq key unavailable. Continuing with local translation.")
    impl = services or LocalPipelineServices()
    try:
        for stage in STAGES:
            if stage == "asr" and ctx.data.get("source_cache_hit"):
                continue
            if stage == "v3_rewrite" and not ctx.options.allow_groq:
                continue
            _status(ctx, "running", stage)
            if progress:
                progress(stage)
            getattr(impl, stage)(ctx)
        video = ctx.data.get("video")
        if not isinstance(video, Path) or not video.is_file():
            raise ValueError("master stage did not produce the review video")
        _status(ctx, "review_required", None)
        return video
    except BaseException as error:
        _status(ctx, "failed", stage, f"{type(error).__name__}: {error}")
        raise


def _speech_windows(
    intervals: list[tuple[float, float]],
    *,
    maximum: float = 9.0,
    split_audio: Path | None = None,
) -> list[Interval]:
    """Group VAD islands without silently cutting an uninterrupted island."""
    if not intervals:
        raise ValueError("no speech detected")
    if split_audio is not None:
        with wave.open(str(split_audio), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth()) != (1, 2):
                raise ValueError("ASR split audio must be mono PCM16")
            sample_rate = stream.getframerate()
            pcm = array.array("h")
            pcm.frombytes(stream.readframes(stream.getnframes()))
        split_intervals = []
        for start, end in intervals:
            while end - start > maximum:
                lo = round((start + maximum - 2.0) * sample_rate)
                hi = round((start + maximum - 0.10) * sample_rate)
                width = max(1, round(0.08 * sample_rate))
                step = max(1, round(0.04 * sample_rate))
                candidates = range(lo, min(hi, len(pcm) - width) + 1, step)
                best = min(candidates, key=lambda pos: sum(v * v for v in pcm[pos : pos + width]))
                cut = (best + width // 2) / sample_rate
                split_intervals.append((start, cut))
                start = cut
            split_intervals.append((start, end))
        intervals = split_intervals
    windows: list[Interval] = []
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start < end or next_end <= next_start:
            raise ValueError("speech activity must be ordered and non-overlapping")
        if next_end - start <= maximum:
            end = next_end
        else:
            if end - start > maximum:
                raise ValueError("a speech interval is too long to split safely; review required")
            windows.append(Interval(start_seconds=start, end_seconds=end))
            start, end = next_start, next_end
    if end - start > maximum:
        raise ValueError("a speech interval is too long to split safely; review required")
    windows.append(Interval(start_seconds=start, end_seconds=end))
    return windows


def _project_audio_pauses(
    ctx: PipelineContext, segment: Any, text: str, audio: Any
) -> tuple[Any, dict]:
    """Add source-supported pause time at existing synthesized silences only."""
    import re

    from maya_dub.bundles.io import describe_audio
    from maya_dub.underfill_fit import (
        VadSpan,
        detect_internal_vad_pauses,
        pad_cue,
        project_internal_pauses,
    )

    activity = ctx.data.get("activity")
    decision: dict[str, Any] = {"applied": False, "reason": "no source activity"}
    if activity is None:
        return audio, decision
    spans = [
        VadSpan(
            start_seconds=max(x.start, segment.start_seconds),
            end_seconds=min(x.end, segment.end_seconds),
            speaker_id="single-speaker",
        )
        for x in activity.intervals
        if x.start < segment.end_seconds and x.end > segment.start_seconds
    ]
    pauses = detect_internal_vad_pauses(spans)
    projected = project_internal_pauses(text, pauses, max_tag_pause_s=MAX_PROJECTED_PAUSE_S)
    requested = (
        sum(float(x) for x in re.findall(r"\[pause (\d+(?:\.\d+)?)s\]", projected))
        if projected != text
        else 0.0
    )
    reason = "no projectable clause pause"
    fallback = False
    if requested <= 0 and pauses:
        # The target text may have no interior clause punctuation, but the
        # synthesized take can still contain a safe internal silence. Use the
        # measured source pause budget, bounded by the same review cap, and let
        # pad_cue refuse if the take has no internal silence at all.
        budget = min(
            MAX_PROJECTED_PAUSE_S,
            sum(min(MAX_PROJECTED_PAUSE_S, pause) for pause in pauses if pause >= 0.30),
        )
        if budget > 0:
            requested = round(budget, 3)
            fallback = True
            reason = "source pause budget inserted at synthesized internal silence"
    decision.update(
        source_pauses_seconds=pauses,
        projected_text=projected,
        requested_seconds=requested,
        reason=reason,
        fallback=fallback,
    )
    slot = segment.slot_end_seconds - segment.start_seconds
    extra = min(requested, max(0.0, slot - audio.duration_seconds))
    if extra <= 0:
        return audio, decision
    raw = ctx.options.output / "generated"
    with wave.open(str(raw / audio.path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 24000):
            raise ValueError("pause projection requires 24 kHz mono PCM16")
        pcm = array.array("h")
        pcm.frombytes(source.readframes(source.getnframes()))
    try:
        padded, insertions = pad_cue(pcm, 24000, len(pcm) / 24000 + extra)
    except ValueError as error:
        decision["reason"] = str(error)
        return audio, decision
    path = raw / f"{segment.segment_id}-pauses.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(padded.tobytes())
    decision.update(
        applied=True, reason="inserted at synthesized internal silence", insertions=insertions
    )
    return describe_audio(raw, path.name), decision


def _merge_speech_intervals(
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge ordered-or-not intervals into a sorted, non-overlapping union."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _pause_gate_intervals(
    source_speech: list[tuple[float, float]],
    placements: list[dict[str, Any]],
    *,
    sample_count: int,
    sample_rate: int,
    fade_ms: float,
) -> list[tuple[float, float]]:
    """Protect dubbed passages, including the gate's lookahead and release fades."""
    fade_samples = max(1, round(sample_rate * fade_ms / 1000))
    duration = sample_count / sample_rate
    intervals = [
        (max(0.0, start), min(duration, end))
        for start, end in source_speech
        if min(duration, end) > max(0.0, start)
    ]
    intervals.extend(
        (
            max(0, row["start_sample"] - fade_samples) / sample_rate,
            min(sample_count, row["end_sample"] + fade_samples) / sample_rate,
        )
        for row in placements
        if row["end_sample"] > row["start_sample"]
    )
    return _merge_speech_intervals(intervals)


def _caption_mux_command(
    *,
    ffmpeg: str,
    picture: Path,
    audio: Path,
    caption_images: Path | None,
    target_srt: Path,
    source_srt: Path,
    video: Path,
    target_language: str,
    source_language: str,
) -> list[str]:
    """Build the final mux; captions and SRT tracks are optional."""
    subtitle_languages = {
        "en": "eng",
        "ta": "tam",
        "hi": "hin",
        "bn": "ben",
        "te": "tel",
        "ml": "mal",
        "kn": "kan",
        "gu": "guj",
        "mr": "mar",
        "pa": "pan",
        "or": "ori",
        "as": "asm",
    }
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-i",
        str(picture),
        "-i",
        str(audio),
    ]
    if caption_images is not None:
        command += ["-f", "concat", "-safe", "0", "-i", str(caption_images)]
    subtitles = target_srt.is_file() and source_srt.is_file()
    if subtitles:
        command += ["-i", str(target_srt), "-i", str(source_srt)]
    if caption_images is not None:
        command += [
            "-filter_complex",
            "[0:v:0][2:v:0]overlay=0:0:format=auto:eof_action=pass[v]",
            "-map",
            "[v]",
        ]
    else:
        command += ["-map", "0:v:0"]
    command += ["-map", "1:a:0"]
    if subtitles:
        base = 3 if caption_images is not None else 2
        command += ["-map", f"{base}:s:0", "-map", f"{base + 1}:s:0"]
    command += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
    ]
    if subtitles:
        command += [
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            f"language={subtitle_languages.get(target_language, 'und')}",
            "-metadata:s:s:1",
            f"language={subtitle_languages.get(source_language, 'und')}",
            "-disposition:s:0",
            "0",
            "-disposition:s:1",
            "0",
        ]
    command.append(str(video))
    return command


class LocalPipelineServices:
    """Real local services for the one-entry review-preview pipeline."""

    def preprocess(self, ctx: PipelineContext) -> None:
        """Resolve the source language, restore its cache, or ingest fresh audio."""
        from dataclasses import replace
        from importlib.metadata import PackageNotFoundError

        from maya_dub.languages import require_local_asr_source
        from maya_dub.media import ingest_video, inspect_media
        from maya_dub.source_cache import (
            cache_identity,
            file_hash,
            language_cache_identity,
            load_cached_language,
            prepared_cache_identity,
            quarantine_invalid_cache,
            restore_prepared_source,
            restore_source_cache,
            seed_from_previous_attempt,
            store_cached_language,
            store_prepared_source,
        )
        from maya_dub.speech_activity import prepare_derived_vad_audio

        video_hash = file_hash(ctx.options.video)
        language_key = None
        evidence = None
        media_metadata = None
        if ctx.options.source_language == "auto":
            from maya_dub.asr_worker import detect_source_language

            try:
                language_key = language_cache_identity(ctx.options, ctx.config, video_hash)
                evidence = load_cached_language(ctx.options.output, video_hash, language_key)
            except (OSError, ValueError, PackageNotFoundError):
                pass
            if evidence is None:
                media_metadata, _ = inspect_media(ctx.options.video, ctx.config)
                duration = min(
                    media_metadata.duration_seconds, media_metadata.audio_duration_seconds
                )
                language, probes = detect_source_language(
                    ctx.options.video, duration, ctx.options.asr_model, ctx.config.ffmpeg
                )
                if file_hash(ctx.options.video) != video_hash:
                    raise ValueError("source video changed during language detection")
                evidence = {
                    "language": language,
                    "probes": probes,
                    "review_required": True,
                }
            else:
                language = evidence["language"]
                ctx.warnings.append("Verified saved source-language detection reused.")
                language_key = None  # No new detection evidence to publish.
            _write_json(ctx.options.output / "source-language-detection.json", evidence)
            require_local_asr_source(language, detected=True)
            if language == ctx.options.target_language:
                raise ValueError(
                    f"Detected source language {language!r} matches the target; "
                    "choose a different target or set the source manually."
                )
            if language == "en":
                english = ctx.options.english_asr
                if english is None:
                    raise ValueError(
                        "English was detected. Configure the local English ASR model paths "
                        "before retrying automatic detection."
                    )
                english.validate_directories()
                ctx.options = replace(ctx.options, source_language=language, **english.model_dump())
            else:
                model = ctx.options.indic_to_english_model
                if model is None or not model.is_dir() or not ctx.options.indic_to_english_revision:
                    raise ValueError("local IndicTrans2 model directory and revision are required")
                ctx.options = replace(ctx.options, source_language=language)
            ctx.warnings.append(
                f"Source language detected as {language}; verify it in the transcript."
            )

        def save_language_detection() -> None:
            if language_key is not None and evidence is not None:
                try:
                    store_cached_language(ctx.options.output, video_hash, language_key, evidence)
                except (OSError, ValueError) as error:
                    ctx.warnings.append(f"Unable to cache source-language detection ({error}).")

        prepared_key = None
        try:
            prepared_key = prepared_cache_identity(ctx.options, ctx.config, video_hash)
        except (OSError, ValueError) as error:
            ctx.warnings.append(f"Prepared source cache unavailable ({error}); preparing media.")

        def save_prepared_media(*, replace_existing: bool = False) -> None:
            if prepared_key is not None:
                try:
                    store_prepared_source(
                        ctx, video_hash, prepared_key, replace_existing=replace_existing
                    )
                except (OSError, ValueError) as error:
                    ctx.warnings.append(f"Unable to cache source preparation ({error}).")

        try:
            _, key = cache_identity(ctx.options, ctx.config, video_hash=video_hash)
            ctx.data.update(source_cache_video_hash=video_hash, source_cache_key=key)
            cache_hit = restore_source_cache(ctx, video_hash, key)
            if not cache_hit:
                quarantine_invalid_cache(ctx, video_hash, key)
                cache_hit = seed_from_previous_attempt(ctx, video_hash, key)
            if cache_hit:
                save_prepared_media()
                save_language_detection()
                ctx.warnings.append(
                    "Single speaker is assumed, not detected; source timing needs review."
                )
                return
        except (OSError, ValueError) as error:
            ctx.warnings.append(f"Source transcript cache unavailable ({error}); running ASR.")

        if prepared_key is not None and restore_prepared_source(ctx, video_hash, prepared_key):
            save_language_detection()
            ctx.warnings.append(
                "Single speaker is assumed, not detected; source timing needs review."
            )
            return

        if media_metadata is None:
            media_metadata, _ = inspect_media(ctx.options.video, ctx.config)
        end = min(media_metadata.duration_seconds, media_metadata.audio_duration_seconds)
        job, ingest = ingest_video(
            ctx.options.video,
            ctx.config,
            language=ctx.options.source_language,
            speaker_count=1,
            excerpt=Interval(start_seconds=0, end_seconds=end),
            allow_unevaluated=True,
        )
        derived_root = ctx.options.output / "derived-audio"
        derived = prepare_derived_vad_audio(job, derived_root, ffmpeg=ctx.config.ffmpeg)
        ctx.data.update(job=job, ingest=ingest, derived_root=derived_root, derived=derived)
        if ingest.source.source_sha256 != video_hash or file_hash(ctx.options.video) != video_hash:
            raise ValueError("source video changed during preparation")
        save_prepared_media(replace_existing=True)
        save_language_detection()
        ctx.warnings.append("Single speaker is assumed, not detected; source timing needs review.")

    def asr(self, ctx: PipelineContext) -> None:
        """Detect voiced windows, transcribe them, and save draft segmentation."""
        if ctx.data.get("source_cache_hit"):
            return
        from silero_vad import get_speech_timestamps, load_silero_vad

        from maya_dub.asr_worker import run_worker
        from maya_dub.bundles.io import read_record, write_record_new
        from maya_dub.draft_workflow import segment_asr_draft
        from maya_dub.speech_activity import make_silero_detector, measure_speech_activity
        from maya_dub.transcription import ASRDraft

        root = ctx.options.output
        audio = ctx.data["derived_root"] / ctx.data["derived"].output.path
        detector = make_silero_detector(load_silero_vad(onnx=True), get_speech_timestamps)
        activity = measure_speech_activity(
            audio, original_start_seconds=0, model_identity="silero-vad-local", detector=detector
        )
        windows = _speech_windows([(x.start, x.end) for x in activity.intervals], split_audio=audio)
        if any(x.end - x.start > 9.0 for x in activity.intervals):
            ctx.warnings.append(
                "Long speech was split at low-energy points; word boundaries require review."
            )
        windows_path = root / "asr-windows.json"
        _write_json(windows_path, [item.model_dump(mode="json") for item in windows])
        _write_json(
            root / "vad.json",
            {
                "audio_sha256": activity.audio_sha256,
                "sample_rate": activity.sample_rate,
                "sample_count": activity.sample_count,
                "intervals": [{"start": x.start, "end": x.end} for x in activity.intervals],
                "model_identity": activity.model_identity,
            },
        )
        receipt = run_worker(
            job=ctx.data["job"],
            windows_file=windows_path,
            output=root / "asr",
            primary_dir=ctx.options.asr_model,
            primary_revision=ctx.options.asr_revision,
            primary_engine="sravaani" if ctx.options.source_language == "en" else "bodhan",
            primary_device="cpu",
            fallback_dir=ctx.options.asr_fallback,
            fallback_revision=ctx.options.asr_fallback_revision,
            asr_audio=audio,
        )
        if receipt["status"] != "unreviewed":
            raise ValueError("ASR failed its screens; review the ASR receipt")
        draft = read_record(root / "asr" / "asr.json", ASRDraft)
        segmentation = segment_asr_draft(draft)
        if ctx.options.prosody_merge:
            from dataclasses import asdict

            from maya_dub.draft_workflow import merge_continuation_segments

            segmentation, prosody = merge_continuation_segments(segmentation)
            _write_json(root / "prosody-join.json", asdict(prosody))
            if prosody.merges:
                ctx.warnings.append(
                    f"Merged {len(prosody.merges)} mid-sentence continuation passage(s) "
                    "before synthesis; review merged boundaries."
                )
        write_record_new(root / "segmentation.json", segmentation)
        write_record_new(root / "transcript.json", segmentation.transcript)
        ctx.data.update(asr=draft, segmentation=segmentation, activity=activity)
        ctx.warnings.append("VAD windows and the ASR transcript are unreviewed.")
        if "source_cache_key" in ctx.data:
            from maya_dub.source_cache import file_hash, store_source_cache

            try:
                if file_hash(ctx.options.video) == ctx.data["source_cache_video_hash"]:
                    store_source_cache(
                        ctx, ctx.data["source_cache_video_hash"], ctx.data["source_cache_key"]
                    )
                else:
                    ctx.warnings.append(
                        "Source video changed during ASR; transcript was not cached."
                    )
            except (OSError, ValueError) as error:
                ctx.warnings.append(f"Unable to save source transcript cache ({error}).")
        del detector
        gc.collect()

    def translation(self, ctx: PipelineContext) -> None:
        """Prepare the voice reference and translate the source passages."""
        from uuid import uuid4

        from maya_dub.auto_translate import (
            AutoTranslatePolicy,
            PassageInput,
            build_provenance,
            build_translation_draft,
            translate_passages,
        )
        from maya_dub.bundles.io import read_record, write_record_new
        from maya_dub.duration_model import DurationPolicy
        from maya_dub.groq_rewrite import OpenAITranslationPolisher
        from maya_dub.references import ReferenceEnhancement, enhance_reference, select_reference
        from maya_dub.timing_rewrite import OpenAICompatibleProvider
        from maya_dub.translation_checkpoint import build_translation_checkpoint
        from maya_dub.translation_draft import LocalIndicTransTranslator

        options = ctx.options
        reference = select_reference(
            ctx.data["job"],
            ctx.config,
            options.output / "transcript.json",
            options.output / "reference.json",
        )
        if reference.reference is None:
            raise ValueError("no 3–10 second reference candidate; review source segmentation")
        reference_record = reference.reference
        mode = "icl_spk"
        if options.reference_denoise and ctx.config.audio.reference_clean:
            forced = None if options.reference_mode == "auto" else options.reference_mode
            destination = ctx.data["job"] / "reference" / f"ref-{uuid4().hex[:12]}-denoised.wav"
            reference_record = enhance_reference(
                ctx.data["job"],
                ctx.config,
                reference_record,
                destination,
                method=options.reference_method,
                highpass_hz=ctx.config.audio.reference_highpass_hz,
                denoise_nr=ctx.config.audio.reference_denoise_nr,
                denoise_nf=ctx.config.audio.reference_denoise_nf,
                forced_mode=forced,
            )
            enhancement = read_record(
                destination.with_suffix(".enhancement.json"), ReferenceEnhancement
            )
            mode = enhancement.mode
            ctx.data["reference_enhancement"] = enhancement
            detail = (
                "Demucs vocals, high-pass and measured noise-floor gate"
                if options.reference_method == "speech_clean"
                else "spectral denoise only"
            )
            ctx.warnings.append(
                f"Reference speech was cleaned with {options.reference_method} ({detail}); "
                f"SNR proxy {enhancement.before.snr_proxy_db:.1f} → "
                f"{enhancement.after.snr_proxy_db:.1f} dB. The original is preserved. "
                f"Maya conditioning mode: {mode}. Listening review is required."
            )
        elif options.reference_mode != "auto":
            mode = options.reference_mode
        ctx.data["reference_mode"] = mode
        if options.translation_python is not None:
            self._translation_subprocess(ctx, reference_record)
            return
        segmentation = ctx.data["segmentation"]
        rows = [
            PassageInput(
                segment_id=x.segment_id,
                source_text=segmentation.source_texts[x.segment_id],
                slot_seconds=x.slot_end_seconds - x.start_seconds,
            )
            for x in segmentation.segments.segments
        ]
        source_translator = (
            LocalIndicTransTranslator(
                options.indic_to_english_model,
                options.indic_to_english_revision,
                source_language=options.source_language,
                target_language="en",
            )
            if options.source_language != "en"
            else None
        )
        target_translator = (
            LocalIndicTransTranslator(
                options.english_to_indic_model,
                options.english_to_indic_revision,
                model_id=ctx.config.translation.english_to_indic_model,
                source_language="en",
                target_language=options.target_language,
            )
            if options.target_language != "en"
            else None
        )
        rewrite = ctx.config.rewrite
        budget = ctx.data.get("groq_budget")
        if not isinstance(budget, GroqCallBudget):
            budget = None
        duration_policy = DurationPolicy(
            min_speed=ctx.config.translation.min_speed,
            max_speed=ctx.config.translation.max_speed,
            max_gap_seconds=1.0,
        )
        if not options.allow_groq or options.groq_polish == "off":
            editor = None
            ctx.warnings.append(
                "Groq translation polish disabled for this run; the translation is raw MT "
                "and review flags reflect fidelity checks only."
            )
        else:
            editor = OpenAITranslationPolisher(
                OpenAICompatibleProvider(
                    rewrite.base_url,
                    rewrite.model,
                    api_key=os.environ[rewrite.api_key_env],
                    allow_external=True,
                )
            )
            if budget is not None and budget.limited:
                editor = _BudgetedEditor(editor, budget)
        if budget is not None and budget.limited:
            # v3 owns fit under a limited budget: one polish call per passage,
            # then the reserved pool pays for rewrites and measured retries.
            policy = AutoTranslatePolicy(
                duration=duration_policy,
                maximum_shorten_attempts=0,
                maximum_expand_attempts=0,
            )
            ctx.warnings.append(
                "Per-run Groq budget is limited: translation-stage shorten/expand edits are "
                "disabled; v3 rewrites own fit and measured retries keep their reserve."
            )
        else:
            policy = AutoTranslatePolicy(duration=duration_policy)
        report = translate_passages(
            rows,
            options.source_language,
            options.target_language,
            source_translator,
            target_translator,
            editor=editor,
            policy=policy,
        )
        write_record_new(options.output / "translation-report.json", report)
        provenance = build_provenance(
            options.source_language,
            options.target_language,
            source_translator.provenance() if source_translator is not None else None,
            target_translator.provenance() if target_translator is not None else None,
            editor_method=editor.method() if editor is not None else None,
        )
        draft = build_translation_draft(
            report,
            ctx.data["ingest"].source,
            segmentation.transcript,
            segmentation.segments,
            provenance,
            allow_flagged=True,
        )
        write_record_new(options.output / "translation-draft.json", draft)
        flagged = {item.segment_id: list(item.notes) for item in report.passages if item.flagged}
        write_record_new(
            options.output / "translation-checkpoint.json",
            build_translation_checkpoint(draft, flagged, report=report),
        )
        if any("LLM rate limited" in note for note in report.notes):
            ctx.data["v3_rate_limited"] = True
            ctx.warnings.append("Groq rate limit: translation used available wording; review it.")
        if report.flagged:
            ctx.warnings.append(f"{report.flagged} translated passages require text review.")
        ctx.warnings.append("Translation requires source meaning review.")
        ctx.data.update(translation=report, reference=reference_record)
        del source_translator, target_translator
        gc.collect()

    def _translation_subprocess(self, ctx: PipelineContext, reference: Any) -> None:
        """Use the existing CLI in a separate, explicitly configured runtime."""
        import yaml

        from maya_dub.auto_translate import AutoTranslationReport
        from maya_dub.bundles.io import read_record

        options = ctx.options
        root = options.output.resolve()
        config_path = root / "translation-config.yaml"
        config_path.write_text(yaml.safe_dump(ctx.config.model_dump(mode="json")), encoding="utf-8")
        command = [
            str(options.translation_python.absolute()),
            "-m",
            "maya_dub.cli",
            "--config",
            str(config_path),
            "translate-auto-cpu",
            str(ctx.data["job"].resolve()),
            str(root / "asr" / "asr.json"),
            str(root / "segmentation.json"),
            "--target-language",
            options.target_language,
            "--report",
            str(root / "translation-report.json"),
            "--output",
            str(root / "translation-draft.json"),
            "--pause-for-review",
            str(root / "translation-checkpoint.json"),
        ]
        if options.source_language != "en":
            command.extend(
                [
                    "--model-dir",
                    str(options.indic_to_english_model.resolve()),
                    "--model-revision",
                    options.indic_to_english_revision,
                ]
            )
        if options.target_language != "en":
            command.extend(
                [
                    "--pivot-model-dir",
                    str(options.english_to_indic_model.resolve()),
                    "--pivot-model-revision",
                    options.english_to_indic_revision,
                ]
            )
        budget = ctx.data.get("groq_budget")
        if not isinstance(budget, GroqCallBudget):
            budget = None
        polish_cap = budget.polish_cap if budget is not None and budget.limited else None
        if not options.allow_groq or options.groq_polish == "off" or polish_cap == 0:
            # The worker cannot see the parent's live counter, so disable polish
            # outright instead of letting it spend the shared pool first.
            command.append("--review-only")
            ctx.warnings.append(
                "Groq translation polish disabled for this run; the translation is raw MT "
                "and review flags reflect fidelity checks only."
            )
        elif polish_cap is not None:
            command.extend(["--editor-call-limit", str(polish_cap)])
            ctx.warnings.append(
                f"Translation polish is capped at {polish_cap} Groq call(s) in the "
                "translation worker so v3 rewrites and measured retries keep their share."
            )
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        (root / "translation-worker.log").write_text(
            completed.stdout + "\n" + completed.stderr, encoding="utf-8"
        )
        if completed.returncode:
            raise ValueError("translation worker failed; see translation-worker.log")
        usage_path = root / "translation-editor-usage.json"
        if polish_cap is not None and usage_path.is_file():
            try:
                usage = json.loads(usage_path.read_text(encoding="utf-8"))
                calls = int(usage.get("calls", 0))
            except (OSError, ValueError, TypeError, AttributeError):
                calls = 0
            budget.spent["polish"] = min(polish_cap, max(0, calls))
        report = read_record(root / "translation-report.json", AutoTranslationReport)
        if any("LLM rate limited" in note for note in report.notes):
            ctx.data["v3_rate_limited"] = True
            ctx.warnings.append("Groq rate limit: translation used available wording; review it.")
        if report.flagged:
            ctx.warnings.append(f"{report.flagged} translated passages require text review.")
        ctx.warnings.append("Translation requires source meaning review.")
        ctx.data.update(translation=report, reference=reference)

    def v3_rewrite(self, ctx: PipelineContext) -> None:
        """Prepare source-bound v3 candidates without claiming fidelity approval."""
        if not ctx.options.allow_groq:
            return
        from dataclasses import asdict

        from maya_dub.groq_rewrite import GroqRateLimitError, GroqRewriteClient
        from maya_dub.rewrite_batch import RewriteInput, SpeakerRateRegistry, run_rewrite_batches
        from maya_dub.speech_activity import Interval as SpeechInterval
        from maya_dub.speech_activity import active_speech_seconds
        from maya_dub.translation_router import blocked_passages

        activity = ctx.data["activity"]
        segmentation = ctx.data["segmentation"]
        target = ctx.options.target_language
        segments = segmentation.segments.segments
        translations = ctx.data["translation"].passages
        blocked = {item.segment_id for item in blocked_passages(translations)}
        inputs = []
        priorities = []
        needs_rewrite = []
        for segment, translation in zip(segments, translations, strict=True):
            if segment.segment_id != translation.segment_id:
                raise ValueError("v3 rewrite segment identity differs from translation")
            active = active_speech_seconds(
                SpeechInterval(segment.start_seconds, segment.end_seconds), list(activity.intervals)
            )
            if active <= 0:
                raise ValueError(f"{segment.segment_id}: no source speech activity for rewrite")
            inputs.append(
                RewriteInput(
                    segment.segment_id,
                    segmentation.source_texts[segment.segment_id],
                    translation.target_text,
                    target,
                    active,
                )
            )
            slot = segment.slot_end_seconds - segment.start_seconds
            priorities.append(_rewrite_priority(translation, slot))
            needs_rewrite.append(
                segment.segment_id not in blocked
                and _predicted_needs_rewrite(
                    getattr(translation, "predicted_seconds", None),
                    slot,
                    ctx.config.rewrite,
                    bool(getattr(translation, "flagged", False)),
                )
            )
        tracker = SpeakerRateRegistry().for_speaker("single-speaker", target)
        client = GroqRewriteClient(
            api_key=os.environ[ctx.config.rewrite.api_key_env],
            model=ctx.config.rewrite.model,
            allow_external=True,
        )
        ctx.data.update(v3_inputs=inputs, v3_client=client, v3_tracker=tracker)
        ctx.data["v3_active_speech"] = {item.segment_id: item.active_speech_s for item in inputs}
        # Groq quota is spent in call order, so source order left every passage
        # that needed shortening unrewritten. Spend it on the highest predicted
        # speed first; each result is kept for synthesis and recorded once.
        records: dict[str, dict[str, Any]] = {}
        rewrites: dict[str, Any] = {}
        for index, segment in enumerate(segments):
            if not needs_rewrite[index]:
                records[segment.segment_id] = {
                    "segment_id": segment.segment_id,
                    "skipped": (
                        "Local translation flagged. Preview keeps the original speech."
                        if segment.segment_id in blocked
                        else "Predicted fit; measured overflow still gets a retry"
                    ),
                }
        order = sorted(
            (index for index in range(len(inputs)) if needs_rewrite[index]),
            key=lambda pos: (-priorities[pos], pos),
        )
        budget = ctx.data.get("groq_budget")
        if not isinstance(budget, GroqCallBudget):
            budget = None
        for position, index in enumerate(order):
            if ctx.data.get("v3_rate_limited"):
                break
            if budget is not None and not budget.allows("rewrite"):
                ctx.data["v3_budget_exhausted"] = True
                for remaining in order[position:]:
                    segment_id = segments[remaining].segment_id
                    records.setdefault(
                        segment_id,
                        {
                            "segment_id": segment_id,
                            "skipped": (
                                "Groq rewrite budget spent; used translation-stage candidate"
                            ),
                        },
                    )
                break
            segment = segments[index]
            try:
                result = run_rewrite_batches(
                    [inputs[index]],
                    client,
                    tracker=tracker,
                    context_before=inputs[index - 1] if index else None,
                    context_after=inputs[index + 1] if index + 1 < len(inputs) else None,
                )
            except GroqRateLimitError:
                ctx.data["v3_rate_limited"] = True
                ctx.warnings.append(V3_RATE_LIMIT_WARNING)
                break
            if len(result) != 1 or result[0].segment_id != segment.segment_id:
                raise ValueError("v3 rewrite result identity differs from source")
            if budget is not None:
                budget.spend("rewrite")
            rewrites[segment.segment_id] = result[0]
            records[segment.segment_id] = asdict(result[0])
        ctx.data.update(v3_rewrites=rewrites, v3_rewrite_records=records)
        if inputs:
            _write_json(
                ctx.options.output / "v3-rewrite.json",
                _ordered_rewrite_records(records, segments),
            )
        ctx.warnings.append("v3 rewrite candidates and source fidelity require human review.")

    def synthesis(self, ctx: PipelineContext) -> None:
        """Generate and measure speech candidates, with retries for overruns."""
        from dataclasses import asdict

        from maya_dub.bundles.io import contained_file, describe_audio
        from maya_dub.draft_workflow import text_continues
        from maya_dub.groq_rewrite import (
            GroqRateLimitError,
            GroqRewriteError,
            PolishTarget,
            RejectedRewrite,
            request_measured_rewrite,
            validate_polish,
        )
        from maya_dub.mlx_backend import MlxTts
        from maya_dub.rewrite_batch import run_rewrite_batches
        from maya_dub.translation_router import blocked_passages
        from maya_dub.tts_text_hygiene import strip_continuation_terminal
        from maya_dub.underfill_fit import classify_duration_ratio

        options = ctx.options
        engine = MlxTts(
            backbone_bits=ctx.config.mlx.backbone_bits,
            depth_dtype=ctx.config.mlx.depth_dtype,
            temperature=ctx.config.mlx.temperature,
            top_k=ctx.config.mlx.top_k,
            top_p=ctx.config.mlx.top_p,
            repetition_penalty=ctx.config.mlx.repetition_penalty,
            model_dir=options.maya_model_dir,
        )
        reference = ctx.data["reference"]
        overrides = {
            name: str(path.absolute())
            for name, path in (
                ("MAYA3_MIMI_DIR", options.mimi_dir),
                ("MAYA3_ECAPA_DIR", options.voice_encoder_dir),
            )
            if path is not None
        }
        with _MODEL_ENV_LOCK:
            previous = {name: os.environ.get(name) for name in overrides}
            try:
                os.environ.update(overrides)
                engine.register_voice(
                    "source",
                    ref_audio=ctx.data["job"] / reference.audio.path,
                    ref_text=reference.transcript,
                    lang=reference.language,
                    mode=ctx.data.get("reference_mode", "icl_spk"),
                )
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        raw = options.output / "generated"
        raw.mkdir()
        generated = []
        blocked = blocked_passages(ctx.data["translation"].passages)
        blocked_ids = {item.segment_id for item in blocked}
        if blocked:
            _write_json(
                options.output / "content-gate.json",
                {"source_audio_fallback": [asdict(item) for item in blocked]},
            )
            ctx.warnings.append(
                f"{len(blocked)} passage(s) use original speech because the translation "
                "needs correction. Edit and re-dub these passages during review."
            )
        # Prefetch records arrive keyed by segment id; keying here too keeps a
        # prefetched rewrite and a per-segment fallback from being recorded twice.
        rewrite_records: dict[str, dict[str, Any]] = ctx.data.setdefault("v3_rewrite_records", {})
        for index, (segment, item) in enumerate(
            zip(
                ctx.data["segmentation"].segments.segments,
                ctx.data["translation"].passages,
                strict=True,
            )
        ):
            if segment.segment_id != item.segment_id:
                raise ValueError("translation and source segment identities differ")
            source_texts = ctx.data["segmentation"].source_texts
            if segment.segment_id in blocked_ids:
                ingest = ctx.data["ingest"]
                excerpt = contained_file(ctx.data["job"], ingest.excerpt_audio.path)
                path = raw / f"{segment.segment_id}-source.wav"
                subprocess.run(
                    [
                        ctx.config.ffmpeg,
                        "-v",
                        "error",
                        "-nostdin",
                        "-n",
                        "-i",
                        str(excerpt),
                        "-ss",
                        str(segment.start_seconds - ingest.source.excerpt.start_seconds),
                        "-t",
                        str(segment.end_seconds - segment.start_seconds),
                        "-ac",
                        "1",
                        "-ar",
                        "24000",
                        "-c:a",
                        "pcm_s16le",
                        str(path),
                    ],
                    check=True,
                    timeout=ctx.config.media_timeout_seconds,
                )
                audio = describe_audio(raw, path.name).model_dump(mode="json")
                generated.append(
                    {
                        "segment_id": segment.segment_id,
                        "text": source_texts[segment.segment_id],
                        "original_text": item.target_text,
                        "variant": "source_audio_fallback",
                        "audio": audio,
                        "speech_audio": audio,
                        "attempts": [],
                    }
                )
                _write_json(options.output / "generation-in-progress.json", generated)
                continue
            segments = ctx.data["segmentation"].segments.segments
            next_segment = segments[index + 1] if index + 1 < len(segments) else None
            continues = next_segment is not None and text_continues(
                source_texts[segment.segment_id],
                source_texts[next_segment.segment_id],
                next_segment.start_seconds - segment.end_seconds,
            )
            tts_text = strip_continuation_terminal(item.target_text, continuation=continues)
            if tts_text != item.target_text:
                ctx.warnings.append(
                    "Continuation punctuation adjusted for speech prosody; review the "
                    "generated wording against the source."
                )
            inputs = ctx.data.get("v3_inputs")
            rewrite = None
            if inputs is not None:
                if inputs[index].segment_id != segment.segment_id:
                    raise ValueError("v3 rewrite input identity differs from source")
                predicted = item.predicted_seconds
                slot_seconds = segment.slot_end_seconds - segment.start_seconds
                predicted_needs_help = _predicted_needs_rewrite(
                    predicted,
                    slot_seconds,
                    ctx.config.rewrite,
                    bool(getattr(item, "flagged", False)),
                )
                rewrite = ctx.data.get("v3_rewrites", {}).get(segment.segment_id)
                if rewrite is None and predicted_needs_help and not ctx.data.get("v3_rate_limited"):
                    budget = ctx.data.get("groq_budget")
                    if isinstance(budget, GroqCallBudget) and not budget.allows("rewrite"):
                        ctx.data["v3_budget_exhausted"] = True
                    else:
                        try:
                            result = run_rewrite_batches(
                                [inputs[index]],
                                ctx.data["v3_client"],
                                tracker=ctx.data["v3_tracker"],
                                context_before=inputs[index - 1] if index else None,
                                context_after=(
                                    inputs[index + 1] if index + 1 < len(inputs) else None
                                ),
                            )
                        except GroqRateLimitError:
                            ctx.data["v3_rate_limited"] = True
                            ctx.warnings.append(V3_RATE_LIMIT_WARNING)
                        else:
                            if len(result) != 1 or result[0].segment_id != segment.segment_id:
                                raise ValueError("v3 rewrite result identity differs from source")
                            if isinstance(budget, GroqCallBudget):
                                budget.spend("rewrite")
                            rewrite = result[0]
                if rewrite is not None:
                    rewrite_records[segment.segment_id] = asdict(rewrite)
                else:
                    rewrite_records.setdefault(
                        segment.segment_id,
                        {
                            "segment_id": segment.segment_id,
                            "skipped": (
                                "Groq rate limit; used translation-stage candidate"
                                if ctx.data.get("v3_rate_limited")
                                else "Groq rewrite budget spent; used translation-stage candidate"
                                if ctx.data.get("v3_budget_exhausted")
                                else "Predicted fit; measured overflow still gets a retry"
                            ),
                        },
                    )
                _write_json(
                    options.output / "v3-rewrite.json",
                    _ordered_rewrite_records(rewrite_records, segments),
                )
            path = raw / f"{segment.segment_id}.wav"
            engine.write_wav(
                engine.generate(
                    tts_text,
                    lang=options.target_language,
                    voice="source",
                    seed=42,
                    normalize=False,
                ),
                path,
            )
            primary_audio = describe_audio(raw, path.name)
            text = tts_text
            audio = primary_audio
            slot = segment.slot_end_seconds - segment.start_seconds
            variant = "primary"
            attempts = [
                {
                    "variant": "primary",
                    "text": text,
                    "original_text": item.target_text,
                    "audio": primary_audio.model_dump(mode="json"),
                }
            ]
            active = ctx.data.get("v3_active_speech", {}).get(segment.segment_id)
            if rewrite is not None and active:
                action = classify_duration_ratio(
                    primary_audio.duration_seconds,
                    active,
                    text=text,
                    min_slow_tempo=ctx.config.rewrite.min_speed,
                    max_fast_tempo=ctx.config.rewrite.max_speed,
                )
                expanded = rewrite.expanded
                if (
                    action.prefer_variant == "expanded"
                    and expanded
                    and not rewrite.expanded_fallback
                    and not (rewrite.expanded_hygiene and rewrite.expanded_hygiene.requires_review)
                    and expanded != text
                ):
                    try:
                        expanded = validate_polish(
                            PolishTarget(
                                segment_id=segment.segment_id,
                                source=ctx.data["segmentation"].source_texts[segment.segment_id],
                                draft=text,
                                target_language=options.target_language,
                            ),
                            expanded,
                        )
                    except ValueError as error:
                        attempts.append(
                            {"variant": "expanded", "text": expanded, "rejected": str(error)}
                        )
                    else:
                        expanded_tts = strip_continuation_terminal(expanded, continuation=continues)
                        expanded_path = raw / f"{segment.segment_id}-expanded.wav"
                        engine.write_wav(
                            engine.generate(
                                expanded_tts,
                                lang=options.target_language,
                                voice="source",
                                seed=42,
                                normalize=False,
                            ),
                            expanded_path,
                        )
                        expanded_audio = describe_audio(raw, expanded_path.name)
                        attempts.append(
                            {
                                "variant": "expanded",
                                "text": expanded_tts,
                                "original_text": expanded,
                                "audio": expanded_audio.model_dump(mode="json"),
                            }
                        )
                        if (
                            primary_audio.duration_seconds
                            < expanded_audio.duration_seconds
                            <= ctx.config.rewrite.max_speed * slot
                        ):
                            text, audio, variant = expanded, expanded_audio, "expanded"
            if primary_audio.duration_seconds > ctx.config.rewrite.max_speed * slot:
                compact = next(
                    (
                        candidate.target_text
                        for candidate in item.candidates
                        if candidate.operation == "shorten"
                        and not candidate.reasons
                        and candidate.target_text
                        and candidate.target_text != item.target_text
                    ),
                    None,
                )
                if not compact and rewrite is not None and not rewrite.compact_fallback:
                    candidate = rewrite.compact
                    if (
                        candidate
                        and candidate != item.target_text
                        and not (
                            rewrite.compact_hygiene and rewrite.compact_hygiene.requires_review
                        )
                    ):
                        try:
                            compact = validate_polish(
                                PolishTarget(
                                    segment_id=segment.segment_id,
                                    source=ctx.data["segmentation"].source_texts[
                                        segment.segment_id
                                    ],
                                    draft=item.target_text,
                                    target_language=options.target_language,
                                ),
                                candidate,
                            )
                        except ValueError as error:
                            attempts.append(
                                {"variant": "compact", "text": candidate, "rejected": str(error)}
                            )
                if compact:
                    compact_tts = strip_continuation_terminal(compact, continuation=continues)
                    compact_path = raw / f"{segment.segment_id}-compact.wav"
                    engine.write_wav(
                        engine.generate(
                            compact_tts,
                            lang=options.target_language,
                            voice="source",
                            seed=42,
                            normalize=False,
                        ),
                        compact_path,
                    )
                    compact_audio = describe_audio(raw, compact_path.name)
                    attempts.append(
                        {
                            "variant": "compact",
                            "text": compact_tts,
                            "original_text": compact,
                            "audio": compact_audio.model_dump(mode="json"),
                        }
                    )
                    if _fit_score(
                        compact_audio.duration_seconds,
                        slot,
                        ctx.config.rewrite.max_speed,
                    ) < _fit_score(
                        audio.duration_seconds,
                        slot,
                        ctx.config.rewrite.max_speed,
                    ):
                        text, audio, variant = compact, compact_audio, "compact"
            # Use actual WAV duration before falling back to tempo or silence. The
            # existing v3 client was explicitly authorized by the local run. A take
            # that already fits the accepted policy is not sent back for a shorter
            # rewrite, which would leave a large underfill.
            if inputs is not None and audio.duration_seconds > ctx.config.rewrite.max_speed * slot:
                if ctx.data.get("v3_rate_limited"):
                    attempts.append({"variant": "measured_retry", "skipped": "Groq rate limited"})
                else:
                    context_before = (
                        {"source": inputs[index - 1].source, "translation": inputs[index - 1].draft}
                        if index
                        else None
                    )
                    context_after = (
                        {"source": inputs[index + 1].source, "translation": inputs[index + 1].draft}
                        if index + 1 < len(inputs)
                        else None
                    )

                    retry_feedback = ""
                    for retry_index in range(1, 3):
                        if audio.duration_seconds <= ctx.config.rewrite.max_speed * slot:
                            break
                        budget = ctx.data.get("groq_budget")
                        if isinstance(budget, GroqCallBudget) and not budget.allows("retry"):
                            attempts.append(
                                {"variant": "measured_retry", "skipped": "Groq retry budget spent"}
                            )
                            break
                        try:
                            candidate, response = request_measured_rewrite(
                                ctx.data["v3_client"],
                                segment_id=segment.segment_id,
                                source=source_texts[segment.segment_id],
                                draft=item.target_text,
                                source_language=options.source_language,
                                target_language=options.target_language,
                                slot_seconds=slot,
                                previous_text=text,
                                measured_seconds=audio.duration_seconds,
                                context_before=context_before,
                                context_after=context_after,
                                retry_feedback=retry_feedback,
                            )
                        except RejectedRewrite as error:
                            retry_feedback = str(error)
                            attempts.append(
                                {
                                    "variant": f"measured_retry_{retry_index}",
                                    "rejected": str(error),
                                    "response": error.response,
                                }
                            )
                            ctx.warnings.append(
                                f"{segment.segment_id}: measured rewrite was rejected; "
                                "review wording."
                            )
                            continue
                        except (GroqRewriteError, ValueError) as error:
                            attempts.append(
                                {"variant": f"measured_retry_{retry_index}", "skipped": str(error)}
                            )
                            if isinstance(error, GroqRateLimitError):
                                ctx.data["v3_rate_limited"] = True
                            ctx.warnings.append(
                                f"{segment.segment_id}: measured Groq retry unavailable; "
                                "using the best existing audio and requiring review."
                            )
                            break
                        if isinstance(budget, GroqCallBudget):
                            budget.spend("retry")
                        if candidate == text:
                            retry_feedback = "The previous candidate was unchanged."
                            attempts.append(
                                {
                                    "variant": f"measured_retry_{retry_index}",
                                    "rejected": "candidate unchanged",
                                    "response": response,
                                }
                            )
                            continue
                        retry_text = strip_continuation_terminal(candidate, continuation=continues)
                        retry_path = raw / f"{segment.segment_id}-measured-retry-{retry_index}.wav"
                        engine.write_wav(
                            engine.generate(
                                retry_text,
                                lang=options.target_language,
                                voice="source",
                                seed=42,
                                normalize=False,
                            ),
                            retry_path,
                        )
                        retry_audio = describe_audio(raw, retry_path.name)
                        retry_feedback = ""
                        attempts.append(
                            {
                                "variant": f"measured_retry_{retry_index}",
                                "text": retry_text,
                                "original_text": candidate,
                                "audio": retry_audio.model_dump(mode="json"),
                                "response": response,
                                "feedback_measured_seconds": audio.duration_seconds,
                            }
                        )
                        if _fit_score(
                            retry_audio.duration_seconds,
                            slot,
                            ctx.config.rewrite.max_speed,
                        ) < _fit_score(
                            audio.duration_seconds,
                            slot,
                            ctx.config.rewrite.max_speed,
                        ):
                            text, audio, variant = (
                                candidate,
                                retry_audio,
                                f"measured_retry_{retry_index}",
                            )
                        ctx.warnings.append(
                            f"{segment.segment_id}: measured rewrite and source fidelity "
                            "require review."
                        )
            rate_evidence = None
            if inputs is not None:
                tracker = ctx.data["v3_tracker"]
                rate_before = tracker.units_per_sec
                tracker.update_from_text(text, audio.duration_seconds)
                rate_evidence = {
                    "before": rate_before,
                    "after": tracker.units_per_sec,
                    "observations": tracker.observations,
                    "measured_seconds": audio.duration_seconds,
                }
            speech_audio = audio
            audio, pause_decision = _project_audio_pauses(ctx, segment, text, audio)
            if pause_decision["applied"]:
                attempts.append(
                    {
                        "variant": "projected_pauses",
                        "text": text,
                        "audio": audio.model_dump(mode="json"),
                    }
                )
            from maya_dub.duration_model import estimate_seconds

            for attempt in attempts:
                if "audio" in attempt and attempt["variant"] != "projected_pauses":
                    predicted = round(estimate_seconds(attempt["text"], options.target_language), 3)
                    measured = attempt["audio"]["duration_seconds"]
                    attempt["predicted_seconds"] = predicted
                    attempt["duration_error_seconds"] = round(measured - predicted, 6)
            generated.append(
                {
                    "segment_id": segment.segment_id,
                    "text": text,
                    "original_text": item.target_text,
                    "prosody_continuation": continues,
                    "variant": variant,
                    "audio": audio.model_dump(mode="json"),
                    "primary_audio": primary_audio.model_dump(mode="json"),
                    "predicted_primary_seconds": item.predicted_seconds,
                    "measured_primary_seconds": primary_audio.duration_seconds,
                    "measured_selected_seconds": audio.duration_seconds,
                    "attempts": attempts,
                    "rate_tracker": rate_evidence,
                    "speech_audio": speech_audio.model_dump(mode="json"),
                    "pause_projection": pause_decision,
                }
            )
            _write_json(options.output / "generation-in-progress.json", generated)
        _write_json(options.output / "generation.json", generated)
        ctx.data["generated"] = generated
        ctx.warnings.append("Generated speech is a review preview, not an approved result bundle.")
        del engine
        gc.collect()

    def measured_fit(self, ctx: PipelineContext) -> None:
        """Fit measured speech to the timeline and record overflow decisions."""
        import math

        from maya_dub.bundles.io import describe_audio
        from maya_dub.rubberband import stretch_rubberband
        from maya_dub.speech_activity import Interval as SpeechInterval
        from maya_dub.speech_activity import active_speech_seconds
        from maya_dub.underfill_fit import (
            classify_duration_ratio,
            compute_onset_offset_s,
            plan_tempo_forward,
            pull_same_speaker_boundaries,
        )

        raw = ctx.options.output / "generated"
        timeline_root = ctx.options.output / "timeline"
        timeline_root.mkdir()
        rate = 24000
        source = ctx.data["ingest"].source
        samples = array.array("h", [0]) * round(source.excerpt.duration_seconds * rate)
        placements = []
        prepared = []
        pairs = list(
            zip(ctx.data["segmentation"].segments.segments, ctx.data["generated"], strict=True)
        )
        required_tempos = []
        targets = []
        fallbacks = []
        min_speed = ctx.config.rewrite.min_speed
        max_speed = ctx.config.rewrite.max_speed
        emergency_max_speed = ctx.config.audio.emergency_max_speed
        activity = ctx.data.get("activity")
        active_by_id = ctx.data.get("v3_active_speech")
        if active_by_id is None:
            active_by_id = (
                {
                    segment.segment_id: active_speech_seconds(
                        SpeechInterval(segment.start_seconds, segment.end_seconds),
                        activity.intervals,
                    )
                    for segment, _ in pairs
                }
                if activity
                else {}
            )
        for segment, item in pairs:
            if segment.segment_id != item["segment_id"]:
                raise ValueError("generated and source segment identities differ")
            asset = describe_audio(raw, item["audio"]["path"])
            if asset.model_dump(mode="json") != item["audio"]:
                raise ValueError("generated audio changed before fitting")
            slot = segment.slot_end_seconds - segment.start_seconds
            needed = asset.duration_seconds / slot
            if needed > emergency_max_speed:
                fallbacks.append(True)
                required_tempos.append(emergency_max_speed)
                targets.append(emergency_max_speed)
                prepared.append(asset)
                ctx.warnings.append(
                    f"{segment.segment_id}: measured speech needs {needed:.2f}x, beyond the "
                    f"{emergency_max_speed:.2f}x emergency cap; preserving speech past its "
                    "source slot. Timing and intelligibility require review."
                )
                continue
            fallbacks.append(False)
            if needed > max_speed:
                ctx.warnings.append(
                    f"{segment.segment_id}: emergency tempo {needed:.2f}x exceeds the "
                    f"{max_speed:.2f}x policy; review this passage."
                )
            required = max(
                min_speed,
                min(emergency_max_speed, math.ceil((needed + 0.005) * 1000) / 1000),
            )
            required_tempos.append(required)
            preserved = item.get("variant") == "source_audio_fallback"
            active = None if preserved else active_by_id.get(segment.segment_id)
            desired = (
                classify_duration_ratio(
                    asset.duration_seconds,
                    active,
                    text=item["text"],
                    min_slow_tempo=min_speed,
                    max_fast_tempo=max_speed,
                ).target_tempo
                if active
                else 1.0
            )
            targets.append(max(required, desired))
            prepared.append(asset)
        # Forward-only planning: a later overflow must not accelerate an earlier
        # underfill passage above its own slower target. Downward changes are
        # allowed immediately; upward changes are bounded unless the measured
        # overflow itself requires a larger speed.
        tempos = plan_tempo_forward(
            targets,
            required_tempos,
            min_tempo=min_speed,
            max_tempo=emergency_max_speed,
        )
        staged = []
        for index, ((segment, item), asset, tempo) in enumerate(
            zip(pairs, prepared, tempos, strict=True)
        ):
            slot = segment.slot_end_seconds - segment.start_seconds
            path = raw / asset.path
            preserved = item.get("variant") == "source_audio_fallback"
            if preserved:
                tempo = 1.0
            if tempo != 1.0:
                fitted = ctx.options.output / f"fit-{segment.segment_id}"
                result = stretch_rubberband(
                    audio_root=raw,
                    audio=asset,
                    destination=fitted,
                    tempo=tempo,
                    ffmpeg=ctx.config.ffmpeg,
                    rubberband_cli=ctx.config.rubberband,
                )
                path = fitted / result.audio.path
            with wave.open(str(path), "rb") as stream:
                if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (
                    1,
                    2,
                    rate,
                ):
                    raise ValueError("synthesized speech must be 24 kHz mono PCM16")
                pcm = array.array("h")
                pcm.frombytes(stream.readframes(stream.getnframes()))
            if len(pcm) > round(slot * rate) and not fallbacks[index]:
                raise ValueError(f"{segment.segment_id}: measured fitted audio exceeds slot")
            active = None if preserved else active_by_id.get(segment.segment_id)
            action = (
                classify_duration_ratio(
                    asset.duration_seconds,
                    active,
                    text=item["text"],
                    min_slow_tempo=min_speed,
                    max_fast_tempo=max_speed,
                )
                if active and not fallbacks[index]
                else None
            )
            slack = max(0.0, slot - len(pcm) / rate)
            offset = (
                compute_onset_offset_s(item["text"], slack)
                if action and action.pull_next_same_speaker
                else 0.0
            )
            start = round(segment.start_seconds * rate) + min(
                round(offset * rate), max(0, round(slot * rate) - len(pcm))
            )
            scheduled_start = start
            if staged:
                start = max(start, staged[-1][1]["end_sample"])
            end = start + len(pcm)
            delay = (start - scheduled_start) / rate
            if delay > 1 / rate:
                ctx.warnings.append(
                    f"{segment.segment_id}: speech starts {delay:.2f}s after its source cue "
                    "to preserve the previous passage; timing requires review."
                )
            staged.append(
                (
                    pcm,
                    {
                        "segment_id": segment.segment_id,
                        "start_sample": start,
                        "end_sample": end,
                        "tempo": tempo,
                        "text": (
                            f"[Original speech] {item['text']}" if preserved else item["text"]
                        ),
                        "duration_band": (
                            action.band
                            if action
                            else ("timing_overflow" if fallbacks[index] else None)
                        ),
                        "overflow_fallback": False,
                        "source_audio_fallback": preserved,
                        "timing_overflow": fallbacks[index],
                        "delay_seconds": round(max(0.0, delay), 6),
                        "onset_offset_seconds": offset,
                        "original_start_seconds": segment.start_seconds,
                        "required_tempo": required_tempos[len(staged)],
                    },
                )
            )
        source_gaps = []
        for index, ((_, left), (_, right)) in enumerate(zip(staged, staged[1:], strict=False)):
            gap_start = left["end_sample"] / rate
            gap_end = right["original_start_seconds"]
            source_gap = pairs[index + 1][0].start_seconds - pairs[index][0].end_seconds
            overlap = (
                sum(
                    max(0.0, min(span.end, gap_end) - max(span.start, gap_start))
                    for span in activity.intervals
                )
                if activity
                else 0.0
            )
            source_gaps.append(source_gap < 0.65 and overlap >= 0.10)
        intervals = [(p["start_sample"] / rate, p["end_sample"] / rate) for _, p in staged]
        pulled = pull_same_speaker_boundaries(
            intervals,
            original_starts_s=[s.start_seconds for s, _ in pairs],
            speakers=["single-speaker"] * len(staged),
            source_gap_had_speech=source_gaps,
            # Keep each placed passage at its source cue or later. The 5 December
            # review runs pulled passages up to 1.05 s early, which moved underfill
            # into the following inter-passage gap. Onset offsets may still place
            # a short single-clause passage slightly later.
            max_drift_s=0.0,
        )
        for (pcm, placement), (new_start, _) in zip(staged, pulled, strict=True):
            original_start = placement["start_sample"]
            start = round(new_start * rate) if new_start < original_start / rate else original_start
            if start < 0 or (placements and start < placements[-1]["end_sample"]):
                raise ValueError("fitted speech overlaps or starts before the source excerpt")
            start = min(start, len(samples))
            retained = min(len(pcm), len(samples) - start)
            end = start + retained
            cut_seconds = (len(pcm) - retained) / rate
            if cut_seconds > 0:
                kind = "entire passage omitted" if retained == 0 else "speech cut"
                ctx.warnings.append(
                    f"{placement['segment_id']}: {kind} at video end; "
                    f"{cut_seconds:.2f}s of generated speech not included. Review required."
                )
            samples[start:end] = pcm[:retained]
            placement.update(
                start_sample=start,
                end_sample=end,
                speech_cut_seconds=round(cut_seconds, 6),
                speech_omitted=retained == 0,
                boundary_pull_seconds=max(0.0, original_start / rate - new_start),
            )
            placements.append(placement)
        if any(p["boundary_pull_seconds"] > 0 for p in placements):
            ctx.warnings.append("Source activity supported boundary pulls; timing requires review.")
        with wave.open(str(timeline_root / "speech.wav"), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes(samples.tobytes())
        _write_json(ctx.options.output / "placements.json", placements)
        ctx.data.update(timeline_root=timeline_root, placements=placements)

    def master(self, ctx: PipelineContext) -> None:
        """Assemble the voice track, mix the background, and mux the preview."""
        from maya_dub.bundles.io import describe_audio, describe_file, read_record, write_record_new
        from maya_dub.local_continuity import continuity_master, create_local_captions
        from maya_dub.media import inspect_media
        from maya_dub.mixer import (
            apply_timeline_consistency,
            apply_vocal_eq_match,
            loudnorm_two_pass,
            master_dub_mix,
            measure_integrated_lufs,
        )

        root = ctx.options.output
        stems = root / "master-input"
        stems.mkdir(exist_ok=True)
        if (
            describe_file(ctx.data["job"], ctx.data["ingest"].preview.path)
            != ctx.data["ingest"].preview
            or describe_audio(ctx.data["job"], ctx.data["ingest"].excerpt_audio.path)
            != ctx.data["ingest"].excerpt_audio
        ):
            raise ValueError("ingested picture or audio changed before mastering")
        source = ctx.data["job"] / ctx.data["ingest"].excerpt_audio.path
        reference_wav = stems / "reference.wav"
        if not reference_wav.is_file():
            subprocess.run(
                [
                    ctx.config.ffmpeg,
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(source),
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-c:a",
                    "pcm_s16le",
                    str(reference_wav),
                ],
                check=True,
                timeout=ctx.config.media_timeout_seconds,
            )

        def _prepare_stems():
            if (stems / "vocals.wav").is_file() and (stems / "ambient.wav").is_file():
                # Re-dub revisions reuse the separation from the base attempt.
                return None
            from maya_dub.background import (
                load_background_policy,
                separate_background,
                write_background_policy,
            )

            policy = load_background_policy(ctx.data["job"])
            if policy is None:
                policy = write_background_policy(ctx.data["job"], "keep")
            if policy.music != "keep":
                policy = policy.model_copy(
                    update={"music": "keep", "gain_db": 0.0, "ducking": False}
                )
                policy_file = root / "background-policy-override.json"
                if policy_file.exists():
                    if read_record(policy_file, type(policy)) != policy:
                        raise ValueError("attempt background policy changed during mastering")
                else:
                    write_record_new(policy_file, policy)
            separation_root = root / "separation"
            separated = separate_background(
                ctx.data["job"],
                separation_root,
                device="cpu",
                config=ctx.config,
                policy_override=policy,
            )
            for asset, name in ((separated.vocals, "vocals"), (separated.instrumental, "ambient")):
                subprocess.run(
                    [
                        ctx.config.ffmpeg,
                        "-v",
                        "error",
                        "-nostdin",
                        "-n",
                        "-i",
                        str(separation_root / asset.path),
                        "-ac",
                        "1",
                        "-ar",
                        "24000",
                        "-c:a",
                        "pcm_s16le",
                        str(stems / f"{name}.wav"),
                    ],
                    check=True,
                    timeout=ctx.config.media_timeout_seconds,
                )
            return separated

        consistency_reference = stems / "reference.wav"
        separated = None
        reconstruction = None
        residual = False
        if ctx.options.keep_background and ctx.options.background_mode == "residual":
            try:
                from maya_dub.background import (
                    reconstruct_untouched_background,
                )

                separated = _prepare_stems()
                clean_vocals = stems / "clean-source-vocals.wav"
                if (
                    not clean_vocals.is_file()
                    or clean_vocals.stat().st_mtime < (stems / "vocals.wav").stat().st_mtime
                ):
                    subprocess.run(
                        [
                            ctx.config.ffmpeg,
                            "-v",
                            "error",
                            "-nostdin",
                            "-n",
                            "-i",
                            str(stems / "vocals.wav"),
                            "-af",
                            "afftdn=nr=5:nf=-55:tn=0",
                            "-ac",
                            "1",
                            "-ar",
                            "24000",
                            "-c:a",
                            "pcm_s16le",
                            str(clean_vocals),
                        ],
                        check=True,
                        timeout=ctx.config.media_timeout_seconds,
                    )
                clean_audio = describe_audio(stems, "clean-source-vocals.wav")
                if clean_audio.sample_count != describe_audio(stems, "vocals.wav").sample_count:
                    raise ValueError("clean source vocals changed the timeline sample count")
                activity = ctx.data.get("activity")
                reconstruction = reconstruct_untouched_background(
                    stems / "vocals.wav",
                    clean_vocals,
                    stems / "ambient.wav",
                    root / "untouched-background",
                    speech_intervals=(
                        [(item.start, item.end) for item in activity.intervals]
                        if activity is not None
                        else None
                    ),
                    background_gate_db=ctx.config.audio.background_speech_gate_db,
                    background_gate_fade_ms=ctx.config.audio.background_speech_fade_ms,
                )
                consistency_reference = clean_vocals
                residual = True
                ctx.warnings.append(
                    "Residual background path: source vocals were denoised, and "
                    "instrumental + (vocals - clean_speech) is used as an untouched "
                    "0 dB bed with no ducking. Phase preservation and leakage require "
                    "listening review."
                )
            except Exception as error:
                ctx.warnings.append(
                    f"Residual background unavailable ({type(error).__name__}: {error}); "
                    "falling back to the configured legacy mix."
                )
                residual = False
        speech = describe_audio(ctx.data["timeline_root"], "speech.wav")
        audible_placements = [
            item for item in ctx.data["placements"] if item["end_sample"] > item["start_sample"]
        ]
        consistency_root = root / "passage-consistency"
        speech, consistency = apply_timeline_consistency(
            source_root=ctx.data["timeline_root"],
            source=speech,
            placements=[
                (x["segment_id"], x["start_sample"], x["end_sample"])
                for x in audible_placements
                if not x.get("overflow_fallback")
            ],
            reference_vocals_wav=consistency_reference,
            destination=consistency_root,
            ffmpeg=ctx.config.ffmpeg,
            rubberband_cli=ctx.config.rubberband,
        )
        _write_json(
            root / "passage-consistency.json", [x.model_dump(mode="json") for x in consistency]
        )
        ctx.warnings.append("Passage pitch and loudness matching require listening review.")
        source_matched = (
            ctx.options.mix_profile == "source_matched"
            and ctx.options.target_language == "hi"
            and ctx.options.keep_background
            and not residual
        )
        final_root = root / "continuity-master"
        if residual:
            if reconstruction is None:
                raise ValueError("residual background was not reconstructed")
            eq = apply_vocal_eq_match(
                dub_root=consistency_root,
                dub_vocals=speech,
                reference_root=stems,
                reference_vocals=describe_audio(stems, "clean-source-vocals.wav"),
                destination=root / "master-eq",
                denoise_noise_floor_db=ctx.config.audio.voice_denoise_nf,
                deess=ctx.config.audio.voice_deess,
                lowpass_hz=ctx.config.audio.voice_lowpass_hz,
                presence_db=ctx.config.audio.voice_presence_db,
                ffmpeg=ctx.config.ffmpeg,
            )
            voice_root, voice = root / "master-eq", eq.output
            activity = ctx.data.get("activity")
            if activity is not None and ctx.config.audio.source_pause_match:
                from maya_dub.underfill_fit import apply_source_pause_gate

                gate_intervals = _pause_gate_intervals(
                    [(item.start, item.end) for item in activity.intervals],
                    audible_placements,
                    sample_count=voice.sample_count,
                    sample_rate=voice.sample_rate,
                    fade_ms=ctx.config.audio.source_pause_fade_ms,
                )
                gate_dir = root / "master-eq" / "source-pause-gate"
                gate = apply_source_pause_gate(
                    source_root=voice_root,
                    source=voice,
                    speech_intervals=gate_intervals,
                    destination=gate_dir,
                    duck_db=ctx.config.audio.source_pause_duck_db,
                    fade_ms=ctx.config.audio.source_pause_fade_ms,
                )
                voice_root, voice = gate_dir, gate.output
                ctx.warnings.append(
                    f"Voice residual was attenuated by {gate.duck_db:g} dB in shared "
                    "pauses. Placed dubbed passages were protected from the pause gate."
                )
            background_root = root / "untouched-background"
            if reconstruction.background.sample_count != voice.sample_count:
                with wave.open(
                    str(background_root / reconstruction.background.path), "rb"
                ) as stream:
                    if (
                        stream.getnchannels(),
                        stream.getsampwidth(),
                        stream.getframerate(),
                    ) != (1, 2, voice.sample_rate):
                        raise ValueError(
                            "residual background must be 24 kHz mono PCM16 for alignment"
                        )
                    pcm = array.array("h")
                    pcm.frombytes(stream.readframes(stream.getnframes()))
                target = voice.sample_count
                original = len(pcm)
                if len(pcm) < target:
                    pcm.extend(array.array("h", [0]) * (target - len(pcm)))
                elif len(pcm) > target:
                    del pcm[target:]
                aligned_name = "untouched-background-aligned.wav"
                with wave.open(str(background_root / aligned_name), "wb") as stream:
                    stream.setparams((1, 2, voice.sample_rate, 0, "NONE", "not compressed"))
                    stream.writeframes(pcm.tobytes())
                aligned = describe_audio(background_root, aligned_name)
                reconstruction = reconstruction.model_copy(update={"background": aligned})
                _write_json(
                    background_root / "alignment.json",
                    {
                        "original_sample_count": original,
                        "voice_sample_count": target,
                        "delta_samples": target - original,
                        "aligned_path": aligned_name,
                        "note": "Background was padded/trimmed to the voice timeline; "
                        "one-sample rounding from Demucs/FFmpeg is expected.",
                    },
                )
                ctx.warnings.append(
                    f"Residual background was aligned by {target - original:+d} sample(s) "
                    "to the voice timeline before mixing."
                )
            try:
                source_lufs = measure_integrated_lufs(
                    source,
                    ffmpeg=ctx.config.ffmpeg,
                    timeout_seconds=ctx.config.media_timeout_seconds,
                )
            except Exception as error:
                source_lufs = -16.0
                ctx.warnings.append(
                    f"Source loudness measurement failed ({type(error).__name__}: {error}); "
                    "using the -16 LUFS delivery default."
                )
            final_audio = continuity_master(
                voice_root=voice_root,
                voice=voice,
                placements=audible_placements,
                destination=final_root,
                flat_background_root=background_root,
                flat_background=reconstruction.background,
                flat_background_gain_db=0.0,
                flat_target_i=source_lufs,
                flat_target_tp=-1.0,
                flat_voice_ratio=ctx.config.audio.voice_compression_ratio,
                ffmpeg=ctx.config.ffmpeg,
                timeout=ctx.config.media_timeout_seconds,
            )
            _write_json(
                root / "continuity-report.json",
                {
                    "review_required": True,
                    "voice_input": voice.model_dump(mode="json"),
                    "audio_output": final_audio.model_dump(mode="json"),
                    "vocal_edge_fade_ms": 35,
                    "voice_processing": (
                        f"afftdn nf={ctx.config.audio.voice_denoise_nf:g}; "
                        f"4 kHz {ctx.config.audio.voice_presence_db:g} dB; "
                        f"deesser {ctx.config.audio.voice_deess:g}; "
                        f"lowpass {ctx.config.audio.voice_lowpass_hz:g} Hz; "
                        f"flat branch {ctx.config.audio.voice_compression_ratio:g}:1 "
                        "compression"
                    ),
                    "voice_compressor": (
                        "flat branch: threshold=0.06, "
                        f"ratio={ctx.config.audio.voice_compression_ratio:g}, "
                        "attack=15ms, release=180ms, makeup=1.8"
                    ),
                    "mix_profile": "untouched_flat_background",
                    "ducking": False,
                    "background_gain_db": 0.0,
                    "background_speech_gate_db": (
                        ctx.config.audio.background_speech_gate_db if activity is not None else None
                    ),
                    "background_speech_fade_ms": ctx.config.audio.background_speech_fade_ms,
                    "original_audio_gain_db": None,
                    "background_reconstruction": "untouched-background/reconstruction.json",
                    "source_pause_gate": (
                        "master-eq/source-pause-gate/source-pause-gate.json"
                        if ctx.config.audio.source_pause_match and activity is not None
                        else None
                    ),
                    "loudness_mastering": "two-pass loudnorm on the flat sum",
                    "target_i_lufs": source_lufs,
                    "target_tp_dbtp": -1.0,
                    "caption_timing": "proportional within passage; not word-aligned",
                },
            )
            ctx.warnings.append(
                "Untouched music+room-noise bed was summed at 0 dB, with the bed "
                f"ducked {ctx.config.audio.background_speech_gate_db:g} dB under "
                "source speech to match the original's noise floor; phase/leakage "
                "and final loudness require listening review."
            )
        elif ctx.options.keep_background:
            if separated is None:
                separated = _prepare_stems()
            receipt = master_dub_mix(
                dub_root=consistency_root,
                dub_vocals=speech,
                reference_root=stems,
                reference_vocals=describe_audio(stems, "vocals.wav"),
                ambient_root=stems,
                ambient=describe_audio(stems, "ambient.wav"),
                destination=root / "master",
                constant_ambient=True,
                speech_intervals=[
                    (x["start_sample"] / 24000, x["end_sample"] / 24000) for x in audible_placements
                ],
                ffmpeg=ctx.config.ffmpeg,
            )
            ctx.warnings.append(
                "Separated ambient may retain source speech; listening is required."
            )
            voice_root, voice = (
                (consistency_root, speech)
                if source_matched
                else (root / "master", receipt.eq_match.output)
            )
            final_audio = continuity_master(
                voice_root=voice_root,
                voice=voice,
                placements=audible_placements,
                destination=final_root,
                source_matched=source_matched,
                loudness_reference=source,
                ffmpeg=ctx.config.ffmpeg,
                timeout=ctx.config.media_timeout_seconds,
                ambient_root=stems,
                ambient=describe_audio(stems, "ambient.wav"),
                original_root=stems,
                original=describe_audio(stems, "reference.wav"),
            )
            _write_json(
                root / "continuity-report.json",
                {
                    "review_required": True,
                    "voice_input": voice.model_dump(mode="json"),
                    "audio_output": final_audio.model_dump(mode="json"),
                    "vocal_edge_fade_ms": 35,
                    "voice_compressor": (
                        "threshold=0.1, ratio=1.4, attack=25ms, release=200ms"
                        if source_matched
                        else "threshold=0.06, ratio=3, attack=15ms, release=180ms, makeup=1.8"
                    ),
                    "mix_profile": "source_matched_cleaner" if source_matched else "continuity",
                    "ambient_gain_db": 0 if source_matched else 6,
                    "original_audio_gain_db": -34 if source_matched else -28,
                    "caption_timing": "proportional within passage; not word-aligned",
                },
            )
            ctx.warnings.append("A quiet original soundtrack remains audible beneath the dub.")
        else:
            eq = apply_vocal_eq_match(
                dub_root=consistency_root,
                dub_vocals=speech,
                reference_root=stems,
                reference_vocals=describe_audio(stems, "reference.wav"),
                destination=root / "master-eq",
                ffmpeg=ctx.config.ffmpeg,
            )
            receipt = loudnorm_two_pass(
                audio_root=root / "master-eq",
                audio=eq.output,
                destination=root / "master",
                ffmpeg=ctx.config.ffmpeg,
            )
            ctx.warnings.append("Background is muted for this preview.")
            voice_root, voice = root / "master-eq", eq.output
            final_audio = continuity_master(
                voice_root=voice_root,
                voice=voice,
                placements=audible_placements,
                destination=final_root,
                source_matched=False,
                ffmpeg=ctx.config.ffmpeg,
                timeout=ctx.config.media_timeout_seconds,
            )
            _write_json(
                root / "continuity-report.json",
                {
                    "review_required": True,
                    "voice_input": voice.model_dump(mode="json"),
                    "audio_output": final_audio.model_dump(mode="json"),
                    "vocal_edge_fade_ms": 35,
                    "voice_compressor": (
                        "threshold=0.06, ratio=3, attack=15ms, release=180ms, makeup=1.8"
                    ),
                    "mix_profile": "continuity",
                    "ambient_gain_db": None,
                    "original_audio_gain_db": None,
                    "caption_timing": "proportional within passage; not word-aligned",
                },
            )
        ctx.warnings.append("Caption text and approximate timing require review.")
        segmentation = ctx.data["segmentation"]
        caption_images: Path | None = None
        try:
            target_srt, source_srt, caption_images = create_local_captions(
                destination=root / "captions",
                placements=audible_placements,
                segments=[
                    segment
                    for segment, placement in zip(
                        segmentation.segments.segments, ctx.data["placements"], strict=True
                    )
                    if placement["end_sample"] > placement["start_sample"]
                ],
                source_texts=segmentation.source_texts,
                target_language=ctx.options.target_language,
                width=ctx.data["ingest"].preview_media.width,
                height=ctx.data["ingest"].preview_media.height,
                duration_seconds=ctx.data["ingest"].source.excerpt.duration_seconds,
            )
        except (ValueError, OSError) as error:
            target_srt = root / "captions" / "target-unreviewed.srt"
            source_srt = root / "captions" / "source-unreviewed.srt"
            ctx.warnings.append(
                f"Burned-in captions were skipped ({error}); the video still renders, "
                "with SRT tracks when they were written."
            )
        picture = ctx.data["job"] / ctx.data["ingest"].preview.path
        video = root / "review-dub.mp4"
        subprocess.run(
            _caption_mux_command(
                ffmpeg=ctx.config.ffmpeg,
                picture=picture,
                audio=final_root / final_audio.path,
                caption_images=caption_images,
                target_srt=target_srt,
                source_srt=source_srt,
                video=video,
                target_language=ctx.options.target_language,
                source_language=ctx.options.source_language,
            ),
            check=True,
            timeout=ctx.config.media_timeout_seconds,
        )
        media, _ = inspect_media(video, ctx.config)
        expected = ctx.data["ingest"].source.excerpt.duration_seconds
        tolerance = max(1 / media.frame_rate, 0.05)
        if abs(media.duration_seconds - expected) > tolerance:
            raise ValueError("output video duration differs from the source excerpt")
        if abs(media.audio_duration_seconds - expected) > tolerance:
            raise ValueError("output audio duration differs from the source excerpt")
        ctx.data["video"] = video
