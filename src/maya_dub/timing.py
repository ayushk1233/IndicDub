"""Analyze sample timing and render bounded tempo adjustments."""

from __future__ import annotations

import math
import re
import subprocess
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.bundles.io import contained_file, describe_audio, write_record_new
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    Identifier,
    Interval,
    ReviewInputs,
    Sha256,
    Text,
    Versioned,
    canonical_bytes,
    digest,
)


class TimingAudioMap(Versioned):
    record_type: Literal["maya_timing_audio_map"]
    inputs_digest: Sha256
    audio: dict[Identifier, AudioAsset]


class SegmentTiming(Contract):
    segment_id: Identifier
    status: Literal["missing", "fits_source_interval", "fits_approved_pause", "overrun"]
    source_start_seconds: float
    source_speech_seconds: float
    approved_slot_seconds: float
    start_sample: int
    speech_end_sample: int
    slot_end_sample: int
    unapproved_gap_after_slot_seconds: float
    word_count: int
    slot_words_per_minute: float
    audio: AudioAsset | None = None
    proposed_end_sample: int | None = None
    generated_seconds: float | None = None
    generated_words_per_minute: float | None = None
    required_tempo_ratio: float | None = None  # Diagnostic ratio, never an applied effect.
    required_approved_pause_seconds: float | None = None
    padding_seconds: float | None = None
    overrun_seconds: float | None = None
    crosses_next_speech: bool = False
    crosses_excerpt_end: bool = False
    large_padding: bool = False


class TimingReport(Versioned):
    record_type: Literal["maya_timing_report"]
    job_id: Identifier
    source_sha256: Sha256
    inputs_digest: Sha256
    audio_map_digest: Sha256
    timeline: Interval
    sample_rate: int
    timeline_samples: int
    quantization: Literal["nearest sample, half up, relative to excerpt start"]
    gap_review_threshold_seconds: float
    status: Literal["partial", "needs_timing_review", "fits_approved_slots"]
    missing_segment_ids: list[Identifier]
    overrun_segment_ids: list[Identifier]
    large_padding_segment_ids: list[Identifier]
    segments: list[SegmentTiming]
    audio_modified: Literal[False]
    notes: list[str]


class TimingPolicy(Contract):
    sample_rate: Annotated[int, Field(ge=8000, le=192000)] = 24000
    gap_review_threshold_seconds: Annotated[float, Field(ge=0)] = 0.5


def _sample_offset(seconds: float, origin: float, rate: int) -> int:
    relative = (Decimal(str(seconds)) - Decimal(str(origin))) * rate
    return int(relative.to_integral_value(rounding=ROUND_HALF_UP))


def analyze_timing(
    inputs: ReviewInputs,
    audio_map: TimingAudioMap,
    audio_root: Path,
    policy: TimingPolicy | None = None,
) -> TimingReport:
    """Verify real audio, expose partial/overlong output, spend only approved pauses."""
    inputs = ReviewInputs.model_validate_json(canonical_bytes(inputs))
    audio_map = TimingAudioMap.model_validate_json(canonical_bytes(audio_map))
    policy = TimingPolicy.model_validate_json(canonical_bytes(policy or TimingPolicy()))
    if audio_map.inputs_digest != digest(inputs):
        raise ValueError("timing map belongs to different reviewed inputs")
    segments = inputs.segments.segments
    if set(audio_map.audio) - {segment.segment_id for segment in segments}:
        raise ValueError("timing map contains unknown segment IDs")
    if len({asset.path for asset in audio_map.audio.values()}) != len(audio_map.audio):
        raise ValueError("timing segments must have distinct audio paths")
    for asset in audio_map.audio.values():
        if describe_audio(audio_root, asset.path) != asset:
            raise ValueError("timing audio checksum/metadata differs")
        if asset.sample_rate != policy.sample_rate or asset.channels != 1:
            raise ValueError("timing requires matching sample rate and mono PCM; no resampling")

    timeline = inputs.source.excerpt
    rate = policy.sample_rate

    def offset(seconds: float) -> int:
        return _sample_offset(seconds, timeline.start_seconds, rate)

    timeline_samples = offset(timeline.end_seconds)
    texts = {item.segment_id: item.text for item in inputs.translation.translations}
    rows = []
    for index, segment in enumerate(segments):
        start, speech_end, slot_end = map(
            offset,
            (segment.start_seconds, segment.end_seconds, segment.slot_end_seconds),
        )
        if not start < speech_end <= slot_end <= timeline_samples:
            raise ValueError(
                "source interval collapses or escapes timeline at selected sample rate"
            )
        next_start = (
            offset(segments[index + 1].start_seconds) if index + 1 < len(segments) else None
        )
        boundary = next_start if next_start is not None else timeline_samples
        speech_samples, slot_samples = speech_end - start, slot_end - start
        words = len(re.findall(r"\b\w+(?:['’]\w+)*\b", texts[segment.segment_id]))
        common = dict(
            segment_id=segment.segment_id,
            source_start_seconds=segment.start_seconds,
            source_speech_seconds=speech_samples / rate,
            approved_slot_seconds=slot_samples / rate,
            start_sample=start,
            speech_end_sample=speech_end,
            slot_end_sample=slot_end,
            unapproved_gap_after_slot_seconds=max(0, boundary - slot_end) / rate,
            word_count=words,
            slot_words_per_minute=60 * words * rate / slot_samples,
        )
        audio = audio_map.audio.get(segment.segment_id)
        if audio is None:
            rows.append(SegmentTiming(**common, status="missing"))
            continue
        samples = audio.sample_count
        padding = max(0, slot_samples - samples) / rate
        status = (
            "fits_source_interval"
            if samples <= speech_samples
            else "fits_approved_pause"
            if samples <= slot_samples
            else "overrun"
        )
        rows.append(
            SegmentTiming(
                **common,
                status=status,
                audio=audio,
                proposed_end_sample=start + samples,
                generated_seconds=samples / rate,
                generated_words_per_minute=60 * words * rate / samples,
                required_tempo_ratio=max(1.0, samples / slot_samples),
                required_approved_pause_seconds=min(
                    max(0, samples - speech_samples), slot_samples - speech_samples
                )
                / rate,
                padding_seconds=padding,
                overrun_seconds=max(0, samples - slot_samples) / rate,
                crosses_next_speech=next_start is not None and start + samples > next_start,
                crosses_excerpt_end=start + samples > timeline_samples,
                large_padding=padding > policy.gap_review_threshold_seconds,
            )
        )
    missing = [row.segment_id for row in rows if row.status == "missing"]
    overrun = [row.segment_id for row in rows if row.status == "overrun"]
    gaps = [row.segment_id for row in rows if row.large_padding]
    return TimingReport(
        schema_version="1.0",
        record_type="maya_timing_report",
        job_id=inputs.job_id,
        source_sha256=inputs.source.source_sha256,
        inputs_digest=digest(inputs),
        audio_map_digest=digest(audio_map),
        timeline=timeline,
        sample_rate=rate,
        timeline_samples=timeline_samples,
        quantization="nearest sample, half up, relative to excerpt start",
        gap_review_threshold_seconds=policy.gap_review_threshold_seconds,
        status="partial"
        if missing
        else "needs_timing_review"
        if overrun or gaps
        else "fits_approved_slots",
        missing_segment_ids=missing,
        overrun_segment_ids=overrun,
        large_padding_segment_ids=gaps,
        segments=rows,
        audio_modified=False,
        notes=[
            "Diagnostic only: no audio or approved boundaries were changed or placed.",
            "Word counts/WPM and tempo ratios are measurements, not Maya duration controls.",
            "Unapproved gaps cannot be borrowed; revise boundaries and obtain review first.",
            "Full WAV duration is used; quiet intervals are not proof of removable silence.",
            "Fit does not establish words, voice quality, synchronization or synthesis provenance.",
        ],
    )


# Measure bounded per-passage tempo candidates without modifying source speech


class SpeedFitPolicy(Contract):
    """Explicit speaker-scoped limits; no speed adjustment is enabled by default."""

    enabled: Literal[True]
    speaker_scope: Text
    maximum_factor: Annotated[float, Field(gt=1.0, le=1.5)]
    factor_step: Annotated[float, Field(gt=0.0, le=0.1)]
    maximum_attempts: Annotated[int, Field(ge=1, le=20)]
    headroom_samples: Annotated[int, Field(ge=0)] = 0


class SpeedCandidate(Contract):
    factor: float
    audio: AudioAsset
    fits: bool


class SpeedFitReport(Contract):
    record_type: Literal["maya_speed_fit_report"] = "maya_speed_fit_report"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    segment_id: Identifier
    source_audio: AudioAsset
    slot_samples: Annotated[int, Field(gt=0)]
    policy: SpeedFitPolicy
    status: Literal["unchanged_fits", "candidate_fits", "needs_review"]
    candidates: list[SpeedCandidate]
    selected_candidate_index: int | None
    transformation: Literal["ffmpeg_atempo_pcm16"] = "ffmpeg_atempo_pcm16"
    ffmpeg_version: str | None
    content_verified: Literal[False] = False
    listening_verified: Literal[False] = False
    notes: list[str]


def fit_speed(
    *,
    audio_root: Path,
    audio: AudioAsset,
    request_digest: str,
    segment_id: str,
    slot_samples: int,
    policy: SpeedFitPolicy,
    destination: Path,
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 600,
) -> SpeedFitReport:
    """Measure tempo candidates against an exact budget; never cut or overwrite input.

    Callers must bind slot_samples to reviewed cue boundaries and request_digest to
    the checked request. A fitting output is merely a candidate for content and
    listening review; it is not a verified transcript or an approved final output.
    """
    # Re-parse caller-provided records rather than relying on mutable constructed values.
    audio = AudioAsset.model_validate_json(audio.model_dump_json())
    policy = SpeedFitPolicy.model_validate_json(policy.model_dump_json())
    if slot_samples <= 0 or policy.headroom_samples >= slot_samples:
        raise ValueError("invalid slot budget or headroom")
    if audio.channels != 1 or audio.sample_width_bytes != 2:
        raise ValueError("speed fit requires mono PCM16 input")
    if destination.resolve().is_relative_to(audio_root.resolve()):
        raise ValueError("speed output must not modify the input bundle")
    if describe_audio(audio_root, audio.path) != audio:
        raise ValueError("source audio differs from its asset record")

    # Validate IDs before writing any output.
    class Identity(Contract):
        request_digest: Sha256
        segment_id: Identifier

    Identity(request_digest=request_digest, segment_id=segment_id)
    effective_slot = slot_samples - policy.headroom_samples
    destination.mkdir(parents=False, exist_ok=False)
    source = contained_file(audio_root, audio.path)
    candidates: list[SpeedCandidate] = []
    version = None
    selected = None
    status: Literal["unchanged_fits", "candidate_fits", "needs_review"] = "needs_review"
    if audio.sample_count <= effective_slot:
        status = "unchanged_fits"
    else:
        ratio = audio.sample_count / effective_slot
        # Try the estimated minimum first, then increase conservatively using the
        # measured result, since atempo output is not exactly input / factor.
        if ratio <= policy.maximum_factor:
            # The millistep estimate may round above a valid, tighter ceiling.
            # Try the actual ceiling rather than declaring the passage impossible.
            factor = min(math.ceil(ratio * 1000) / 1000, policy.maximum_factor)
            result = subprocess.run(
                [ffmpeg, "-version"],
                capture_output=True,
                text=True,
                check=True,
                timeout=timeout_seconds,
            )
            version = result.stdout.splitlines()[0]
            for index in range(policy.maximum_attempts):
                name = f"candidate-{index + 1:02d}.wav"
                subprocess.run(
                    [
                        ffmpeg,
                        "-v",
                        "error",
                        "-nostdin",
                        "-n",
                        "-i",
                        str(source),
                        "-map",
                        "0:a:0",
                        "-vn",
                        "-af",
                        f"atempo={factor!r}",
                        "-c:a",
                        "pcm_s16le",
                        str(destination / name),
                    ],
                    capture_output=True,
                    check=True,
                    timeout=timeout_seconds,
                )
                measured = describe_audio(destination, name)
                if (measured.sample_rate, measured.channels, measured.sample_width_bytes) != (
                    audio.sample_rate,
                    audio.channels,
                    audio.sample_width_bytes,
                ):
                    raise ValueError("transformed audio format changed")
                if describe_audio(audio_root, audio.path) != audio:
                    raise ValueError("source audio changed during speed fit")
                fits = measured.sample_count <= effective_slot
                candidates.append(SpeedCandidate(factor=factor, audio=measured, fits=fits))
                if fits:
                    selected = index
                    status = "candidate_fits"
                    break
                next_factor = min(policy.maximum_factor, round(factor + policy.factor_step, 6))
                if next_factor <= factor:
                    break
                factor = next_factor
    report = SpeedFitReport(
        request_digest=request_digest,
        segment_id=segment_id,
        source_audio=audio,
        slot_samples=slot_samples,
        policy=policy,
        status=status,
        candidates=candidates,
        selected_candidate_index=selected,
        ffmpeg_version=version,
        notes=[
            "Fit is determined by actual output samples, not the requested tempo ratio.",
            "Transcript meaning, complete spoken words, audio quality and source cue alignment "
            "require review.",
            "Candidate selection is technical only; it is not user approval or a final dub.",
        ],
    )
    write_record_new(destination / "speed-fit.json", report)
    return report
