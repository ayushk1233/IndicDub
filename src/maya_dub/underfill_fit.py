"""Fit speech to source timing, project pauses, and share slack between passages."""

from __future__ import annotations

import array
import math
import re
import sys
import tempfile
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    write_record_new,
)
from maya_dub.config import AppConfig
from maya_dub.contracts import AudioAsset, Contract, Identifier, Sha256, Versioned, digest
from maya_dub.media import IngestRecord, _run
from maya_dub.result_fit import FitPlan
from maya_dub.timing import _sample_offset as _sample

DurationBand = Literal[
    "large_underfill",
    "mild_underfill",
    "sweet_spot",
    "mild_overflow",
    "heavy_overflow",
]


class VadSpan(Contract):
    """A contiguous speech span in seconds with speaker label."""

    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)
    speaker_id: str = "spk-0"


class MergedTurn(Contract):
    """A turn-level passage formed by merging micro-passages separated by < 0.5 s."""

    turn_id: str
    speaker_id: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)
    spans: list[VadSpan]
    internal_pauses_s: list[tuple[float, float]] = Field(default_factory=list)


@dataclass(frozen=True)
class DurationAction:
    """Unified 5-band under-fill / overflow decision for a single passage."""

    band: DurationBand
    ratio: float
    target_tempo: float
    prefer_variant: Literal["expanded", "primary", "compact"]
    inject_internal_pauses: bool
    pull_next_same_speaker: bool
    onset_offset_s: float
    borrow_forward_slack: bool


def merge_micro_passages(
    spans: Sequence[VadSpan],
    *,
    max_micro_gap_s: float = 0.50,
    target_min_turn_s: float = 6.0,
    max_turn_s: float = 10.5,
) -> list[MergedTurn]:
    """Merge consecutive same-speaker VAD chunks separated by < max_micro_gap_s into 6-10s turns."""
    if not spans:
        return []
    turns: list[MergedTurn] = []
    cur_spans: list[VadSpan] = [spans[0]]

    for span in spans[1:]:
        prev = cur_spans[-1]
        gap = span.start_seconds - prev.end_seconds
        cur_dur = prev.end_seconds - cur_spans[0].start_seconds
        would_dur = span.end_seconds - cur_spans[0].start_seconds
        same_speaker = span.speaker_id == prev.speaker_id
        should_merge = (
            same_speaker
            and gap < max_micro_gap_s
            and (would_dur <= max_turn_s or cur_dur < target_min_turn_s)
        )
        if should_merge:
            cur_spans.append(span)
        else:
            turns.append(_finalize_turn(len(turns) + 1, cur_spans))
            cur_spans = [span]

    turns.append(_finalize_turn(len(turns) + 1, cur_spans))
    return turns


def _finalize_turn(index: int, spans: list[VadSpan]) -> MergedTurn:
    pauses = [
        (round(spans[i].end_seconds, 3), round(spans[i + 1].start_seconds, 3))
        for i in range(len(spans) - 1)
        if spans[i + 1].start_seconds - spans[i].end_seconds >= 0.30
    ]
    return MergedTurn(
        turn_id=f"turn-{index:02d}",
        speaker_id=spans[0].speaker_id,
        start_seconds=spans[0].start_seconds,
        end_seconds=spans[-1].end_seconds,
        spans=spans,
        internal_pauses_s=pauses,
    )


def detect_internal_vad_pauses(
    spans: Sequence[VadSpan],
    *,
    min_pause_s: float = 0.30,
) -> list[float]:
    """Return durations (seconds) of internal Silero VAD pauses >= min_pause_s."""
    return [
        round(spans[i + 1].start_seconds - spans[i].end_seconds, 3)
        for i in range(len(spans) - 1)
        if spans[i + 1].start_seconds - spans[i].end_seconds >= min_pause_s
    ]


_CLAUSE_BOUNDARY_RE = re.compile(r"([.,;!?—]| - )")


def project_internal_pauses(
    text: str,
    internal_pause_durations_s: Sequence[float],
    *,
    min_tag_pause_s: float = 0.30,
    max_tag_pause_s: float = 0.45,
) -> str:
    """Map internal source pauses proportionally onto clause boundaries with [pause X.XXs] tags."""
    if not text.strip() or not internal_pause_durations_s:
        return text
    if "[pause " in text:
        return text
    matches = list(_CLAUSE_BOUNDARY_RE.finditer(text))
    # Exclude trailing sentence-ending punctuation at the very end of the string.
    interior = [m for m in matches if m.end() < len(text.rstrip()) - 1]
    if not interior:
        return text

    pauses = [p for p in internal_pause_durations_s if p >= min_tag_pause_s]
    if not pauses:
        return text
    count = min(len(pauses), len(interior))
    selected_indices: list[int] = []
    for k in range(count):
        pos = round((k + 1) * len(interior) / (count + 1)) - 1
        pos = max(0, min(len(interior) - 1, pos))
        if pos not in selected_indices:
            selected_indices.append(pos)

    out = text
    for idx, pause_s in sorted(
        zip(selected_indices, pauses[: len(selected_indices)], strict=True),
        key=lambda item: interior[item[0]].end(),
        reverse=True,
    ):
        clamped = min(max_tag_pause_s, max(min_tag_pause_s, pause_s))
        insert_at = interior[idx].end()
        out = f"{out[:insert_at]} [pause {clamped:.2f}s]{out[insert_at:]}"
    return re.sub(r"\s{2,}", " ", out).strip()


def compute_onset_offset_s(
    text: str,
    slack_s: float,
    *,
    min_offset_s: float = 0.15,
    max_offset_s: float = 0.25,
) -> float:
    """Shift short single-clause passages forward by 150-250 ms to split leftover slack."""
    if not math.isfinite(slack_s) or slack_s <= 0.30:
        return 0.0
    stripped = text.strip()
    interior = stripped[:-1] if stripped and stripped[-1] in ".!?" else stripped
    if any(ch in interior for ch in (",", ";", "—", ".", "?", "!")):
        return 0.0
    half_slack = 0.5 * slack_s
    return round(min(max_offset_s, max(min_offset_s, half_slack)), 3)


def pull_same_speaker_boundaries(
    intervals: Sequence[tuple[float, float]],
    *,
    original_starts_s: Sequence[float],
    speakers: Sequence[str],
    source_gap_had_speech: Sequence[bool],
    off_screen: Sequence[bool] | None = None,
    min_trigger_gap_s: float = 0.65,
    target_breath_gap_s: float = 0.30,
    max_drift_s: float = 0.80,
) -> list[tuple[float, float]]:
    """Pull next same-speaker passage earlier when gap > 0.65s and source had speech in gap.

    Preserves true camera thinking pauses where ``source_gap_had_speech[i]`` is False.
    """
    n = len(intervals)
    if not (len(original_starts_s) == len(speakers) == n):
        raise ValueError("intervals, original_starts_s, and speakers must match length")
    if n > 1 and len(source_gap_had_speech) != n - 1:
        raise ValueError("source_gap_had_speech must have length n - 1")

    out = list(intervals)
    for i in range(n - 1):
        cur_start, cur_end = out[i]
        next_start, next_end = out[i + 1]
        gap = next_start - cur_end
        if gap <= min_trigger_gap_s:
            continue
        if speakers[i] != speakers[i + 1]:
            continue
        if not source_gap_had_speech[i]:
            continue

        desired_next_start = cur_end + target_breath_gap_s
        is_off_screen = off_screen[i + 1] if off_screen is not None else False
        earliest_allowed = (
            cur_end + target_breath_gap_s
            if is_off_screen
            else max(cur_end + target_breath_gap_s, original_starts_s[i + 1] - max_drift_s)
        )
        new_next_start = max(earliest_allowed, desired_next_start)
        if new_next_start < next_start:
            shift = next_start - new_next_start
            out[i + 1] = (round(new_next_start, 3), round(next_end - shift, 3))
    return out


def classify_duration_ratio(
    trimmed_raw_dur_s: float,
    active_speech_s: float,
    *,
    text: str = "",
    min_slow_tempo: float = 0.93,
    max_fast_tempo: float = 1.18,
) -> DurationAction:
    """Classify ratio = trimmed_raw_dur / active_speech_s into the 5-band policy."""
    if trimmed_raw_dur_s <= 0 or active_speech_s <= 0:
        raise ValueError("durations must be positive")
    ratio = trimmed_raw_dur_s / active_speech_s
    slack_s = max(0.0, active_speech_s - trimmed_raw_dur_s)

    if ratio < 0.80:
        return DurationAction(
            band="large_underfill",
            ratio=round(ratio, 4),
            target_tempo=max(min_slow_tempo, min(1.0, ratio / 0.93)),
            prefer_variant="expanded",
            inject_internal_pauses=True,
            pull_next_same_speaker=True,
            onset_offset_s=compute_onset_offset_s(text, slack_s),
            borrow_forward_slack=False,
        )
    if ratio < 0.93:
        return DurationAction(
            band="mild_underfill",
            ratio=round(ratio, 4),
            target_tempo=round(max(min_slow_tempo, min(1.0, ratio)), 3),
            prefer_variant="primary",
            inject_internal_pauses=False,
            pull_next_same_speaker=True,
            onset_offset_s=compute_onset_offset_s(text, slack_s),
            borrow_forward_slack=False,
        )
    if ratio <= 1.00:
        return DurationAction(
            band="sweet_spot",
            ratio=round(ratio, 4),
            target_tempo=1.0,
            prefer_variant="primary",
            inject_internal_pauses=False,
            pull_next_same_speaker=False,
            onset_offset_s=0.0,
            borrow_forward_slack=False,
        )
    if ratio <= max_fast_tempo:
        return DurationAction(
            band="mild_overflow",
            ratio=round(ratio, 4),
            target_tempo=round(min(max_fast_tempo, ratio), 3),
            prefer_variant="primary",
            inject_internal_pauses=False,
            pull_next_same_speaker=False,
            onset_offset_s=0.0,
            borrow_forward_slack=True,
        )
    return DurationAction(
        band="heavy_overflow",
        ratio=round(ratio, 4),
        target_tempo=max_fast_tempo,
        prefer_variant="compact",
        inject_internal_pauses=False,
        pull_next_same_speaker=False,
        onset_offset_s=0.0,
        borrow_forward_slack=True,
    )


def plan_tempo_with_continuity(
    raw_tempos: Sequence[float],
    *,
    min_tempo: float = 0.93,
    max_tempo: float = 1.18,
    max_step: float = 0.10,
) -> list[float]:
    """Clamp tempos to [min_tempo, max_tempo] and enforce |tempo[i] - tempo[i-1]| <= max_step."""
    if min_tempo < 0.87:
        raise ValueError("min_tempo must not drop below 0.87x timing floor")
    clamped: list[float] = []
    for raw in raw_tempos:
        t = max(min_tempo, min(max_tempo, float(raw)))
        if clamped:
            prev = clamped[-1]
            t = max(prev - max_step, min(prev + max_step, t))
            t = max(min_tempo, min(max_tempo, t))
        clamped.append(round(t, 3))
    return clamped


def plan_tempo_forward(
    targets: Sequence[float],
    required: Sequence[float],
    *,
    min_tempo: float = 0.87,
    max_tempo: float = 1.23,
    max_up_step: float = 0.10,
) -> list[float]:
    """Plan tempos without dragging earlier underfill passages into acceleration.

    ``targets`` are the desired tempo per passage (the underfill target or the
    measured overflow speed). ``required`` is the minimum speed needed to keep
    that passage inside its slot. Downward changes are allowed immediately so a
    short passage can use its slow underfill target; upward changes are bounded
    by ``max_up_step`` unless a measured overflow requires a larger jump.

    A later overflow must never make an earlier underfill passage faster than
    its own target. That backward propagation was the main cause of the 1-3 s
    inter-passage gaps in the 5 December runs.
    """
    if min_tempo < 0.87:
        raise ValueError("min_tempo must not drop below 0.87x timing floor")
    if len(targets) != len(required):
        raise ValueError("targets and required must have the same length")
    if not math.isfinite(max_up_step) or max_up_step < 0:
        raise ValueError("max_up_step must be finite and nonnegative")
    planned: list[float] = []
    previous: float | None = None
    for target, floor in zip(targets, required, strict=True):
        if not math.isfinite(float(target)) or not math.isfinite(float(floor)):
            raise ValueError("tempo targets must be finite")
        floor = max(min_tempo, min(max_tempo, float(floor)))
        tempo = max(min_tempo, min(max_tempo, float(target)))
        if previous is not None and tempo > previous:
            tempo = min(tempo, previous + max_up_step)
        tempo = max(tempo, floor, min_tempo)
        tempo = min(tempo, max_tempo)
        planned.append(round(tempo, 3))
        previous = planned[-1]
    return planned


# Pad measured quiet in speech cues and assembled tracks.


@dataclass(frozen=True)
class Silence:
    start_sample: int
    length_samples: int


@dataclass(frozen=True)
class PaddedCue:
    segment_id: str
    original_seconds: float
    padded_seconds: float
    insertions: tuple[tuple[float, float], ...]


def _read(path: Path) -> tuple[array.array, int]:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("pause padding requires mono 16-bit PCM")
        rate = source.getframerate()
        data = source.readframes(source.getnframes())
    samples = array.array("h")
    samples.frombytes(data)
    return samples, rate


def _rms(chunk: array.array) -> float:
    if not chunk:
        return 0.0
    return math.sqrt(sum(value * value for value in chunk) / len(chunk)) / 32768.0


def find_internal_silences(
    samples: array.array,
    rate: int,
    *,
    threshold_dbfs: float = -40.0,
    minimum_seconds: float = 0.08,
    edge_seconds: float = 0.12,
) -> list[Silence]:
    """Return silence runs that are safe to stretch, excluding the cue edges."""
    window = max(1, int(0.01 * rate))
    minimum = max(1, int(minimum_seconds * rate))
    edge = int(edge_seconds * rate)
    threshold = 10 ** (threshold_dbfs / 20.0)
    runs: list[Silence] = []
    start = None
    for offset in range(edge, len(samples) - edge - window + 1, window):
        silent = _rms(samples[offset : offset + window]) < threshold
        if silent and start is None:
            start = offset
        elif not silent and start is not None:
            length = offset - start
            if length >= minimum:
                runs.append(Silence(start, length))
            start = None
    if start is not None:
        length = len(samples) - edge - start
        if length >= minimum:
            runs.append(Silence(start, length))
    return runs


def pad_cue(
    samples: array.array,
    rate: int,
    target_seconds: float,
    *,
    maximum_pauses: int = 4,
) -> tuple[array.array, tuple[tuple[float, float], ...]]:
    """Insert silence into the longest internal pauses until the target length."""
    target = int(round(target_seconds * rate))
    extra = target - len(samples)
    if extra <= 0:
        return samples, ()
    silences = sorted(
        find_internal_silences(samples, rate), key=lambda item: item.length_samples, reverse=True
    )[:maximum_pauses]
    if not silences:
        raise ValueError("cue has no internal pause to stretch")
    silences = sorted(silences, key=lambda item: item.start_sample)
    base, remainder = divmod(extra, len(silences))
    additions = [base + (1 if index < remainder else 0) for index in range(len(silences))]
    result = array.array("h")
    cursor = 0
    insertions = []
    for silence, addition in zip(silences, additions, strict=True):
        split = silence.start_sample + silence.length_samples // 2
        result.extend(samples[cursor:split])
        result.extend(array.array("h", [0]) * addition)
        cursor = split
        insertions.append((split / rate, addition / rate))
    result.extend(samples[cursor:])
    if len(result) != target:
        raise ValueError("pause padding did not reach the requested length")
    return result, tuple(insertions)


def pad_track(
    track: Path,
    destination: Path,
    placements: list[dict],
    slots: dict[str, float],
    *,
    trailing_gap_seconds: float = 0.5,
    maximum_pauses: int = 4,
) -> list[PaddedCue]:
    """Rebuild a speech track with short trailing gaps filled from internal pauses."""
    samples, rate = _read(track)
    if not math.isfinite(trailing_gap_seconds) or trailing_gap_seconds < 0:
        raise ValueError("trailing gap must be a finite non-negative duration")
    output = array.array("h", samples)
    report = []
    previous_end = 0
    for placement in placements:
        segment_id = placement["segment_id"]
        start = int(round(placement["cue_start_milliseconds"] * rate / 1000))
        end = int(round(placement["cue_end_milliseconds"] * rate / 1000))
        if start < previous_end or end <= start or end > len(samples):
            raise ValueError(f"{segment_id}: invalid or overlapping cue")
        if (
            segment_id not in slots
            or not math.isfinite(slots[segment_id])
            or slots[segment_id] <= 0
        ):
            raise ValueError(f"{segment_id}: invalid slot duration")
        cue = samples[start:end]
        if len(cue) > round(slots[segment_id] * rate):
            raise ValueError(f"{segment_id}: cue exceeds its slot")
        target = min(slots[segment_id] - trailing_gap_seconds, slots[segment_id])
        padded, insertions = pad_cue(cue, rate, target, maximum_pauses=maximum_pauses)
        needed = start + len(padded)
        if needed > len(output):
            raise ValueError(f"{segment_id}: padded cue exceeds the track")
        if any(samples[end:needed]):
            raise ValueError(f"{segment_id}: padding would overwrite existing audio")
        output[start:needed] = padded
        previous_end = needed
        report.append(
            PaddedCue(
                segment_id=segment_id,
                original_seconds=round(len(cue) / rate, 3),
                padded_seconds=round(len(padded) / rate, 3),
                insertions=tuple((round(at, 3), round(duration, 3)) for at, duration in insertions),
            )
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as target:
        target.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        target.writeframes(output.tobytes())
    return report


# Measure source quiet, propose pause budgets, and gate dubbed pauses

if TYPE_CHECKING:
    import numpy as np


class SourcePause(Contract):
    segment_id: Identifier
    slot_end_sample: int
    bound_sample: int
    contiguous_quiet_samples: int
    quiet_end_sample: int


class SourcePauseReport(Contract):
    record_type: Literal["maya_source_pause_measurement"] = "maya_source_pause_measurement"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    source_sha256: Sha256
    excerpt_audio_sha256: Sha256
    sample_rate: int
    channels: int
    threshold_dbfs: float
    segments: list[SourcePause]
    boundary_change_approved: Literal[False] = False
    source_speech_clearance_verified: Literal[False] = False
    human_review_required: Literal[True] = True


def _quiet_prefix(raw: Path, start: int, end: int, channels: int, threshold: int) -> int:
    """Count frames whose every channel is strictly below the amplitude threshold."""
    if not 0 <= start <= end or channels < 1 or threshold < 1:
        raise ValueError("invalid quiet measurement bounds")
    with raw.open("rb") as f:
        f.seek(start * channels * 4)
        count = 0
        while start + count < end:
            frames = min(8192, end - start - count)
            data = f.read(frames * channels * 4)
            if len(data) != frames * channels * 4:
                raise ValueError("decoded source audio is truncated")
            samples = array.array("i")
            samples.frombytes(data)
            if sys.byteorder != "little":
                samples.byteswap()
            for i in range(frames):
                if any(abs(x) >= threshold for x in samples[i * channels : (i + 1) * channels]):
                    return count + i
            count += frames
        return count


def measure_source_pauses(
    job: Path, request_root: Path, config: AppConfig, threshold_dbfs: float = -40.0
) -> SourcePauseReport:
    """Measure only within the current excerpt, never approve or apply a change."""
    if not math.isfinite(threshold_dbfs) or not -100 <= threshold_dbfs < 0:
        raise ValueError("threshold must be finite and between -100 and 0 dBFS")
    request = validate_request_bundle(request_root)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if job.name != request.job_id or ingest.source != request.source:
        raise ValueError("source job does not match approved request")
    if any(
        abs(x) > 1e-6 or not math.isfinite(x)
        for x in (
            ingest.media.container_start_seconds,
            ingest.media.video_start_seconds,
            ingest.media.audio_start_seconds,
        )
    ):
        raise ValueError("nonzero or invalid stream origin is unsupported")
    audio = ingest.excerpt_audio
    if (
        describe_file(job, ingest.source_copy.path) != ingest.source_copy
        or describe_audio(job, audio.path) != audio
    ):
        raise ValueError("source media or excerpt audio changed")
    origin = request.source.excerpt.start_seconds
    expected = _sample(request.source.excerpt.end_seconds, origin, audio.sample_rate)
    if abs(expected - audio.sample_count) > 1:
        raise ValueError("excerpt sample count differs from approved timeline")
    threshold = int((2**31) * 10 ** (threshold_dbfs / 20))
    with tempfile.TemporaryDirectory(prefix="maya-source-pause-") as temp:
        raw = Path(temp) / "excerpt.pcm"
        _run(
            [
                config.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-xerror",
                "-i",
                str(contained_file(job, audio.path)),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s32le",
                "-f",
                "s32le",
                str(raw),
            ],
            config.media_timeout_seconds,
        )
        if raw.stat().st_size != audio.sample_count * audio.channels * 4:
            raise ValueError("decoded source sample count changed")
        rows = []
        segments = request.segments.segments
        for i, segment in enumerate(segments):
            start = _sample(segment.slot_end_seconds, origin, audio.sample_rate)
            bound = (
                _sample(segments[i + 1].start_seconds, origin, audio.sample_rate)
                if i + 1 < len(segments)
                else audio.sample_count
            )
            if not 0 <= start <= bound <= audio.sample_count:
                raise ValueError("slot or next cue outside excerpt or overlapping")
            count = _quiet_prefix(raw, start, bound, audio.channels, threshold)
            rows.append(
                SourcePause(
                    segment_id=segment.segment_id,
                    slot_end_sample=start,
                    bound_sample=bound,
                    contiguous_quiet_samples=count,
                    quiet_end_sample=start + count,
                )
            )
    if (
        describe_file(job, ingest.source_copy.path) != ingest.source_copy
        or describe_audio(job, audio.path) != audio
        or validate_request_bundle(request_root) != request
        or read_record(job / "ingest.json", IngestRecord) != ingest
    ):
        raise ValueError("source inputs changed during measurement")
    return SourcePauseReport(
        request_digest=digest(request),
        source_sha256=request.source.source_sha256,
        excerpt_audio_sha256=audio.sha256,
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        threshold_dbfs=threshold_dbfs,
        segments=rows,
    )


# Apply attenuation at measured pauses in the source.


class SourcePauseGate(Versioned):
    schema_version: Literal["1.0"] = "1.0"
    record_type: Literal["maya_source_pause_gate"] = "maya_source_pause_gate"
    source: AudioAsset
    output: AudioAsset
    speech_intervals: int
    duck_db: Annotated[float, Field(ge=-30.0, le=0.0)]
    fade_ms: Annotated[float, Field(ge=1.0, le=100.0)]
    attenuated_seconds: Annotated[float, Field(ge=0.0)]
    review_required: Literal[True] = True


def _envelope(
    sample_count: int,
    sample_rate: int,
    speech_intervals: Sequence[tuple[float, float]],
    *,
    duck_db: float,
    fade_ms: float,
) -> np.ndarray:

    import numpy as np

    if not math.isfinite(duck_db) or not -30.0 <= duck_db <= 0.0:
        raise ValueError("duck_db must be finite and between -30 and 0 dB")
    if not math.isfinite(fade_ms) or not 1.0 <= fade_ms <= 100.0:
        raise ValueError("fade_ms must be finite and between 1 and 100 ms")
    duration = sample_count / sample_rate
    previous_end = 0.0
    for start, end in speech_intervals:
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < previous_end
            or start < 0
            or end <= start
            or end > duration
        ):
            raise ValueError("speech intervals must be finite, ordered and inside the audio")
        previous_end = end
    gain = 10 ** (duck_db / 20.0)
    fade = max(1, round(sample_rate * fade_ms / 1000.0))
    envelope = np.ones(sample_count, dtype=np.float64)

    def duck(start_sample: int, end_sample: int) -> None:
        first = max(0, start_sample)
        last = min(sample_count, end_sample)
        if last <= first:
            return
        ramp_in = max(0, first - fade)
        if first > ramp_in:
            envelope[ramp_in:first] = np.minimum(
                envelope[ramp_in:first],
                np.linspace(1.0, gain, first - ramp_in, endpoint=False),
            )
        envelope[first:last] = np.minimum(envelope[first:last], gain)
        ramp_out = min(sample_count, last + fade)
        if ramp_out > last:
            envelope[last:ramp_out] = np.minimum(
                envelope[last:ramp_out],
                np.linspace(gain, 1.0, ramp_out - last, endpoint=False),
            )

    previous = 0
    for start, end in speech_intervals:
        duck(previous, round(start * sample_rate))
        previous = round(end * sample_rate)
    duck(previous, sample_count)
    return envelope


def apply_source_pause_gate(
    *,
    source_root: Path,
    source: AudioAsset,
    speech_intervals: Sequence[tuple[float, float]],
    destination: Path,
    duck_db: float = -18.0,
    fade_ms: float = 20.0,
) -> SourcePauseGate:
    """Attenuate the dubbed voice in source pauses and publish a receipt."""

    import numpy as np

    source_root = Path(source_root)
    destination = Path(destination)
    if source.channels != 1 or source.sample_width_bytes != 2:
        raise ValueError("source pause gate requires mono PCM16")
    if describe_audio(source_root, source.path) != source:
        raise ValueError("source pause gate input differs from its asset record")
    if destination.exists() or destination.is_symlink():
        raise ValueError("source pause gate destination already exists")
    with wave.open(str(source_root / source.path), "rb") as stream:
        sample_rate = stream.getframerate()
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").copy()
    envelope = _envelope(
        len(pcm),
        sample_rate,
        speech_intervals,
        duck_db=duck_db,
        fade_ms=fade_ms,
    )
    output = np.rint(pcm.astype(np.float64) * envelope).astype("<i2")
    destination.mkdir(parents=False, exist_ok=False)
    output_path = destination / "voice-pause-gated.wav"
    with wave.open(str(output_path), "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(output.tobytes())
    asset = describe_audio(destination, output_path.name)
    if asset.sample_count != source.sample_count:
        raise ValueError("source pause gate changed the timeline sample count")
    speech_seconds = sum(end - start for start, end in speech_intervals)
    receipt = SourcePauseGate(
        source=source,
        output=asset,
        speech_intervals=len(speech_intervals),
        duck_db=duck_db,
        fade_ms=fade_ms,
        attenuated_seconds=round(len(pcm) / sample_rate - speech_seconds, 3),
    )
    write_record_new(destination / "source-pause-gate.json", receipt)
    return receipt


# Propose a pause budget from measured quiet.


class PauseProposalItem(Contract):
    segment_id: Identifier
    sample_rate: int
    natural_audio_samples: int
    approved_slot_samples: int
    required_extra_samples: int
    source_quiet_samples: int
    maximum_borrow_samples: int
    proposed_borrow_samples: int
    remaining_overrun_samples: int
    status: Literal["already_fits", "proposed_for_review", "insufficient_quiet"]


class PauseProposal(Contract):
    record_type: Literal["maya_pause_proposal"] = "maya_pause_proposal"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    mixed_digest: Sha256
    source_audio_sha256: Sha256
    source_pause_digest: Sha256
    source_pause: SourcePauseReport
    source_sample_rate: int
    threshold_dbfs: float
    max_borrow_seconds: Annotated[float, Field(ge=0, le=30)]
    segments: list[PauseProposalItem]
    source_speech_clearance_verified: Literal[False] = False
    boundary_change_approved: Literal[False] = False
    human_review_required: Literal[True] = True


def propose_pauses(
    plan: FitPlan, pauses: SourcePauseReport, max_borrow_seconds: float
) -> PauseProposal:
    """Compute diagnostic budgets from freshly verified reports; never alter the request."""
    import math
    from decimal import ROUND_FLOOR, Decimal

    if not math.isfinite(max_borrow_seconds) or not 0 <= max_borrow_seconds <= 30:
        raise ValueError("maximum pause borrowing must be finite and between 0 and 30 seconds")
    if pauses.request_digest != plan.request_digest or pauses.sample_rate <= 0:
        raise ValueError("pause measurements belong to a different request or sample rate")
    if len(plan.items) != len(pauses.segments):
        raise ValueError("pause and fit segment coverage differ")
    rows = []
    for item, quiet in zip(plan.items, pauses.segments, strict=True):
        if item.segment_id != quiet.segment_id or not (
            0 <= quiet.slot_end_sample <= quiet.quiet_end_sample <= quiet.bound_sample
            and quiet.quiet_end_sample - quiet.slot_end_sample == quiet.contiguous_quiet_samples
        ):
            raise ValueError("pause bounds or segment order differ")
        # Floor both conversions: never claim more time than source evidence or user cap.
        cap = int(
            (Decimal(str(max_borrow_seconds)) * item.sample_rate).to_integral_value(
                rounding=ROUND_FLOOR
            )
        )
        available = quiet.contiguous_quiet_samples * item.sample_rate // pauses.sample_rate
        allowed = min(cap, available)
        required = max(0, item.audio_samples - item.slot_samples)
        proposed = min(required, allowed)
        remaining = required - proposed
        rows.append(
            PauseProposalItem(
                segment_id=item.segment_id,
                sample_rate=item.sample_rate,
                natural_audio_samples=item.audio_samples,
                approved_slot_samples=item.slot_samples,
                required_extra_samples=required,
                source_quiet_samples=quiet.contiguous_quiet_samples,
                maximum_borrow_samples=allowed,
                proposed_borrow_samples=proposed,
                remaining_overrun_samples=remaining,
                status="already_fits"
                if required == 0
                else "insufficient_quiet"
                if remaining
                else "proposed_for_review",
            )
        )
    return PauseProposal(
        request_digest=plan.request_digest,
        mixed_digest=plan.mixed_digest,
        source_audio_sha256=pauses.excerpt_audio_sha256,
        source_pause_digest=digest(pauses),
        source_pause=pauses,
        source_sample_rate=pauses.sample_rate,
        threshold_dbfs=pauses.threshold_dbfs,
        max_borrow_seconds=max_borrow_seconds,
        segments=rows,
    )
