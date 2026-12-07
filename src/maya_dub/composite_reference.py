"""Clean 24 kHz reference formatting and composite master reference selection."""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from maya_dub.config import AppConfig
from maya_dub.contracts import Interval, TranscriptPassage
from maya_dub.media import _run
from maya_dub.qc_metrics import compute_f0_median
from maya_dub.speech_activity import Interval as SpeechActivityInterval

if TYPE_CHECKING:
    from maya_dub.draft_workflow import SpeechInterval

DEFAULT_TARGET_SAMPLE_RATE = 24000
DEFAULT_TARGET_PEAK_DBTP = -1.0
DEFAULT_MIN_WINDOW_SECONDS = 5.0
DEFAULT_MAX_WINDOW_SECONDS = 8.5
DEFAULT_TARGET_WINDOW_SECONDS = 6.5
DEFAULT_ASR_TRUST_THRESHOLD = 0.70
DEFAULT_MIN_VOCAL_SNR_DB = 6.0
DEFAULT_MIN_VOCAL_RMS_DBFS = -45.0

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_tp\"[^{}]*\}", re.DOTALL)


@dataclass(frozen=True)
class FormattedReference24k:
    """Provenance and acoustic measurements for a 24 kHz mono -1.0 dBTP reference."""

    source_path: Path
    source_sha256: str
    output_path: Path
    output_sha256: str
    sample_rate: int
    channels: int
    sample_format: Literal["pcm_s16le", "pcm_s24le"]
    sample_count: int
    duration_seconds: float
    requested_interval: Interval
    trimmed_interval: Interval
    leading_silence_trimmed_seconds: float
    trailing_silence_trimmed_seconds: float
    input_true_peak_dbtp: float
    output_true_peak_dbtp: float
    applied_gain_db: float
    processing: tuple[str, ...]


@dataclass(frozen=True)
class ReferenceWindowCandidate:
    """Candidate reference window with optional primary/fallback ASR transcripts."""

    start_seconds: float
    end_seconds: float
    primary_text: str | None = None
    fallback_text: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_seconds) or not math.isfinite(self.end_seconds):
            raise ValueError("candidate window bounds must be finite")
        if self.start_seconds < 0 or self.end_seconds <= self.start_seconds:
            raise ValueError("candidate window must have nonnegative start and positive duration")

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class CompositeCandidateScore:
    """Detailed evaluation of one candidate window for master voice cloning."""

    start_seconds: float
    end_seconds: float
    duration_seconds: float
    eligible: bool
    rejection_reason: str | None
    composite_score: float | None
    vocal_rms_dbfs: float | None
    ambient_rms_dbfs: float | None
    vocal_snr_db: float | None
    snr_score: float | None
    primary_text: str | None
    fallback_text: str | None
    asr_agreement: float | None
    f0_median_hz: float | None
    tail_f0_median_hz: float | None
    tail_f0_drop_ratio: float | None
    leading_silence_seconds: float
    prosody_score: float | None


@dataclass(frozen=True)
class CompositeReferenceSelection:
    """Composite master reference selection result across candidate voiced windows."""

    selected: CompositeCandidateScore | None
    ref_text: str | None
    ref_text_trusted: bool
    best_asr_agreement: float | None
    speaker_f0_median_hz: float | None
    speaker_rms_dbfs: float | None
    candidates: tuple[CompositeCandidateScore, ...]
    formatted_reference: FormattedReference24k | None = None


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _probe_wav(path: Path, ffprobe: str, timeout: float) -> tuple[int, int, float]:
    result = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,sample_rate,channels,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        timeout,
    )
    try:
        payload = json.loads(result.stdout)
        audio_streams = [s for s in payload.get("streams", []) if s.get("codec_type") == "audio"]
        if len(audio_streams) != 1:
            raise ValueError("input must contain exactly one audio stream")
        stream = audio_streams[0]
        sample_rate = int(stream["sample_rate"])
        channels = int(stream["channels"])
        duration_raw = stream.get("duration") or payload.get("format", {}).get("duration")
        duration = float(duration_raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid audio metadata for {path}: {exc}") from exc
    if sample_rate <= 0 or channels <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"unusable audio stream parameters in {path}")
    return sample_rate, channels, duration


def _decode_mono_f32(
    path: Path,
    ffmpeg: str,
    timeout: float,
    *,
    sample_rate: int | None = None,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
) -> array.array:
    import subprocess

    cmd = [ffmpeg, "-v", "error", "-nostdin"]
    if start_seconds is not None:
        cmd.extend(["-ss", f"{start_seconds:.9f}"])
    if duration_seconds is not None:
        cmd.extend(["-t", f"{duration_seconds:.9f}"])
    cmd.extend(["-i", str(path), "-ac", "1"])
    if sample_rate is not None:
        cmd.extend(["-ar", str(sample_rate)])
    cmd.extend(["-f", "f32le", "pipe:1"])
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"FFmpeg decode failed: {exc}") from exc
    if proc.returncode:
        stderr_text = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        raise ValueError(f"FFmpeg decode exited {proc.returncode}: {stderr_text}")
    samples = array.array("f")
    samples.frombytes(proc.stdout)
    return samples


def _measure_true_peak_dbtp(path: Path, ffmpeg: str, timeout: float) -> float:
    result = _run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(path),
            "-af",
            "loudnorm=I=-20:TP=-1:print_format=json",
            "-f",
            "null",
            "-",
        ],
        timeout,
    )
    match = _LOUDNORM_JSON_RE.search(result.stderr)
    if match is None:
        raise ValueError("FFmpeg true peak measurement did not return JSON summary")
    data = json.loads(match.group(0))
    try:
        true_peak = float(data["input_tp"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("FFmpeg true peak measurement returned invalid value") from exc
    if not math.isfinite(true_peak):
        raise ValueError("reference segment is silent or unmeasurable")
    return true_peak


def format_reference_24k(
    source_wav: Path,
    destination_wav: Path,
    *,
    interval: Interval | None = None,
    config: AppConfig | None = None,
    sample_rate: int = DEFAULT_TARGET_SAMPLE_RATE,
    sample_format: Literal["pcm_s16le", "pcm_s24le"] = "pcm_s16le",
    target_peak_dbtp: float = DEFAULT_TARGET_PEAK_DBTP,
    trim_silence: bool = True,
    silence_threshold_db: float = -60.0,
    pad_ms: float = 0.0,
    overwrite: bool = False,
) -> FormattedReference24k:
    """Format a reference segment to 24 kHz mono PCM peak-normalized to -1.0 dBTP.

    Measures true peak (dBTP) before applying a single linear gain, trims leading and
    trailing pure silence while recording exact original-timeline timestamps, and never
    modifies ``source_wav``.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if sample_format not in ("pcm_s16le", "pcm_s24le"):
        raise ValueError("sample_format must be 'pcm_s16le' or 'pcm_s24le'")
    if not math.isfinite(target_peak_dbtp) or target_peak_dbtp > 0.0 or target_peak_dbtp < -24.0:
        raise ValueError("target_peak_dbtp must be finite and within [-24.0, 0.0]")
    if not math.isfinite(silence_threshold_db) or silence_threshold_db > -10.0:
        raise ValueError("silence_threshold_db must be finite and <= -10.0")
    if not math.isfinite(pad_ms) or pad_ms < 0.0:
        raise ValueError("pad_ms must be finite and nonnegative")

    source_path = Path(source_wav).expanduser()
    destination_path = Path(destination_wav).expanduser()
    if not source_path.is_file():
        raise ValueError(f"source WAV does not exist: {source_path}")
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("destination_wav must not overwrite source_wav")
    if destination_path.exists() and not overwrite:
        raise ValueError(f"destination WAV already exists: {destination_path}")

    cfg = config or AppConfig()
    timeout = cfg.media_timeout_seconds
    source_sha256 = _sha256_file(source_path)
    _, _, source_duration = _probe_wav(source_path, cfg.ffprobe, timeout)

    if interval is None:
        requested = Interval(start_seconds=0.0, end_seconds=source_duration)
    else:
        if interval.end_seconds > source_duration + 1e-6:
            raise ValueError("requested interval extends past source WAV duration")
        requested = Interval(
            start_seconds=interval.start_seconds,
            end_seconds=min(interval.end_seconds, source_duration),
        )

    trimmed_start = requested.start_seconds
    trimmed_end = requested.end_seconds
    leading_trimmed = 0.0
    trailing_trimmed = 0.0

    if trim_silence:
        decoded = _decode_mono_f32(
            source_path,
            cfg.ffmpeg,
            timeout,
            sample_rate=sample_rate,
            start_seconds=requested.start_seconds,
            duration_seconds=requested.duration_seconds,
        )
        if not decoded:
            raise ValueError("reference segment is empty")
        threshold = 10.0 ** (silence_threshold_db / 20.0)
        first_idx = next((i for i, val in enumerate(decoded) if abs(val) > threshold), None)
        if first_idx is None:
            raise ValueError("reference segment contains only silence")
        last_idx = (
            len(decoded)
            - 1
            - next(i for i, val in enumerate(reversed(decoded)) if abs(val) > threshold)
        )
        pad_samples = round(sample_rate * pad_ms / 1000.0)
        start_idx = max(0, first_idx - pad_samples)
        end_idx = min(len(decoded), last_idx + 1 + pad_samples)
        leading_trimmed = start_idx / sample_rate
        trailing_trimmed = max(0.0, (len(decoded) - end_idx) / sample_rate)
        trimmed_start = requested.start_seconds + leading_trimmed
        trimmed_end = max(
            trimmed_start + 1.0 / sample_rate, requested.end_seconds - trailing_trimmed
        )

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination_path.parent) as tmp_dir:
        tmp_root = Path(tmp_dir)
        stage1 = tmp_root / "stage1_24k_mono.wav"
        staged_out = tmp_root / "normalized_24k_mono.wav"

        _run(
            [
                cfg.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(source_path),
                "-ss",
                f"{trimmed_start:.9f}",
                "-t",
                f"{trimmed_end - trimmed_start:.9f}",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_f32le",
                str(stage1),
            ],
            timeout,
        )
        _, _, stage1_duration = _probe_wav(stage1, cfg.ffprobe, timeout)
        input_tp = _measure_true_peak_dbtp(stage1, cfg.ffmpeg, timeout)
        gain_db = target_peak_dbtp - input_tp

        af_args = ["-af", f"volume={gain_db:.6f}dB"] if abs(gain_db) >= 1e-4 else []
        _run(
            [
                cfg.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(stage1),
                *af_args,
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                sample_format,
                str(staged_out),
            ],
            timeout,
        )
        output_tp = _measure_true_peak_dbtp(staged_out, cfg.ffmpeg, timeout)
        out_sr, out_ch, out_dur = _probe_wav(staged_out, cfg.ffprobe, timeout)
        if out_sr != sample_rate or out_ch != 1:
            raise ValueError("formatted reference did not match requested 24 kHz mono format")
        sample_count = round(out_dur * sample_rate)
        exact_duration = sample_count / sample_rate
        final_trimmed_end = min(source_duration, trimmed_start + exact_duration)
        if final_trimmed_end <= trimmed_start:
            final_trimmed_end = trimmed_start + stage1_duration
        trimmed_interval = Interval(start_seconds=trimmed_start, end_seconds=final_trimmed_end)

        if overwrite:
            os.replace(staged_out, destination_path)
        else:
            os.link(staged_out, destination_path)

    if _sha256_file(source_path) != source_sha256:
        raise ValueError("source WAV changed while formatting reference")

    output_sha256 = _sha256_file(destination_path)
    bit_label = "16-bit" if sample_format == "pcm_s16le" else "24-bit"
    processing = (
        (
            f"Sliced [{trimmed_interval.start_seconds:.6f}, {trimmed_interval.end_seconds:.6f}]s "
            f"from original WAV (sha256={source_sha256[:12]})."
        ),
        (
            f"Trimmed leading ({leading_trimmed:.3f}s) and trailing ({trailing_trimmed:.3f}s) "
            f"silence below {silence_threshold_db:.1f} dBFS."
            if trim_silence
            else "Silence trimming disabled."
        ),
        (
            f"Resampled to {sample_rate} Hz mono {bit_label} PCM; applied single linear gain "
            f"{gain_db:+.2f} dB (input {input_tp:+.2f} dBTP -> output {output_tp:+.2f} dBTP)."
        ),
        "No denoising, compression, or spectral equalization applied.",
    )
    return FormattedReference24k(
        source_path=source_path,
        source_sha256=source_sha256,
        output_path=destination_path,
        output_sha256=output_sha256,
        sample_rate=sample_rate,
        channels=1,
        sample_format=sample_format,
        sample_count=sample_count,
        duration_seconds=exact_duration,
        requested_interval=requested,
        trimmed_interval=trimmed_interval,
        leading_silence_trimmed_seconds=leading_trimmed,
        trailing_silence_trimmed_seconds=trailing_trimmed,
        input_true_peak_dbtp=input_tp,
        output_true_peak_dbtp=output_tp,
        applied_gain_db=round(gain_db, 4),
        processing=processing,
    )


def _normalize_transcript_for_agreement(text: str) -> tuple[str, list[str]]:
    normalized = unicodedata.normalize("NFC", text).casefold()
    cleaned_chars: list[str] = []
    for ch in normalized:
        category = unicodedata.category(ch)
        if category[0] in ("L", "M", "N"):
            cleaned_chars.append(ch)
        elif ch.isspace() or category[0] in ("P", "S"):
            cleaned_chars.append(" ")
    collapsed = " ".join("".join(cleaned_chars).split())
    words = collapsed.split() if collapsed else []
    compact_chars = collapsed.replace(" ", "")
    return compact_chars, words


def compute_asr_agreement(primary_text: str | None, fallback_text: str | None) -> float | None:
    """Compute normalized character/word similarity in [0.0, 1.0] across ASR transcripts."""
    if primary_text is None or fallback_text is None:
        return None
    primary_chars, primary_words = _normalize_transcript_for_agreement(primary_text)
    fallback_chars, fallback_words = _normalize_transcript_for_agreement(fallback_text)
    if not primary_chars or not fallback_chars:
        return 0.0
    char_sim = SequenceMatcher(None, primary_chars, fallback_chars).ratio()
    word_sim = SequenceMatcher(None, primary_words, fallback_words).ratio()
    return 0.5 * char_sim + 0.5 * word_sim


def _rms_linear(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    energy = sum(float(x) * float(x) for x in samples)
    return math.sqrt(energy / len(samples))


def _to_dbfs(rms: float) -> float:
    if rms <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(rms)


def _frame_rms_values(samples: Sequence[float], sr: int, frame_ms: float = 40.0) -> list[float]:
    step = max(1, round(sr * frame_ms / 1000.0))
    return [_rms_linear(samples[idx : idx + step]) for idx in range(0, len(samples), step)]


def _speaker_active_rms_dbfs(samples: Sequence[float], sr: int) -> float | None:
    frame_rms = _frame_rms_values(samples, sr)
    active = [val for val in frame_rms if val > 0.005]
    if not active:
        overall = _rms_linear(samples)
        return _to_dbfs(overall) if overall > 0.0 else None
    active.sort()
    mid = active[len(active) // 2]
    return _to_dbfs(mid)


def _leading_silence_seconds(
    samples: Sequence[float], sr: int, *, active_threshold_rms: float = 0.005
) -> float:
    frame_ms = 20.0
    step = max(1, round(sr * frame_ms / 1000.0))
    silent_frames = 0
    for idx in range(0, len(samples), step):
        if _rms_linear(samples[idx : idx + step]) > active_threshold_rms:
            break
        silent_frames += 1
    return min(len(samples), silent_frames * step) / sr


def _tail_f0_diagnostics(
    window_samples: Sequence[float],
    sr: int,
    window_f0_hz: float | None,
) -> tuple[float | None, float | None]:
    if len(window_samples) < 4096:
        return None, None
    tail_len = min(round(sr * 1.0), max(2048, len(window_samples) // 4))
    if len(window_samples) - tail_len < 2048:
        return None, None
    body = window_samples[:-tail_len]
    tail = window_samples[-tail_len:]
    body_f0 = compute_f0_median(body, sr) or window_f0_hz
    tail_f0 = compute_f0_median(tail, sr)
    if body_f0 is None or tail_f0 is None or body_f0 <= 0.0:
        return tail_f0, None
    drop_ratio = max(0.0, (body_f0 - tail_f0) / body_f0)
    return tail_f0, drop_ratio


def _collect_window_text(
    segments: Sequence[TranscriptPassage | ReferenceWindowCandidate] | None,
    start_seconds: float,
    end_seconds: float,
    *,
    field: Literal["primary", "fallback"],
) -> str | None:
    if not segments:
        return None
    parts: list[str] = []
    for seg in segments:
        seg_start = seg.start_seconds
        seg_end = seg.end_seconds
        overlap = min(end_seconds, seg_end) - max(start_seconds, seg_start)
        seg_dur = seg_end - seg_start
        if overlap <= 0.0:
            continue
        if overlap < min(0.25, 0.5 * seg_dur):
            continue
        if isinstance(seg, TranscriptPassage):
            text = seg.text
        else:
            text = seg.primary_text if field == "primary" else seg.fallback_text
        if text and text.strip():
            parts.append(text.strip())
    return " ".join(parts) if parts else None


def _coerce_candidates(
    *,
    duration_s: float,
    candidates: Sequence[ReferenceWindowCandidate | Interval | tuple[float, float]] | None,
    speech_intervals: Sequence[
        SpeechInterval | SpeechActivityInterval | Interval | tuple[float, float]
    ]
    | None,
    primary_segments: Sequence[TranscriptPassage | ReferenceWindowCandidate] | None,
    fallback_segments: Sequence[TranscriptPassage | ReferenceWindowCandidate] | None,
    min_duration_s: float,
    max_duration_s: float,
    target_duration_s: float,
    step_seconds: float,
) -> list[ReferenceWindowCandidate]:
    raw_windows: list[ReferenceWindowCandidate] = []
    if candidates is not None:
        for item in candidates:
            if isinstance(item, ReferenceWindowCandidate):
                raw_windows.append(item)
            elif isinstance(item, Interval):
                raw_windows.append(ReferenceWindowCandidate(item.start_seconds, item.end_seconds))
            else:
                raw_windows.append(ReferenceWindowCandidate(float(item[0]), float(item[1])))
    else:
        spans: list[tuple[float, float]] = []
        if speech_intervals:
            for item in speech_intervals:
                if isinstance(item, tuple):
                    s, e = float(item[0]), float(item[1])
                elif isinstance(item, SpeechActivityInterval):
                    s, e = item.start, item.end
                else:
                    s, e = item.start_seconds, item.end_seconds
                spans.append((max(0.0, s), min(duration_s, e)))
        elif primary_segments:
            for seg in primary_segments:
                spans.append((max(0.0, seg.start_seconds), min(duration_s, seg.end_seconds)))
        else:
            spans.append((0.0, duration_s))

        for span_start, span_end in spans:
            span_dur = span_end - span_start
            if span_dur < min_duration_s - 1e-6:
                continue
            if span_dur <= max_duration_s + 1e-6:
                raw_windows.append(ReferenceWindowCandidate(span_start, span_end))
                continue
            cursor = span_start
            seen_starts: set[float] = set()
            while cursor + target_duration_s <= span_end + 1e-6:
                end_t = min(span_end, cursor + target_duration_s)
                if end_t - cursor >= min_duration_s - 1e-6:
                    key = round(cursor, 6)
                    if key not in seen_starts:
                        raw_windows.append(ReferenceWindowCandidate(cursor, end_t))
                        seen_starts.add(key)
                cursor += step_seconds
            tail_start = max(span_start, span_end - target_duration_s)
            if (
                span_end - tail_start >= min_duration_s - 1e-6
                and round(tail_start, 6) not in seen_starts
            ):
                raw_windows.append(ReferenceWindowCandidate(tail_start, span_end))

    resolved: list[ReferenceWindowCandidate] = []
    for cand in raw_windows:
        p_text = cand.primary_text
        if p_text is None:
            p_text = _collect_window_text(
                primary_segments, cand.start_seconds, cand.end_seconds, field="primary"
            )
        f_text = cand.fallback_text
        if f_text is None:
            f_text = _collect_window_text(
                fallback_segments, cand.start_seconds, cand.end_seconds, field="fallback"
            )
        if f_text is None and primary_segments is not None:
            f_text = _collect_window_text(
                primary_segments, cand.start_seconds, cand.end_seconds, field="fallback"
            )
        resolved.append(
            ReferenceWindowCandidate(
                start_seconds=cand.start_seconds,
                end_seconds=cand.end_seconds,
                primary_text=p_text,
                fallback_text=f_text,
            )
        )
    return resolved


def select_composite_reference(
    vocals_wav: Path,
    *,
    ambient_wav: Path | None = None,
    candidates: Sequence[ReferenceWindowCandidate | Interval | tuple[float, float]] | None = None,
    speech_intervals: Sequence[
        SpeechInterval | SpeechActivityInterval | Interval | tuple[float, float]
    ]
    | None = None,
    primary_segments: Sequence[TranscriptPassage | ReferenceWindowCandidate] | None = None,
    fallback_segments: Sequence[TranscriptPassage | ReferenceWindowCandidate] | None = None,
    min_duration_s: float = DEFAULT_MIN_WINDOW_SECONDS,
    max_duration_s: float = DEFAULT_MAX_WINDOW_SECONDS,
    target_duration_s: float = DEFAULT_TARGET_WINDOW_SECONDS,
    step_seconds: float = 1.0,
    min_vocal_snr_db: float = DEFAULT_MIN_VOCAL_SNR_DB,
    min_vocal_rms_dbfs: float = DEFAULT_MIN_VOCAL_RMS_DBFS,
    asr_trust_threshold: float = DEFAULT_ASR_TRUST_THRESHOLD,
    output_wav: Path | None = None,
    config: AppConfig | None = None,
) -> CompositeReferenceSelection:
    """Score candidate voiced windows by Vocal SNR, ASR Agreement, and Prosody Stability."""
    if not all(
        math.isfinite(val)
        for val in (
            min_duration_s,
            max_duration_s,
            target_duration_s,
            step_seconds,
            min_vocal_snr_db,
            min_vocal_rms_dbfs,
            asr_trust_threshold,
        )
    ):
        raise ValueError("selection parameters must be finite")
    if not (0.0 < min_duration_s <= target_duration_s <= max_duration_s):
        raise ValueError("window durations must satisfy 0 < min <= target <= max")
    if step_seconds <= 0.0:
        raise ValueError("step_seconds must be positive")
    if not 0.0 <= asr_trust_threshold <= 1.0:
        raise ValueError("asr_trust_threshold must be within [0.0, 1.0]")

    vocals_path = Path(vocals_wav).expanduser()
    if not vocals_path.is_file():
        raise ValueError(f"vocals WAV does not exist: {vocals_path}")

    cfg = config or AppConfig()
    timeout = cfg.media_timeout_seconds
    vocals_sr, _, vocals_dur = _probe_wav(vocals_path, cfg.ffprobe, timeout)
    vocals_samples = _decode_mono_f32(vocals_path, cfg.ffmpeg, timeout, sample_rate=vocals_sr)
    if not vocals_samples:
        raise ValueError("vocals WAV decoded to empty audio")

    ambient_samples: array.array | None = None
    if ambient_wav is not None:
        ambient_path = Path(ambient_wav).expanduser()
        if not ambient_path.is_file():
            raise ValueError(f"ambient WAV does not exist: {ambient_path}")
        _, _, ambient_dur = _probe_wav(ambient_path, cfg.ffprobe, timeout)
        if ambient_dur + 0.05 < vocals_dur:
            raise ValueError("ambient WAV is shorter than vocals WAV")
        ambient_samples = _decode_mono_f32(ambient_path, cfg.ffmpeg, timeout, sample_rate=vocals_sr)

    speaker_f0_hz = compute_f0_median(vocals_samples, vocals_sr)
    speaker_rms_dbfs = _speaker_active_rms_dbfs(vocals_samples, vocals_sr)

    resolved_candidates = _coerce_candidates(
        duration_s=vocals_dur,
        candidates=candidates,
        speech_intervals=speech_intervals,
        primary_segments=primary_segments,
        fallback_segments=fallback_segments,
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
        target_duration_s=target_duration_s,
        step_seconds=step_seconds,
    )

    scored: list[CompositeCandidateScore] = []
    for cand in resolved_candidates:
        dur = cand.duration_seconds
        if cand.end_seconds > vocals_dur + 1e-4:
            scored.append(
                CompositeCandidateScore(
                    start_seconds=cand.start_seconds,
                    end_seconds=cand.end_seconds,
                    duration_seconds=dur,
                    eligible=False,
                    rejection_reason="window_exceeds_audio_duration",
                    composite_score=None,
                    vocal_rms_dbfs=None,
                    ambient_rms_dbfs=None,
                    vocal_snr_db=None,
                    snr_score=None,
                    primary_text=cand.primary_text,
                    fallback_text=cand.fallback_text,
                    asr_agreement=compute_asr_agreement(cand.primary_text, cand.fallback_text),
                    f0_median_hz=None,
                    tail_f0_median_hz=None,
                    tail_f0_drop_ratio=None,
                    leading_silence_seconds=0.0,
                    prosody_score=None,
                )
            )
            continue

        if dur < min_duration_s - 1e-6 or dur > max_duration_s + 1e-6:
            scored.append(
                CompositeCandidateScore(
                    start_seconds=cand.start_seconds,
                    end_seconds=cand.end_seconds,
                    duration_seconds=dur,
                    eligible=False,
                    rejection_reason="duration_out_of_range",
                    composite_score=None,
                    vocal_rms_dbfs=None,
                    ambient_rms_dbfs=None,
                    vocal_snr_db=None,
                    snr_score=None,
                    primary_text=cand.primary_text,
                    fallback_text=cand.fallback_text,
                    asr_agreement=compute_asr_agreement(cand.primary_text, cand.fallback_text),
                    f0_median_hz=None,
                    tail_f0_median_hz=None,
                    tail_f0_drop_ratio=None,
                    leading_silence_seconds=0.0,
                    prosody_score=None,
                )
            )
            continue

        s_idx = max(0, round(cand.start_seconds * vocals_sr))
        e_idx = min(len(vocals_samples), round(cand.end_seconds * vocals_sr))
        win_vocals = vocals_samples[s_idx:e_idx]
        vocal_rms = _rms_linear(win_vocals)
        vocal_rms_dbfs = _to_dbfs(vocal_rms)
        asr_agreement = compute_asr_agreement(cand.primary_text, cand.fallback_text)
        leading_silence_s = _leading_silence_seconds(win_vocals, vocals_sr)

        ambient_rms_dbfs: float | None = None
        vocal_snr_db: float | None = None
        snr_score: float | None = None
        if ambient_samples is not None:
            win_ambient = ambient_samples[s_idx:e_idx]
            ambient_rms = _rms_linear(win_ambient)
            ambient_rms_dbfs = _to_dbfs(ambient_rms)
            if vocal_rms <= 0.0:
                vocal_snr_db = float("-inf")
            elif ambient_rms <= 1e-9:
                vocal_snr_db = 60.0
            else:
                vocal_snr_db = 20.0 * math.log10(vocal_rms / ambient_rms)
            if not math.isfinite(vocal_snr_db) or vocal_snr_db < min_vocal_snr_db:
                snr_score = 0.0
            else:
                snr_score = min(1.0, max(0.0, (vocal_snr_db - min_vocal_snr_db) / 24.0))

        if not math.isfinite(vocal_rms_dbfs) or vocal_rms_dbfs < min_vocal_rms_dbfs:
            scored.append(
                CompositeCandidateScore(
                    start_seconds=cand.start_seconds,
                    end_seconds=cand.end_seconds,
                    duration_seconds=dur,
                    eligible=False,
                    rejection_reason="silent_or_very_low_vocals",
                    composite_score=None,
                    vocal_rms_dbfs=vocal_rms_dbfs if math.isfinite(vocal_rms_dbfs) else None,
                    ambient_rms_dbfs=(
                        ambient_rms_dbfs
                        if ambient_rms_dbfs is not None and math.isfinite(ambient_rms_dbfs)
                        else None
                    ),
                    vocal_snr_db=(
                        vocal_snr_db
                        if vocal_snr_db is not None and math.isfinite(vocal_snr_db)
                        else None
                    ),
                    snr_score=snr_score,
                    primary_text=cand.primary_text,
                    fallback_text=cand.fallback_text,
                    asr_agreement=asr_agreement,
                    f0_median_hz=None,
                    tail_f0_median_hz=None,
                    tail_f0_drop_ratio=None,
                    leading_silence_seconds=leading_silence_s,
                    prosody_score=None,
                )
            )
            continue

        if vocal_snr_db is not None and vocal_snr_db < min_vocal_snr_db:
            scored.append(
                CompositeCandidateScore(
                    start_seconds=cand.start_seconds,
                    end_seconds=cand.end_seconds,
                    duration_seconds=dur,
                    eligible=False,
                    rejection_reason="low_vocal_snr",
                    composite_score=None,
                    vocal_rms_dbfs=vocal_rms_dbfs,
                    ambient_rms_dbfs=(
                        ambient_rms_dbfs
                        if ambient_rms_dbfs is not None and math.isfinite(ambient_rms_dbfs)
                        else None
                    ),
                    vocal_snr_db=vocal_snr_db,
                    snr_score=snr_score,
                    primary_text=cand.primary_text,
                    fallback_text=cand.fallback_text,
                    asr_agreement=asr_agreement,
                    f0_median_hz=None,
                    tail_f0_median_hz=None,
                    tail_f0_drop_ratio=None,
                    leading_silence_seconds=leading_silence_s,
                    prosody_score=None,
                )
            )
            continue

        win_f0 = compute_f0_median(win_vocals, vocals_sr)
        tail_f0, tail_drop_ratio = _tail_f0_diagnostics(win_vocals, vocals_sr, win_f0)

        if speaker_f0_hz is not None and win_f0 is not None:
            f0_rel_err = abs(win_f0 - speaker_f0_hz) / speaker_f0_hz
            f0_score = max(0.0, 1.0 - f0_rel_err / 0.30)
        elif speaker_f0_hz is not None and win_f0 is None:
            f0_score = 0.0
        else:
            f0_score = 0.5

        if speaker_rms_dbfs is not None and math.isfinite(speaker_rms_dbfs):
            rms_diff_db = abs(vocal_rms_dbfs - speaker_rms_dbfs)
            rms_score = max(0.0, 1.0 - rms_diff_db / 12.0)
        else:
            rms_score = 0.5

        leading_speech_score = max(0.0, 1.0 - leading_silence_s / 0.5)
        if tail_drop_ratio is not None:
            tail_drop_penalty = min(1.0, max(0.0, tail_drop_ratio - 0.08) / 0.22)
        else:
            tail_drop_penalty = 0.0
        tail_stability_score = 1.0 - tail_drop_penalty

        prosody_score = (
            0.35 * f0_score
            + 0.20 * rms_score
            + 0.225 * leading_speech_score
            + 0.225 * tail_stability_score
        )

        components: list[tuple[float, float]] = [(0.30, prosody_score)]
        if snr_score is not None:
            components.append((0.35, snr_score))
        if asr_agreement is not None:
            components.append((0.35, asr_agreement))
        total_weight = sum(weight for weight, _ in components)
        composite_score = sum(weight * val for weight, val in components) / total_weight

        scored.append(
            CompositeCandidateScore(
                start_seconds=cand.start_seconds,
                end_seconds=cand.end_seconds,
                duration_seconds=dur,
                eligible=True,
                rejection_reason=None,
                composite_score=composite_score,
                vocal_rms_dbfs=vocal_rms_dbfs,
                ambient_rms_dbfs=(
                    ambient_rms_dbfs
                    if ambient_rms_dbfs is not None and math.isfinite(ambient_rms_dbfs)
                    else None
                ),
                vocal_snr_db=vocal_snr_db,
                snr_score=snr_score,
                primary_text=cand.primary_text,
                fallback_text=cand.fallback_text,
                asr_agreement=asr_agreement,
                f0_median_hz=win_f0,
                tail_f0_median_hz=tail_f0,
                tail_f0_drop_ratio=tail_drop_ratio,
                leading_silence_seconds=leading_silence_s,
                prosody_score=prosody_score,
            )
        )

    eligible = [item for item in scored if item.eligible and item.composite_score is not None]
    selected = (
        max(eligible, key=lambda item: (item.composite_score or 0.0, -item.start_seconds))
        if eligible
        else None
    )

    best_asr_agreement = selected.asr_agreement if selected is not None else None
    ref_text = selected.primary_text if selected is not None else None
    ref_text_trusted = best_asr_agreement is not None and best_asr_agreement >= asr_trust_threshold

    formatted_reference: FormattedReference24k | None = None
    if selected is not None and output_wav is not None:
        formatted_reference = format_reference_24k(
            vocals_path,
            output_wav,
            interval=Interval(
                start_seconds=selected.start_seconds, end_seconds=selected.end_seconds
            ),
            config=cfg,
        )

    return CompositeReferenceSelection(
        selected=selected,
        ref_text=ref_text,
        ref_text_trusted=ref_text_trusted,
        best_asr_agreement=best_asr_agreement,
        speaker_f0_median_hz=speaker_f0_hz,
        speaker_rms_dbfs=(
            speaker_rms_dbfs
            if speaker_rms_dbfs is not None and math.isfinite(speaker_rms_dbfs)
            else None
        ),
        candidates=tuple(scored),
        formatted_reference=formatted_reference,
    )
