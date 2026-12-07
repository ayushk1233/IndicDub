"""Prepare VAD audio, measure speech, and work with original-media intervals.

Preparation records a deterministic conversion. Measurement runs the supplied
detector and records its observations. Activity and pauses are evidence for
review and do not establish speaker identity or word boundaries.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from maya_dub.bundles.io import contained_file, describe_audio, read_record, write_record_new
from maya_dub.contracts import AudioAsset, Contract, Identifier, Sha256, digest
from maya_dub.transcription import _verified_ingest


# Ingest-bound audio preparation and verification.
class DerivedVadAudio(Contract):
    """Receipt for mono 16 kHz audio made from a verified source excerpt."""

    record_type: Literal["maya_derived_vad_audio"] = "maya_derived_vad_audio"
    schema_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    source_digest: Sha256
    source_sha256: Sha256
    ingest_digest: Sha256
    excerpt_audio: AudioAsset
    original_start_seconds: float
    output: AudioAsset
    output_pcm_sha256: Sha256
    conversion: Literal["ffmpeg_mono_16000_pcm_s16le"] = "ffmpeg_mono_16000_pcm_s16le"
    ffmpeg_version: str
    review_required: Literal[True] = True


def _ffmpeg_version(ffmpeg: str, timeout_seconds: float) -> str:
    try:
        run = subprocess.run(
            [ffmpeg, "-version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("unable to inspect FFmpeg") from error
    lines = run.stdout.splitlines()
    if not lines or not lines[0].strip():
        raise ValueError("FFmpeg version is unavailable")
    return lines[0]


def _convert(source: Path, output: Path, ffmpeg: str, timeout_seconds: float) -> None:
    try:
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
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(output),
            ],
            capture_output=True,
            check=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("could not convert ingest audio for VAD") from error


def _pcm_digest(root: Path, asset: AudioAsset) -> str:
    if (asset.sample_rate, asset.channels, asset.sample_width_bytes) != (16000, 1, 2):
        raise ValueError("VAD input must be mono 16 kHz PCM16")
    hasher = hashlib.sha256()
    with wave.open(str(contained_file(root, asset.path)), "rb") as wav:
        if wav.getparams()[:4] != (1, 2, 16000, asset.sample_count):
            raise ValueError("VAD WAV header differs from asset")
        while chunk := wav.readframes(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def prepare_derived_vad_audio(
    job: Path, destination: Path, *, ffmpeg: str = "ffmpeg", timeout_seconds: float = 600.0
) -> DerivedVadAudio:
    """Create a new VAD WAV and receipt without modifying the ingested source."""
    job, destination = Path(job), Path(destination)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout must be positive and finite")
    if destination.resolve().is_relative_to(job.resolve()):
        raise ValueError("derived audio destination must be outside the job")
    source, ingest = _verified_ingest(job)
    version = _ffmpeg_version(ffmpeg, timeout_seconds)
    destination.mkdir(parents=False, exist_ok=False)
    _convert(
        contained_file(job, ingest.excerpt_audio.path),
        destination / "vad.wav",
        ffmpeg,
        timeout_seconds,
    )
    output = describe_audio(destination, "vad.wav")
    pcm_hash = _pcm_digest(destination, output)
    if (
        abs(
            output.sample_count / 16000
            - ingest.excerpt_audio.sample_count / ingest.excerpt_audio.sample_rate
        )
        > 1 / 16000
    ):
        raise ValueError("converted VAD audio duration differs from source excerpt")
    if _verified_ingest(job) != (source, ingest):
        raise ValueError("ingested source changed during conversion")
    receipt = DerivedVadAudio(
        job_id=source.job_id,
        source_digest=digest(source),
        source_sha256=source.source_sha256,
        ingest_digest=digest(ingest),
        excerpt_audio=ingest.excerpt_audio,
        original_start_seconds=source.excerpt.start_seconds,
        output=output,
        output_pcm_sha256=pcm_hash,
        ffmpeg_version=version,
    )
    write_record_new(destination / "derived-vad-audio.json", receipt)
    return receipt


def verify_derived_vad_audio(
    job: Path, derived_root: Path, *, ffmpeg: str = "ffmpeg", timeout_seconds: float = 600.0
) -> DerivedVadAudio:
    """Recheck the bound source, output and independently re-rendered PCM.

    A successful check is not evidence of detector execution or VAD accuracy.
    """
    job, derived_root = Path(job), Path(derived_root)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout must be positive and finite")
    if derived_root.resolve().is_relative_to(job.resolve()):
        raise ValueError("derived audio must be outside the job")
    receipt = read_record(derived_root / "derived-vad-audio.json", DerivedVadAudio)
    source, ingest = _verified_ingest(job)
    if (
        receipt.job_id != source.job_id
        or receipt.source_digest != digest(source)
        or receipt.source_sha256 != source.source_sha256
        or receipt.ingest_digest != digest(ingest)
        or receipt.excerpt_audio != ingest.excerpt_audio
        or receipt.original_start_seconds != source.excerpt.start_seconds
        or not receipt.ffmpeg_version
        or describe_audio(derived_root, receipt.output.path) != receipt.output
        or _pcm_digest(derived_root, receipt.output) != receipt.output_pcm_sha256
    ):
        raise ValueError("derived VAD input differs from its verified source or receipt")
    with tempfile.TemporaryDirectory(prefix="maya-vad-check-") as temporary:
        root = Path(temporary)
        _convert(
            contained_file(job, ingest.excerpt_audio.path),
            root / "check.wav",
            ffmpeg,
            timeout_seconds,
        )
        reproduced = describe_audio(root, "check.wav")
        if (
            reproduced.sample_count != receipt.output.sample_count
            or _pcm_digest(root, reproduced) != receipt.output_pcm_sha256
        ):
            raise ValueError("VAD input PCM does not match re-rendered source conversion")
    if _verified_ingest(job) != (source, ingest):
        raise ValueError("ingested source changed during verification")
    if (
        read_record(derived_root / "derived-vad-audio.json", DerivedVadAudio) != receipt
        or describe_audio(derived_root, receipt.output.path) != receipt.output
    ):
        raise ValueError("derived VAD input changed during verification")
    return receipt


# Speech intervals and pause observations.
@dataclass(frozen=True)
class Interval:
    """An interval in original-media seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.start) or not math.isfinite(self.end):
            raise ValueError("interval endpoints must be finite")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("interval must have positive duration and nonnegative start")


def _validated_activity(activity: list[Interval]) -> None:
    if any(left.end > right.start for left, right in zip(activity, activity[1:], strict=False)):
        raise ValueError("speech intervals must be ordered and nonoverlapping")


def active_speech_seconds(segment: Interval, activity: list[Interval]) -> float:
    """Sum overlap with ordered, nonoverlapping speech intervals."""
    _validated_activity(activity)
    return sum(
        max(0.0, min(segment.end, island.end) - max(segment.start, island.start))
        for island in activity
    )


def candidate_pause_cuts(
    segment: Interval, activity: list[Interval], *, minimum_pause_s: float = 0.35
) -> list[float]:
    """Suggest midpoints of internal inactive regions, without claiming phrase safety."""
    if not math.isfinite(minimum_pause_s) or minimum_pause_s <= 0:
        raise ValueError("minimum pause must be positive and finite")
    _validated_activity(activity)
    overlapping = [
        item for item in activity if item.start < segment.end and item.end > segment.start
    ]
    return [
        (left.end + right.start) / 2
        for left, right in zip(overlapping, overlapping[1:], strict=False)
        if right.start - left.end >= minimum_pause_s
        and segment.start < left.end < right.start < segment.end
    ]


# Call the supplied detector and bind its output to the input WAV.
# Callback returns sample offsets, not rounded seconds. The caller owns the model.
SpeechDetector = Callable[[Sequence[float], int], Sequence[Mapping[str, int]]]


@dataclass(frozen=True)
class SpeechActivityResult:
    """Speech intervals tied to the input waveform and detector identity."""

    audio_sha256: str
    sample_rate: int
    sample_count: int
    original_start_seconds: float
    model_identity: str
    intervals: tuple[Interval, ...]

    @property
    def original_end_seconds(self) -> float:
        return self.original_start_seconds + self.sample_count / self.sample_rate


def make_silero_detector(
    model: object,
    get_speech_timestamps: Callable[..., Any],
    *,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
) -> SpeechDetector:
    """Bind an already-loaded local Silero model; construction performs no inference.

    Invoking the returned callback performs CPU model inference. Its caller is
    responsible for the repository execution gate, model identity and offline setup.
    """
    if model is None or not callable(get_speech_timestamps):
        raise ValueError("a preloaded Silero model and timestamp function are required")
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold must be finite and between zero and one")
    settings = (min_speech_duration_ms, min_silence_duration_ms, speech_pad_ms)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in settings):
        raise ValueError("VAD duration settings must be nonnegative integers")

    def detect(samples: Sequence[float], sample_rate: int) -> Sequence[Mapping[str, int]]:
        if sample_rate != 16000:
            raise ValueError("Silero input must be 16 kHz")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Silero inference requires a local CPU torch installation") from exc
        audio = torch.tensor(samples, dtype=torch.float32, device="cpu")
        return get_speech_timestamps(
            audio,
            model,
            sampling_rate=sample_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            return_seconds=False,
        )

    return detect


def measure_speech_activity(
    audio_path: Path,
    *,
    original_start_seconds: float,
    model_identity: str,
    detector: SpeechDetector,
) -> SpeechActivityResult:
    """Measure speech intervals from mono 16 kHz PCM16 WAV in original-media time.

    The WAV is not modified. Detection is injected and can execute a model, so
    callers must obtain any required execution permission before invoking this.
    The returned intervals only indicate likely speech and require phrase review.
    """
    if not math.isfinite(original_start_seconds) or original_start_seconds < 0:
        raise ValueError("original start must be finite and nonnegative")
    if not isinstance(model_identity, str) or not model_identity.strip():
        raise ValueError("a model identity is required")
    if not callable(detector):
        raise ValueError("a speech detector is required")
    audio_path = Path(audio_path)
    if audio_path.is_symlink() or not audio_path.is_file():
        raise ValueError("audio must be a regular WAV file")
    before = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    with wave.open(str(audio_path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (
            1,
            2,
            16000,
            "NONE",
        ):
            raise ValueError("speech activity requires mono 16 kHz PCM16 WAV")
        sample_count = wav.getnframes()
        raw = wav.readframes(sample_count)
    if not sample_count or len(raw) != sample_count * 2:
        raise ValueError("WAV is empty or truncated")
    samples = array.array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    detected = detector([sample / 32768.0 for sample in samples], 16000)
    intervals = []
    previous_end = 0
    for row in detected:
        if not isinstance(row, Mapping) or set(row) != {"start", "end"}:
            raise ValueError("detector must return start/end sample pairs")
        start, end = row["start"], row["end"]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < previous_end
            or end <= start
            or end > sample_count
        ):
            raise ValueError("speech intervals must be ordered, disjoint and inside the WAV")
        intervals.append(
            Interval(original_start_seconds + start / 16000, original_start_seconds + end / 16000)
        )
        previous_end = end
    if audio_path.is_symlink() or hashlib.sha256(audio_path.read_bytes()).hexdigest() != before:
        raise ValueError("audio changed during speech activity measurement")
    return SpeechActivityResult(
        audio_sha256=before,
        sample_rate=16000,
        sample_count=sample_count,
        original_start_seconds=original_start_seconds,
        model_identity=model_identity,
        intervals=tuple(intervals),
    )


def load_local_speech_activity(attempt: Path) -> SpeechActivityResult:
    """Read speech activity saved by a local preview into its attempt directory."""
    vad = json.loads((attempt / "vad.json").read_text(encoding="utf-8"))
    return SpeechActivityResult(
        audio_sha256=vad["audio_sha256"],
        sample_rate=int(vad["sample_rate"]),
        sample_count=int(vad["sample_count"]),
        original_start_seconds=0.0,
        model_identity=str(vad["model_identity"]),
        intervals=tuple(
            Interval(float(row["start"]), float(row["end"])) for row in vad["intervals"]
        ),
    )
