"""Separate, reconstruct, and mix the source background for a dubbed preview.

Residual reconstruction adds the difference between the separated vocals and the
cleaned reference speech back to the instrumental stem. The receipt records any
gating and the limits of this PCM subtraction.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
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
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    write_record_new,
)
from maya_dub.config import AppConfig
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    FileAsset,
    Identifier,
    Sha256,
    Versioned,
    digest,
)
from maya_dub.media import IngestRecord, _run, inspect_media
from maya_dub.timeline import TimelineTrack
from maya_dub.video_preview import _frames

if TYPE_CHECKING:
    import numpy as np


class BackgroundMixPolicy(Contract):
    """Explicit music level and ducking; no background is enabled by default."""

    music_gain_db: Annotated[float, Field(ge=-60.0, le=12.0)] = -12.0
    ducking_enabled: bool = True
    duck_threshold: Annotated[float, Field(gt=0.0, le=1.0)] = 0.05
    duck_ratio: Annotated[float, Field(ge=1.0, le=20.0)] = 4.0
    attack_ms: Annotated[int, Field(ge=1, le=500)] = 20
    release_ms: Annotated[int, Field(ge=10, le=2000)] = 400


class BackgroundMusicPolicy(Versioned):
    """Per-job choice to keep or mute background music, with mix settings."""

    record_type: Literal["maya_background_music_policy"] = "maya_background_music_policy"
    job_id: Identifier
    source_sha256: Sha256
    music: Literal["keep", "mute"]
    gain_db: Annotated[float, Field(ge=-60.0, le=12.0)] = 0.0
    ducking: bool = False
    notes: list[str]


class BackgroundSeparation(Versioned):
    """Verified Demucs stems for one job excerpt and policy."""

    record_type: Literal["maya_background_separation"] = "maya_background_separation"
    job_id: Identifier
    source_sha256: Sha256
    policy_digest: Sha256
    model: str
    device: str
    input_audio: AudioAsset
    vocals: AudioAsset
    instrumental: AudioAsset
    demucs_version: str
    command: list[str]
    notes: list[str]


class BackgroundMixReceipt(Versioned):
    record_type: Literal["maya_background_mix"] = "maya_background_mix"
    job_id: Identifier
    request_digest: Sha256
    speech_track: FileAsset
    music_source: FileAsset
    mixed_audio: AudioAsset
    policy: BackgroundMixPolicy
    ffmpeg_version: str
    speech_only_during_silence: Literal[False] = False
    music_separated_from_source: Literal[True] = True
    listening_review_required: Literal[True] = True
    notes: list[str]


def read_timeline_track(track_root: Path) -> TimelineTrack:
    """Load either an approved-boundary or a reviewed speed-fit timeline record."""
    path = track_root / "timeline.json"
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError("timeline record must be an object")
    record_type = data.get("record_type")
    if record_type == "maya_fitted_result_timeline_track":
        from maya_dub.result_fit import FittedResultTimelineTrack

        return read_record(path, FittedResultTimelineTrack)
    if record_type == "maya_mixed_timeline_track":
        from maya_dub.timeline import MixedTimelineTrack

        return read_record(path, MixedTimelineTrack)
    if record_type == "maya_timeline_track":
        return read_record(path, TimelineTrack)
    raise ValueError("unsupported timeline record")


def write_background_policy(
    job: Path,
    music: Literal["keep", "mute"],
    *,
    gain_db: float = 0.0,
    ducking: bool = False,
    replace: bool = False,
) -> BackgroundMusicPolicy:
    """Record the user's background-music choice for a job.

    A missing policy means the previous speech-only behaviour. The record is bound to
    the ingested source so a choice cannot be applied to a different video.
    """
    ingest = read_record(job / "ingest.json", IngestRecord)
    path = job / "background-policy.json"
    if path.exists() and not replace:
        raise ValueError("background policy already exists; pass replace to change it")
    if music == "mute":
        gain_db = 0.0
        ducking = False
    policy = BackgroundMusicPolicy(
        schema_version="1.0",
        job_id=ingest.source.job_id,
        source_sha256=ingest.source.source_sha256,
        music=music,
        gain_db=gain_db,
        ducking=ducking,
        notes=[
            "Default is mute; keeping music requires source separation and review.",
            "A missing policy keeps the earlier speech-only behaviour.",
        ],
    )
    if path.exists():
        previous = job / "background-policy.previous.json"
        if previous.exists():
            previous.unlink()
        path.rename(previous)
    write_record_new(path, policy)
    return policy


def load_background_policy(job: Path) -> BackgroundMusicPolicy | None:
    path = job / "background-policy.json"
    if not path.exists():
        return None
    policy = read_record(path, BackgroundMusicPolicy)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if policy.job_id != ingest.source.job_id or policy.source_sha256 != ingest.source.source_sha256:
        raise ValueError("background policy belongs to a different job or source")
    return policy


def separate_background(
    job: Path,
    destination: Path,
    *,
    model: str = "htdemucs",
    device: str = "cpu",
    config: AppConfig,
    policy_override: BackgroundMusicPolicy | None = None,
) -> BackgroundSeparation:
    """Run Demucs on the ingested excerpt and record both stems.

    Separation is local CPU work by default. The result still needs listening review
    for residual speech and music quality.
    """
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
        raise ValueError("separation model name contains unsupported characters")
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("unsupported separation device")
    policy = policy_override or load_background_policy(job)
    if policy is None:
        raise ValueError("write a background policy before separating music")
    if policy.music == "mute":
        raise ValueError("background policy is mute; no music to separate")
    ingest = read_record(job / "ingest.json", IngestRecord)
    if policy.job_id != ingest.source.job_id or policy.source_sha256 != ingest.source.source_sha256:
        raise ValueError("background policy belongs to a different job or source")
    if describe_audio(job, ingest.excerpt_audio.path) != ingest.excerpt_audio:
        raise ValueError("ingested excerpt changed")
    if destination.exists() or destination.is_symlink():
        raise ValueError("separation destination already exists")
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "separated"
    output.mkdir()
    source = job / ingest.excerpt_audio.path
    command = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-n",
        model,
        "-d",
        device,
        "-o",
        str(output),
        str(source),
    ]
    _run(command, config.separation_timeout_seconds)
    stems = output / model / source.stem
    vocals = stems / "vocals.wav"
    instrumental = stems / "no_vocals.wav"
    for path in (vocals, instrumental):
        if not path.is_file() or path.is_symlink():
            raise ValueError("separation did not produce both expected stems")
    try:
        demucs_version = importlib.metadata.version("demucs")
    except importlib.metadata.PackageNotFoundError:
        demucs_version = "unknown"
    record = BackgroundSeparation(
        schema_version="1.0",
        job_id=ingest.source.job_id,
        source_sha256=ingest.source.source_sha256,
        policy_digest=digest(policy),
        model=model,
        device=device,
        input_audio=ingest.excerpt_audio,
        vocals=describe_audio(destination, vocals.relative_to(destination).as_posix()),
        instrumental=describe_audio(destination, instrumental.relative_to(destination).as_posix()),
        demucs_version=demucs_version,
        command=command,
        notes=[
            "Stems are estimates; the instrumental can retain speech and the vocal "
            "stem can retain music.",
            "Listen to both stems before mixing.",
        ],
    )
    write_record_new(destination / "separation.json", record)
    return record


def _version(config: AppConfig) -> str:
    result = _run([config.ffmpeg, "-version"], config.media_timeout_seconds)
    return result.stdout.splitlines()[0]


def mix_background(
    speech_root: Path,
    speech_name: str,
    music_path: Path,
    destination: Path,
    policy: BackgroundMixPolicy,
    config: AppConfig,
    *,
    job_id: str,
    request_digest: str,
) -> BackgroundMixReceipt:
    """Mix the music under the dubbed speech and write PCM plus a receipt.

    The caller must supply a speech track and a music stem derived from the same
    excerpt. This function does not separate stems and does not verify perceptual
    quality; both require review.
    """
    policy = BackgroundMixPolicy.model_validate_json(policy.model_dump_json())
    if destination.exists() or destination.is_symlink():
        raise ValueError("background mix destination already exists")
    if destination.resolve().is_relative_to(speech_root.resolve()):
        raise ValueError("background mix must not modify the speech track")
    speech = describe_audio(speech_root, speech_name)
    if speech.channels != 1 or speech.sample_width_bytes != 2:
        raise ValueError("background mix requires mono PCM16 speech")
    music = describe_audio(music_path.parent, music_path.name)
    duration = speech.sample_count / speech.sample_rate
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "mixed.wav"
    music_filter = (
        f"[0:a]aresample={speech.sample_rate},"
        f"aformat=sample_fmts=s16:channel_layouts=mono,"
        f"volume={policy.music_gain_db}dB,atrim=0:{duration},asetpts=N/SR/TB[music];"
    )
    if policy.ducking_enabled:
        mix_inputs = (
            f"[music][1:a]sidechaincompress=threshold={policy.duck_threshold}:"
            f"ratio={policy.duck_ratio}:attack={policy.attack_ms}:"
            f"release={policy.release_ms}[ducked];"
            f"[ducked][1:a]amix=inputs=2:duration=first:normalize=0"
        )
    else:
        mix_inputs = "[music][1:a]amix=inputs=2:duration=first:normalize=0"
    _run(
        [
            config.ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(music_path),
            "-i",
            str(speech_root / speech_name),
            "-filter_complex",
            (music_filter + mix_inputs + f",atrim=0:{duration},apad=whole_dur={duration}[out]"),
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(speech.sample_rate),
            "-ac",
            "1",
            str(output),
        ],
        config.media_timeout_seconds,
    )
    mixed = describe_audio(destination, "mixed.wav")
    if mixed.sample_rate != speech.sample_rate or mixed.channels != 1:
        raise ValueError("background mix changed format")
    if abs(mixed.sample_count - speech.sample_count) > 1:
        raise ValueError("background mix changed duration")
    if describe_audio(speech_root, speech_name) != speech:
        raise ValueError("speech track changed during mix")
    if describe_audio(music_path.parent, music_path.name) != music:
        raise ValueError("music stem changed during mix")
    receipt = BackgroundMixReceipt(
        schema_version="1.0",
        job_id=job_id,
        request_digest=request_digest,
        speech_track=describe_file(speech_root, speech_name),
        music_source=describe_file(music_path.parent, music_path.name),
        mixed_audio=mixed,
        policy=policy,
        ffmpeg_version=_version(config),
        notes=[
            "Music stem must come from verified source separation; it is not proof that "
            "all original speech was removed.",
            (
                "Ducking is disabled; the music keeps its measured level throughout."
                if not policy.ducking_enabled
                else "Ducking is a technical filter, not a perceptual review."
            ),
            "Review music level, intelligibility and any residual Hindi speech.",
        ],
    )
    write_record_new(destination / "receipt.json", receipt)
    return receipt


class BackgroundVideoPreview(Versioned):
    record_type: Literal["maya_background_video_preview"] = "maya_background_video_preview"
    status: Literal["diagnostic_preview_complete"] = "diagnostic_preview_complete"
    job_id: Identifier
    attempt_id: Identifier
    request_digest: Sha256
    timeline_digest: Sha256
    mix_receipt_sha256: Sha256
    input_picture: FileAsset
    video: FileAsset
    subtitles: FileAsset
    decoded_audio_samples: int
    decoded_picture_identical: Literal[True] = True
    music_under_speech: Literal[True] = True
    perceptual_sync_verified: Literal[False] = False
    content_verified: Literal[False] = False
    timing_review_required: bool


def mux_background_preview(
    job: Path,
    request_root: Path,
    track_root: Path,
    mix_root: Path,
    destination: Path,
    config: AppConfig,
) -> BackgroundVideoPreview:
    """Mux a verified background mix with the ingested excerpt picture."""
    request = validate_request_bundle(request_root)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != request.source or job.name != request.job_id:
        raise ValueError("job source differs from approved request")
    if describe_file(job, ingest.preview.path) != ingest.preview:
        raise ValueError("ingested preview changed")
    timeline = read_timeline_track(track_root)
    if timeline.request_digest != digest(request):
        raise ValueError("timeline belongs to a different request")
    if describe_audio(track_root, timeline.track.path) != timeline.track:
        raise ValueError("speech track differs from its record")
    if describe_file(track_root, timeline.subtitles.path) != timeline.subtitles:
        raise ValueError("subtitles differ from timeline record")
    receipt = read_record(mix_root / "receipt.json", BackgroundMixReceipt)
    if (
        receipt.request_digest != digest(request)
        or receipt.speech_track.sha256 != timeline.track.sha256
        or receipt.job_id != request.job_id
    ):
        raise ValueError("background mix does not belong to this request and track")
    if describe_audio(mix_root, receipt.mixed_audio.path) != receipt.mixed_audio:
        raise ValueError("mixed audio differs from its receipt")
    if receipt.mixed_audio.sample_count != timeline.track.sample_count:
        raise ValueError("mixed audio length differs from the speech timeline")
    for root in (job, request_root, track_root, mix_root):
        if destination.resolve().is_relative_to(root.resolve()):
            raise ValueError("preview output must not modify input directories")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        picture = job / ingest.preview.path
        before = _frames(picture, config)
        video = destination / "dub-preview.mp4"
        _run(
            [
                config.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-xerror",
                "-i",
                str(picture),
                "-i",
                str(mix_root / receipt.mixed_audio.path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(video),
            ],
            config.media_timeout_seconds,
        )
        metadata, _ = inspect_media(video, config)
        expected = timeline.track.duration_seconds
        tolerance = 1 / ingest.preview_media.frame_rate + 1024 / timeline.sample_rate
        if (
            abs(metadata.duration_seconds - expected) > tolerance
            or abs(metadata.audio_duration_seconds - expected) > tolerance
            or abs(metadata.video_start_seconds) > tolerance
            or abs(metadata.audio_start_seconds) > 1024 / timeline.sample_rate + 1e-6
        ):
            raise ValueError("exported stream timing exceeds tolerance")
        if _frames(video, config) != before:
            raise ValueError("export changed picture frames or timestamps")
        with tempfile.TemporaryDirectory(prefix="maya-bg-audio-") as temp:
            decoded_path = Path(temp) / "decoded.wav"
            _run(
                [
                    config.ffmpeg,
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(video),
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "pcm_s16le",
                    str(decoded_path),
                ],
                config.media_timeout_seconds,
            )
            decoded = describe_audio(Path(temp), "decoded.wav")
            if (
                decoded.sample_rate != timeline.sample_rate
                or decoded.channels != 1
                or abs(decoded.sample_count - timeline.track.sample_count) > 1024
            ):
                raise ValueError("decoded audio differs beyond AAC tolerance")
        (destination / "subtitles.en.srt").write_bytes(
            (track_root / timeline.subtitles.path).read_bytes()
        )
        subtitles = describe_file(destination, "subtitles.en.srt")
        if subtitles.sha256 != timeline.subtitles.sha256:
            raise ValueError("subtitles changed during export")
        record = BackgroundVideoPreview(
            schema_version="1.0",
            job_id=request.job_id,
            attempt_id=request.attempt_id,
            request_digest=digest(request),
            timeline_digest=digest(timeline),
            mix_receipt_sha256=describe_file(mix_root, "receipt.json").sha256,
            input_picture=ingest.preview,
            video=describe_file(destination, "dub-preview.mp4"),
            subtitles=subtitles,
            decoded_audio_samples=decoded.sample_count,
            timing_review_required=timeline.timing_review_required,
        )
        write_record_new(destination / "preview.json", record)
        return record
    except BaseException:
        (destination / "preview.json").unlink(missing_ok=True)
        raise


# Reconstruct the residual background from verified audio.


class Pcm16SampleOverflow(ValueError):
    """PCM16 output would exceed the representable range and was not published."""

    def __init__(self, clipped_samples: int, peak_pcm: int, *, what: str = "PCM16 output"):
        self.clipped_samples = clipped_samples
        self.peak_pcm = peak_pcm
        super().__init__(
            f"{what} would clip {clipped_samples} samples (peak {peak_pcm}); "
            "refusing to clamp or saturate silently"
        )


class BackgroundReconstructionOverflow(Pcm16SampleOverflow):
    """Residual reconstruction exceeded PCM16 range and no output was published."""


@dataclass(frozen=True)
class MonoPcm16:
    """One mono PCM16 WAV decoded into samples, with its file hash."""

    sample_rate: int
    samples: np.ndarray
    sha256: str

    @property
    def sample_count(self) -> int:
        return int(self.samples.size)


@dataclass(frozen=True)
class MonoPcm16Write:
    """Measured result of writing one mono PCM16 WAV."""

    sample_rate: int
    sample_count: int
    sha256: str
    peak_pcm: int
    clipped_samples: int


class UntouchedBackgroundReconstruction(Versioned):
    """Receipt for one exact residual reconstruction of the original bed."""

    record_type: Literal["maya_untouched_background_reconstruction"] = (
        "maya_untouched_background_reconstruction"
    )
    method: Literal["instrumental_plus_vocals_minus_clean_speech"] = (
        "instrumental_plus_vocals_minus_clean_speech"
    )
    vocals_sha256: Sha256
    clean_speech_sha256: Sha256
    instrumental_sha256: Sha256
    sample_rate: Annotated[int, Field(gt=0, le=384000)]
    sample_count: Annotated[int, Field(gt=0)]
    background: AudioAsset
    peak_pcm: Annotated[int, Field(ge=0, le=32768)]
    clipped_samples: Literal[0] = 0
    phase_preserving: Literal[False] = False
    speech_gate_db: Annotated[float | None, Field(ge=-80.0, le=0.0)] = None
    speech_gate_fade_ms: Annotated[float, Field(ge=0.0, le=200.0)] = 20.0
    background_gate_db: Annotated[float | None, Field(ge=-30.0, le=0.0)] = None
    background_gate_fade_ms: Annotated[float, Field(ge=0.0, le=200.0)] = 120.0
    speech_interval_count: Annotated[int, Field(ge=0)] = 0
    gated_speech_seconds: Annotated[float, Field(ge=0.0)] = 0.0
    caveats: list[str]


def read_mono_pcm16(path: Path) -> MonoPcm16:
    """Read one mono PCM16 WAV, preserving every frame and reporting its hash."""

    import numpy as np

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"audio must be a regular, non-symlink file: {path}")
    with wave.open(str(path), "rb") as stream:
        if (
            stream.getnchannels() != 1
            or stream.getsampwidth() != 2
            or stream.getcomptype() != "NONE"
        ):
            raise ValueError("audio must be mono 16-bit uncompressed PCM")
        sample_rate = stream.getframerate()
        frames = stream.readframes(stream.getnframes())
    samples = np.frombuffer(frames, dtype="<i2")
    if samples.size == 0:
        raise ValueError("audio must contain at least one PCM16 frame")
    return MonoPcm16(
        sample_rate=sample_rate,
        samples=samples,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def write_mono_pcm16(
    path: Path,
    samples: np.ndarray,
    *,
    sample_rate: int,
    what: str = "PCM16 output",
) -> MonoPcm16Write:
    """Write exact PCM16 without clamping; reject any out-of-range sample."""

    import numpy as np

    path = Path(path)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample rate must be a positive integer")
    values = np.asarray(samples)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("samples must be a nonempty one-dimensional array")
    if not np.issubdtype(values.dtype, np.integer):
        if not np.all(np.isfinite(values)) or not np.all(values == np.rint(values)):
            raise ValueError("samples must be integral PCM16 values")
    exact = values.astype(np.int64, copy=False)
    peak = int(np.max(np.abs(exact)))
    out_of_range = int(np.count_nonzero((exact < -32768) | (exact > 32767)))
    if out_of_range:
        raise Pcm16SampleOverflow(out_of_range, peak, what=what)
    if path.exists() or path.is_symlink():
        raise ValueError(f"audio destination already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(exact.astype("<i2").tobytes())
    written = read_mono_pcm16(path)
    if written.sample_count != exact.size:
        raise ValueError("written audio changed sample count")
    return MonoPcm16Write(
        sample_rate=sample_rate,
        sample_count=written.sample_count,
        sha256=written.sha256,
        peak_pcm=peak,
        clipped_samples=0,
    )


def _residual_gate(
    sample_count: int,
    sample_rate: int,
    speech_intervals: Sequence[tuple[float, float]],
    *,
    gate_db: float,
    fade_ms: float,
) -> np.ndarray:
    """Return a 1.0/attenuated envelope that suppresses residual under source speech."""

    import numpy as np

    if not math.isfinite(gate_db) or not -80.0 <= gate_db <= 0.0:
        raise ValueError("speech_gate_db must be finite and between -80 and 0 dB")
    if not math.isfinite(fade_ms) or not 0.0 <= fade_ms <= 200.0:
        raise ValueError("speech_gate_fade_ms must be finite and between 0 and 200 ms")
    gain = 10 ** (gate_db / 20.0)
    fade = max(1, round(sample_rate * fade_ms / 1000.0))
    envelope = np.ones(sample_count, dtype=np.float64)
    previous_end = 0.0
    for start, end in speech_intervals:
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < previous_end
            or start < 0
            or end <= start
            or end > sample_count / sample_rate
        ):
            raise ValueError(
                "speech intervals must be finite, ordered, non-overlapping and inside the audio"
            )
        first = max(0, round(start * sample_rate))
        last = min(sample_count, round(end * sample_rate))
        if last <= first:
            raise ValueError("speech interval is shorter than the sample resolution")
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
        previous_end = end
    return envelope


def reconstruct_untouched_background(
    vocals: Path,
    clean_speech: Path,
    instrumental: Path,
    destination: Path,
    *,
    speech_intervals: Sequence[tuple[float, float]] | None = None,
    speech_gate_db: float = -60.0,
    speech_gate_fade_ms: float = 20.0,
    background_gate_db: float | None = None,
    background_gate_fade_ms: float = 120.0,
) -> UntouchedBackgroundReconstruction:
    """Write ``untouched-background.wav`` as ``instrumental + vocals - clean_speech``.

    All three inputs must be aligned mono PCM16 with the same sample rate and
    exact sample count.  The result is rejected, not clamped, if it overflows
    PCM16.  ``destination`` is a new directory; a ``reconstruction.json``
    receipt is published beside the WAV.

    When ``speech_intervals`` is provided, the vocal residual is attenuated
    under source speech (default -60 dB) so leaked source-language speech does
    not play beneath the dub.  Outside speech, room tone remains untouched.

    ``background_gate_db`` optionally ducks the *whole* bed under source speech.
    Demucs' instrumental stem carries a bright noise floor that the residual
    gate does not touch; a gentle duck (about -6 dB) brings the bed's noise
    floor back to the original's without changing the untouched pauses.
    """

    import numpy as np

    vocals = Path(vocals)
    clean_speech = Path(clean_speech)
    instrumental = Path(instrumental)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("background reconstruction destination already exists")

    vocal_audio = read_mono_pcm16(vocals)
    clean_audio = read_mono_pcm16(clean_speech)
    instrumental_audio = read_mono_pcm16(instrumental)
    if (
        vocal_audio.sample_rate != clean_audio.sample_rate
        or vocal_audio.sample_rate != instrumental_audio.sample_rate
    ):
        raise ValueError("reconstruction inputs must have matching sample rates")
    if (
        vocal_audio.sample_count != clean_audio.sample_count
        or vocal_audio.sample_count != instrumental_audio.sample_count
    ):
        raise ValueError("reconstruction inputs must have matching sample counts")

    residual = vocal_audio.samples.astype(np.int64) - clean_audio.samples.astype(np.int64)
    gated_seconds = 0.0
    if speech_intervals:
        envelope = _residual_gate(
            vocal_audio.sample_count,
            vocal_audio.sample_rate,
            speech_intervals,
            gate_db=speech_gate_db,
            fade_ms=speech_gate_fade_ms,
        )
        residual = np.rint(residual * envelope).astype(np.int64)
        gated_seconds = sum(end - start for start, end in speech_intervals)
    background = instrumental_audio.samples.astype(np.int64) + residual
    if speech_intervals and background_gate_db is not None:
        if not math.isfinite(background_gate_db) or not -30.0 <= background_gate_db <= 0.0:
            raise ValueError("background_gate_db must be finite and between -30 and 0 dB")
        if (
            not math.isfinite(background_gate_fade_ms)
            or not 0.0 <= background_gate_fade_ms <= 200.0
        ):
            raise ValueError("background_gate_fade_ms must be finite and between 0 and 200 ms")
        bed_envelope = _residual_gate(
            vocal_audio.sample_count,
            vocal_audio.sample_rate,
            speech_intervals,
            gate_db=background_gate_db,
            fade_ms=background_gate_fade_ms,
        )
        background = np.rint(background * bed_envelope).astype(np.int64)
    peak = int(np.max(np.abs(background)))
    out_of_range = int(np.count_nonzero((background < -32768) | (background > 32767)))
    if out_of_range:
        raise BackgroundReconstructionOverflow(
            out_of_range,
            peak,
            what="residual background",
        )

    destination.mkdir(parents=False, exist_ok=False)
    output_name = "untouched-background.wav"
    written = write_mono_pcm16(
        destination / output_name,
        background,
        sample_rate=vocal_audio.sample_rate,
        what="residual background",
    )
    if written.sample_count != vocal_audio.sample_count:
        raise ValueError("reconstructed background changed sample count")
    output = describe_audio(destination, output_name)
    if output.sample_count != vocal_audio.sample_count:
        raise ValueError("reconstructed background changed sample count")
    if output.sha256 != written.sha256:
        raise ValueError("reconstructed background hash changed after writing")

    record = UntouchedBackgroundReconstruction(
        schema_version="1.0",
        vocals_sha256=vocal_audio.sha256,
        clean_speech_sha256=clean_audio.sha256,
        instrumental_sha256=instrumental_audio.sha256,
        sample_rate=vocal_audio.sample_rate,
        sample_count=vocal_audio.sample_count,
        background=output,
        peak_pcm=written.peak_pcm,
        speech_gate_db=speech_gate_db if speech_intervals else None,
        speech_gate_fade_ms=speech_gate_fade_ms,
        background_gate_db=background_gate_db if speech_intervals else None,
        background_gate_fade_ms=background_gate_fade_ms,
        speech_interval_count=len(speech_intervals or ()),
        gated_speech_seconds=round(gated_seconds, 3),
        caveats=[
            "Residual subtraction assumes clean_speech is a near-identity transform.",
            "Spectral denoisers change phase and timing, so this bed is not "
            "phase-preserving: phase_preserving is explicitly false.",
            "Residual subtraction can retain denoiser artifacts; listening review is required.",
            "When source speech intervals are supplied, the residual is attenuated "
            "under speech (default -60 dB) and untouched elsewhere; VAD is not "
            "word-aligned, so some leakage can remain outside detected speech.",
            "A background speech gate, when set, ducks the whole bed under source "
            "speech so Demucs' bright noise floor does not sit under the dub; "
            "pauses stay untouched and fades are long to avoid pumping.",
            "Overflow is rejected, never silently clamped or normalized.",
        ],
    )
    write_record_new(destination / "reconstruction.json", record)
    return record


# Public read/write helpers intentionally preserve the old module-level names
# used by callers that prefer plain functions over the dataclasses above.
read_pcm16 = read_mono_pcm16
write_pcm16 = write_mono_pcm16
