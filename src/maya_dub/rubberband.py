"""Opt-in formant-preserving stretch across FFmpeg, CLI, and pyrubberband backends."""

import importlib
import math
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from maya_dub.bundles.io import contained_file, describe_audio
from maya_dub.contracts import AudioAsset

RubberbandBackend = Literal["auto", "ffmpeg", "cli", "pyrubberband"]


class RubberbandUnavailable(RuntimeError):
    """No supported Rubber Band backend can provide formant-preserving stretching."""


@dataclass(frozen=True)
class StretchResult:
    audio: AudioAsset
    tempo: float
    ffmpeg_version: str
    backend: Literal["ffmpeg", "cli", "pyrubberband"] = "ffmpeg"
    pitch_semitones: float = 0.0


def compute_pitch_correction_semitones(
    segment_f0_hz: float,
    target_f0_hz: float,
    *,
    max_shift_semitones: float = 3.0,
    deadband_semitones: float = 0.5,
) -> float:
    """Return bounded semitone shift to align an outlier segment's median F0 to target_f0_hz."""
    if (
        not math.isfinite(segment_f0_hz)
        or not math.isfinite(target_f0_hz)
        or segment_f0_hz <= 0.0
        or target_f0_hz <= 0.0
    ):
        return 0.0
    if not math.isfinite(max_shift_semitones) or max_shift_semitones < 0.0:
        raise ValueError("max_shift_semitones must be finite and non-negative")
    if not math.isfinite(deadband_semitones) or deadband_semitones < 0.0:
        raise ValueError("deadband_semitones must be finite and non-negative")
    semitones = 12.0 * math.log2(target_f0_hz / segment_f0_hz)
    if abs(semitones) <= deadband_semitones:
        return 0.0
    return max(-max_shift_semitones, min(max_shift_semitones, semitones))


def _run(arguments: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(arguments, capture_output=True, text=True, check=True, timeout=timeout)


def require_rubberband(ffmpeg: str = "ffmpeg", timeout_seconds: float = 30) -> str:
    """Require the FFmpeg rubberband filter and its formant, transient, and pitch options."""
    try:
        filters = _run([ffmpeg, "-hide_banner", "-filters"], timeout_seconds).stdout
        if not re.search(r"(?m)^\s*\S+\s+rubberband\s", filters):
            raise RubberbandUnavailable("FFmpeg rubberband filter is unavailable")
        help_result = _run([ffmpeg, "-hide_banner", "-h", "filter=rubberband"], timeout_seconds)
        help_text = help_result.stdout + help_result.stderr
        for option in ("tempo", "formant", "preserved", "transients", "crisp", "pitchq", "quality"):
            if not re.search(r"\b" + option + r"\b", help_text):
                raise RubberbandUnavailable(f"FFmpeg rubberband option {option!r} is unavailable")
        version = _run([ffmpeg, "-version"], timeout_seconds).stdout.splitlines()
        if not version:
            raise RubberbandUnavailable("FFmpeg version is unavailable")
        return version[0]
    except (OSError, subprocess.SubprocessError) as exc:
        raise RubberbandUnavailable("could not inspect FFmpeg rubberband capability") from exc


def require_rubberband_cli(rubberband_cli: str = "rubberband", timeout_seconds: float = 30) -> str:
    """Require rubberband-cli with formant, crisp transient, and fine pitch flags."""
    try:
        # Rubber Band 4.0 prints valid usage for --help but exits with status 2.
        help_result = subprocess.run(
            [rubberband_cli, "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
        if help_result.returncode not in (0, 2):
            raise RubberbandUnavailable("rubberband-cli help failed")
        help_text = help_result.stdout + help_result.stderr
        for flag in ("--tempo", "--formant", "--crisp", "--fine"):
            if flag not in help_text:
                raise RubberbandUnavailable(f"rubberband-cli option {flag!r} is unavailable")
        version_result = _run([rubberband_cli, "--version"], timeout_seconds)
        version_lines = (version_result.stdout + version_result.stderr).strip().splitlines()
        if not version_lines:
            raise RubberbandUnavailable("rubberband-cli version is unavailable")
        return version_lines[0].strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RubberbandUnavailable("rubberband-cli is unavailable") from exc


def require_pyrubberband() -> str:
    """Require optional pyrubberband package with time_stretch support."""
    try:
        pyrb = importlib.import_module("pyrubberband")
    except ImportError as exc:
        raise RubberbandUnavailable("pyrubberband package is unavailable") from exc
    if not callable(getattr(pyrb, "time_stretch", None)):
        raise RubberbandUnavailable("pyrubberband.time_stretch is unavailable")
    version = getattr(pyrb, "__version__", "installed")
    return f"pyrubberband {version}"


def detect_rubberband_backend(
    *,
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 30,
) -> tuple[Literal["ffmpeg", "cli", "pyrubberband"], str]:
    """Return the first available Rubber Band backend and its version banner."""
    checks: list[tuple[Literal["ffmpeg", "cli", "pyrubberband"], object]] = [
        ("ffmpeg", lambda: require_rubberband(ffmpeg, timeout_seconds)),
        ("cli", lambda: require_rubberband_cli(rubberband_cli, timeout_seconds)),
        ("pyrubberband", require_pyrubberband),
    ]
    errors: list[str] = []
    for name, check in checks:
        try:
            return name, check()  # type: ignore[operator]
        except RubberbandUnavailable as exc:
            errors.append(f"{name}: {exc}")
    raise RubberbandUnavailable(
        "all Rubber Band backends are unavailable (" + "; ".join(errors) + ")"
    )


def _stretch_with_pyrubberband(
    *,
    source: Path,
    output: Path,
    tempo: float,
    sample_rate: int,
    pitch_semitones: float = 0.0,
) -> None:
    import numpy as np

    pyrb = importlib.import_module("pyrubberband")
    with wave.open(str(source), "rb") as wav_in:
        raw_frames = wav_in.readframes(wav_in.getnframes())
    samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float64) / 32768.0
    rbargs = {"--formant": "", "--crisp": "5"}
    if pitch_semitones != 0.0:
        rbargs["--pitch"] = f"{pitch_semitones!r}"
    try:
        stretched = pyrb.time_stretch(
            samples,
            sample_rate,
            rate=tempo,
            rbargs=rbargs,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise RubberbandUnavailable(f"pyrubberband execution failed: {exc}") from exc
    samples_out = np.asarray(stretched, dtype=np.float64)
    if samples_out.ndim != 1 or not samples_out.size or not np.all(np.isfinite(samples_out)):
        raise ValueError("pyrubberband returned empty, non-mono, or non-finite audio")
    if np.any(samples_out < -1.0) or np.any(samples_out > 1.0):
        raise ValueError("pyrubberband output exceeds PCM range; refusing to clip")
    pcm = np.rint(samples_out * 32767.0).astype("<i2")
    with wave.open(str(output), "wb") as wav_out:
        wav_out.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wav_out.writeframes(pcm.tobytes())


def stretch_rubberband(
    *,
    audio_root: Path,
    audio: AudioAsset,
    destination: Path,
    tempo: float,
    pitch_semitones: float = 0.0,
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    backend: RubberbandBackend = "auto",
    timeout_seconds: float = 600,
) -> StretchResult:
    """Write one measured mono PCM16 candidate into a new directory.

    The returned sample count is the actual output length, not a prediction.
    The source and its asset identity remain unchanged. Fit and listening review
    are the caller's responsibility.
    """
    audio = AudioAsset.model_validate_json(audio.model_dump_json())
    if not math.isfinite(tempo) or not 0.5 <= tempo <= 2:
        raise ValueError("tempo must be finite and between 0.5 and 2")
    if not math.isfinite(pitch_semitones) or not -4.0 <= pitch_semitones <= 4.0:
        raise ValueError("pitch_semitones must be finite and between -4 and 4")
    if backend not in ("auto", "ffmpeg", "cli", "pyrubberband"):
        raise ValueError(f"unsupported rubberband backend: {backend!r}")
    if audio.channels != 1 or audio.sample_width_bytes != 2:
        raise ValueError("rubberband stretch requires mono PCM16 input")
    if destination.resolve().is_relative_to(audio_root.resolve()):
        raise ValueError("stretch output must not modify the input bundle")
    if describe_audio(audio_root, audio.path) != audio:
        raise ValueError("source audio differs from its asset record")
    source = contained_file(audio_root, audio.path)

    if backend == "auto":
        chosen_backend, version = detect_rubberband_backend(
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            timeout_seconds=min(timeout_seconds, 30.0),
        )
    elif backend == "ffmpeg":
        chosen_backend = "ffmpeg"
        version = require_rubberband(ffmpeg, min(timeout_seconds, 30.0))
    elif backend == "cli":
        chosen_backend = "cli"
        version = require_rubberband_cli(rubberband_cli, min(timeout_seconds, 30.0))
    else:
        chosen_backend = "pyrubberband"
        version = require_pyrubberband()

    destination.mkdir(parents=False, exist_ok=False)
    output = destination / "candidate.wav"
    if chosen_backend == "ffmpeg":
        pitch_clause = (
            f":pitch={2.0 ** (pitch_semitones / 12.0)!r}" if pitch_semitones != 0.0 else ""
        )
        _run(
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
                f"rubberband=tempo={tempo!r}{pitch_clause}:formant=preserved:transients=crisp:pitchq=quality",
                "-c:a",
                "pcm_s16le",
                str(output),
            ],
            timeout_seconds,
        )
    elif chosen_backend == "cli":
        cli_args = [
            rubberband_cli,
            "--tempo",
            f"{tempo!r}",
        ]
        if pitch_semitones != 0.0:
            cli_args.extend(["--pitch", f"{pitch_semitones!r}"])
        cli_args.extend(
            [
                "--formant",
                "--crisp",
                "5",
                "--fine",
                str(source),
                str(output),
            ]
        )
        _run(cli_args, timeout_seconds)
    else:
        _stretch_with_pyrubberband(
            source=source,
            output=output,
            tempo=tempo,
            sample_rate=audio.sample_rate,
            pitch_semitones=pitch_semitones,
        )

    measured = describe_audio(destination, output.name)
    if (measured.sample_rate, measured.channels, measured.sample_width_bytes) != (
        audio.sample_rate,
        audio.channels,
        audio.sample_width_bytes,
    ):
        raise ValueError("transformed audio format changed")
    if describe_audio(audio_root, audio.path) != audio:
        raise ValueError("source audio changed during stretch")
    return StretchResult(
        audio=measured,
        tempo=tempo,
        ffmpeg_version=version,
        backend=chosen_backend,
        pitch_semitones=pitch_semitones,
    )
