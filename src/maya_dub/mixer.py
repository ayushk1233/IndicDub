"""FFmpeg-backed acoustic vocal EQ matching, dynamic ambient ducking, and -16 LUFS mastering."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from maya_dub.bundles.io import contained_file, describe_audio, write_record_new
from maya_dub.contracts import AudioAsset, Contract
from maya_dub.qc_metrics import compute_f0_median
from maya_dub.rubberband import (
    RubberbandBackend,
    compute_pitch_correction_semitones,
    stretch_rubberband,
)


class EqBandGains(Contract):
    low_db: float
    mid_db: float
    high_db: float


class EqMatchReceipt(Contract):
    record_type: Literal["maya_vocal_eq_match"] = "maya_vocal_eq_match"
    schema_version: Literal["1.0"] = "1.0"
    highpass_hz: Annotated[float, Field(ge=80.0, le=100.0)]
    band_gains_db: EqBandGains
    reference_band_energy_db: EqBandGains
    dub_band_energy_db: EqBandGains
    filter_chain: str
    ffmpeg_version: str
    output: AudioAsset


class LoudnormMeasurements(Contract):
    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    output_i: float
    output_tp: float
    output_lra: float
    output_thresh: float
    target_offset: float
    normalization_type: str


class LoudnormReceipt(Contract):
    record_type: Literal["maya_loudnorm_two_pass"] = "maya_loudnorm_two_pass"
    schema_version: Literal["1.0"] = "1.0"
    target_i_lufs: float
    target_tp_dbtp: float
    target_lra: float
    pass1: LoudnormMeasurements
    pass2: LoudnormMeasurements
    measured_input_i_lufs: float
    measured_input_tp_dbtp: float
    measured_output_i_lufs: float
    measured_output_tp_dbtp: float
    ffmpeg_version: str
    output: AudioAsset


class MasterMixReceipt(Contract):
    record_type: Literal["maya_master_dub_mix"] = "maya_master_dub_mix"
    schema_version: Literal["1.0"] = "1.0"
    dub_vocals: AudioAsset
    reference_vocals: AudioAsset
    ambient: AudioAsset
    eq_match: EqMatchReceipt
    ambient_duck_db: float
    ambient_attack_ms: float
    ambient_release_ms: float
    ducked_mix: AudioAsset
    ducked_mix_peak_pcm: Annotated[int, Field(ge=0)]
    loudnorm: LoudnormReceipt
    output: AudioAsset


class FlatBackgroundMixReceipt(Contract):
    """Exact aligned sum with no ducking, normalization or limiter."""

    record_type: Literal["maya_flat_background_mix"] = "maya_flat_background_mix"
    schema_version: Literal["1.0"] = "1.0"
    dub_vocals: AudioAsset
    background: AudioAsset
    background_gain_db: float
    method: Literal["aligned_pcm16_sum"] = "aligned_pcm16_sum"
    ducking: Literal["none"] = "none"
    normalization: Literal["none"] = "none"
    limiter: Literal["none"] = "none"
    peak_pcm: Annotated[int, Field(ge=0, le=32768)]
    clipped_samples: Literal[0] = 0
    ffmpeg_version: str
    output: AudioAsset


class FlatBackgroundMixClipping(ValueError):
    """The flat sum exceeds PCM16 range and no output was published."""

    def __init__(self, clipped_samples: int, peak_pcm: int):
        self.clipped_samples = clipped_samples
        self.peak_pcm = peak_pcm
        super().__init__(
            f"flat background mix would clip {clipped_samples} samples (peak {peak_pcm}); "
            "no limiter or normalization was applied"
        )


def _run(arguments: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            arguments,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        stderr = getattr(exc, "stderr", "") or ""
        raise ValueError(f"FFmpeg command failed: {exc} {stderr[-1000:]}".strip()) from exc


def _ffmpeg_version(ffmpeg: str, timeout_seconds: float) -> str:
    lines = _run([ffmpeg, "-version"], timeout_seconds).stdout.splitlines()
    if not lines:
        raise ValueError("FFmpeg version output is empty")
    return lines[0].strip()


def _measure_three_band_tilt_db(path: Path, sample_rate: int) -> EqBandGains:
    """Measure coarse relative low/mid/high energy shares (dB) via Hann-windowed RFFT."""
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.readframes(wav_file.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    if samples.size == 0:
        raise ValueError("cannot measure spectral tilt of empty audio")

    frame_size = 4096
    hop = 2048
    if samples.size < frame_size:
        padded = np.zeros(frame_size, dtype=np.float64)
        padded[: samples.size] = samples
        chunks = [padded]
    else:
        chunks = [
            samples[start : start + frame_size]
            for start in range(0, samples.size - frame_size + 1, hop)
        ]

    window = np.hanning(frame_size)
    power = np.zeros(frame_size // 2 + 1, dtype=np.float64)
    for chunk in chunks:
        spectrum = np.fft.rfft(chunk * window)
        power += np.abs(spectrum) ** 2
    power /= len(chunks)

    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)
    high_top = min(8000.0, 0.45 * sample_rate)
    if high_top <= 2500.0:
        mid_top = max(1200.0, 0.25 * sample_rate)
        low_mask = (freqs >= 100.0) & (freqs < 400.0)
        mid_mask = (freqs >= 400.0) & (freqs < mid_top)
        high_mask = (freqs >= mid_top) & (freqs <= high_top)
    else:
        low_mask = (freqs >= 100.0) & (freqs < 400.0)
        mid_mask = (freqs >= 400.0) & (freqs < 2500.0)
        high_mask = (freqs >= 2500.0) & (freqs <= high_top)

    low_energy = float(np.sum(power[low_mask])) if np.any(low_mask) else 0.0
    mid_energy = float(np.sum(power[mid_mask])) if np.any(mid_mask) else 0.0
    high_energy = float(np.sum(power[high_mask])) if np.any(high_mask) else 0.0
    total = low_energy + mid_energy + high_energy
    if total <= 0.0:
        return EqBandGains(low_db=0.0, mid_db=0.0, high_db=0.0)

    eps = 1e-12
    return EqBandGains(
        low_db=round(10.0 * math.log10(low_energy / total + eps), 4),
        mid_db=round(10.0 * math.log10(mid_energy / total + eps), 4),
        high_db=round(10.0 * math.log10(high_energy / total + eps), 4),
    )


def _compute_band_gains(
    reference_db: EqBandGains,
    dub_db: EqBandGains,
    *,
    tilt_strength: float,
    max_band_gain_db: float,
) -> EqBandGains:
    def clamp_gain(diff: float) -> float:
        scaled = tilt_strength * diff
        bounded = max(-max_band_gain_db, min(max_band_gain_db, scaled))
        rounded = round(bounded, 2)
        return 0.0 if abs(rounded) < 0.2 else rounded

    return EqBandGains(
        low_db=clamp_gain(reference_db.low_db - dub_db.low_db),
        mid_db=clamp_gain(reference_db.mid_db - dub_db.mid_db),
        high_db=clamp_gain(reference_db.high_db - dub_db.high_db),
    )


def apply_vocal_eq_match(
    *,
    dub_root: Path,
    dub_vocals: AudioAsset,
    reference_root: Path,
    reference_vocals: AudioAsset,
    destination: Path,
    highpass_hz: float = 85.0,
    max_band_gain_db: float = 4.0,
    tilt_strength: float = 0.6,
    denoise_noise_floor_db: float | None = None,
    deess: float = 0.0,
    lowpass_hz: float | None = None,
    presence_db: float = 0.0,
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 600,
) -> EqMatchReceipt:
    """Apply gentle high-pass filtering and bounded 3-band spectral tilt matching."""
    dub_root = Path(dub_root)
    reference_root = Path(reference_root)
    destination = Path(destination)
    dub_vocals = AudioAsset.model_validate_json(dub_vocals.model_dump_json())
    reference_vocals = AudioAsset.model_validate_json(reference_vocals.model_dump_json())

    if not math.isfinite(highpass_hz) or not 80.0 <= highpass_hz <= 100.0:
        raise ValueError("highpass_hz must be finite and between 80 and 100 Hz")
    if not math.isfinite(max_band_gain_db) or not 0.0 <= max_band_gain_db <= 6.0:
        raise ValueError("max_band_gain_db must be finite and between 0 and 6 dB")
    if not math.isfinite(tilt_strength) or not 0.0 <= tilt_strength <= 1.0:
        raise ValueError("tilt_strength must be finite and between 0 and 1")
    if denoise_noise_floor_db is not None and (
        not math.isfinite(denoise_noise_floor_db) or not -80.0 <= denoise_noise_floor_db <= -20.0
    ):
        raise ValueError("denoise_noise_floor_db must be finite and between -80 and -20 dB")
    if not math.isfinite(deess) or not 0.0 <= deess <= 1.0:
        raise ValueError("deess must be finite and between 0 and 1")
    if lowpass_hz is not None and (
        not math.isfinite(lowpass_hz) or not 6000.0 <= lowpass_hz <= 12000.0
    ):
        raise ValueError("lowpass_hz must be finite and between 6000 and 12000 Hz")
    if not math.isfinite(presence_db) or not -6.0 <= presence_db <= 0.0:
        raise ValueError("presence_db must be finite and between -6 and 0 dB")
    if dub_vocals.channels != 1 or dub_vocals.sample_width_bytes != 2:
        raise ValueError("dub_vocals must be mono PCM16 audio")
    if reference_vocals.channels != 1 or reference_vocals.sample_width_bytes != 2:
        raise ValueError("reference_vocals must be mono PCM16 audio")
    if destination.resolve().is_relative_to(
        dub_root.resolve()
    ) or destination.resolve().is_relative_to(reference_root.resolve()):
        raise ValueError("EQ destination must not modify input roots")
    if (
        describe_audio(dub_root, dub_vocals.path) != dub_vocals
        or describe_audio(reference_root, reference_vocals.path) != reference_vocals
    ):
        raise ValueError("vocal EQ input differs from its asset record")

    dub_path = contained_file(dub_root, dub_vocals.path)
    ref_path = contained_file(reference_root, reference_vocals.path)
    ref_energy = _measure_three_band_tilt_db(ref_path, reference_vocals.sample_rate)
    dub_energy = _measure_three_band_tilt_db(dub_path, dub_vocals.sample_rate)
    gains = _compute_band_gains(
        ref_energy,
        dub_energy,
        tilt_strength=tilt_strength,
        max_band_gain_db=max_band_gain_db,
    )

    high_center = min(4500.0, round(0.35 * dub_vocals.sample_rate, 1))
    filters = [f"highpass=f={highpass_hz:.1f}"]
    if denoise_noise_floor_db is not None:
        filters.append(f"afftdn=nf={denoise_noise_floor_db:.1f}:tn=1")
    for center, q_width, gain in (
        (220.0, 1.0, gains.low_db),
        (1100.0, 0.9, gains.mid_db),
        (high_center, 1.0, gains.high_db),
    ):
        if gain != 0.0:
            filters.append(f"equalizer=f={center:.1f}:t=q:w={q_width:.2f}:g={gain:.2f}")
    if presence_db != 0.0:
        filters.append(f"equalizer=f=4000.0:t=q:w=1.0:g={presence_db:.2f}")
    if deess > 0.0:
        filters.append(f"deesser=i={deess:.2f}:m=0.5:f=0.5")
    if lowpass_hz is not None:
        filters.append(f"lowpass=f={lowpass_hz:.1f}")
    filter_chain = ",".join(filters)

    version = _ffmpeg_version(ffmpeg, min(timeout_seconds, 30.0))
    destination.mkdir(parents=False, exist_ok=False)
    output_file = destination / "eq_matched.wav"
    _run(
        [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(dub_path),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            filter_chain,
            "-c:a",
            "pcm_s16le",
            str(output_file),
        ],
        timeout_seconds,
    )
    output_asset = describe_audio(destination, output_file.name)
    if (
        output_asset.sample_rate,
        output_asset.channels,
        output_asset.sample_width_bytes,
    ) != (
        dub_vocals.sample_rate,
        dub_vocals.channels,
        dub_vocals.sample_width_bytes,
    ):
        raise ValueError("EQ output audio format changed")
    if (
        describe_audio(dub_root, dub_vocals.path) != dub_vocals
        or describe_audio(reference_root, reference_vocals.path) != reference_vocals
    ):
        raise ValueError("vocal EQ input changed during processing")

    return EqMatchReceipt(
        highpass_hz=highpass_hz,
        band_gains_db=gains,
        reference_band_energy_db=ref_energy,
        dub_band_energy_db=dub_energy,
        filter_chain=filter_chain,
        ffmpeg_version=version,
        output=output_asset,
    )


def _parse_loudnorm_json(stderr_text: str) -> LoudnormMeasurements:
    matches = re.findall(r"\{[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not matches:
        raise ValueError("FFmpeg loudnorm did not emit measurement JSON")
    payload = json.loads(matches[-1])
    numeric_fields = (
        "input_i",
        "input_tp",
        "input_lra",
        "input_thresh",
        "output_i",
        "output_tp",
        "output_lra",
        "output_thresh",
        "target_offset",
    )
    parsed: dict[str, float] = {}
    for key in numeric_fields:
        value = float(payload[key])
        if not math.isfinite(value):
            raise ValueError(
                f"loudnorm produced non-finite {key}: {payload[key]!r}; audio may be silent"
            )
        parsed[key] = value
    norm_type = str(payload["normalization_type"]).strip()
    if not norm_type:
        raise ValueError("loudnorm normalization_type is empty")
    return LoudnormMeasurements(**parsed, normalization_type=norm_type)


def loudnorm_two_pass(
    *,
    audio_root: Path,
    audio: AudioAsset,
    destination: Path,
    target_i: float = -16.0,
    target_tp: float = -1.0,
    target_lra: float = 11.0,
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 600,
) -> LoudnormReceipt:
    """Normalize audio loudness via two-pass FFmpeg EBU R128 loudnorm."""
    audio_root = Path(audio_root)
    destination = Path(destination)
    audio = AudioAsset.model_validate_json(audio.model_dump_json())

    if not math.isfinite(target_i) or not -70.0 <= target_i <= -5.0:
        raise ValueError("target_i must be finite and between -70 and -5 LUFS")
    if not math.isfinite(target_tp) or not -9.0 <= target_tp <= 0.0:
        raise ValueError("target_tp must be finite and between -9 and 0 dBTP")
    if not math.isfinite(target_lra) or not 1.0 <= target_lra <= 50.0:
        raise ValueError("target_lra must be finite and between 1 and 50 LU")
    if audio.sample_width_bytes != 2:
        raise ValueError("loudnorm_two_pass requires PCM16 input")
    if destination.resolve().is_relative_to(audio_root.resolve()):
        raise ValueError("loudnorm destination must not modify input root")
    if describe_audio(audio_root, audio.path) != audio:
        raise ValueError("loudnorm input differs from its asset record")

    source_path = contained_file(audio_root, audio.path)
    version = _ffmpeg_version(ffmpeg, min(timeout_seconds, 30.0))

    pass1_filter = f"loudnorm=I={target_i:g}:TP={target_tp:g}:LRA={target_lra:g}:print_format=json"
    pass1_result = _run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(source_path),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            pass1_filter,
            "-f",
            "null",
            "-",
        ],
        timeout_seconds,
    )
    pass1 = _parse_loudnorm_json(pass1_result.stderr + "\n" + pass1_result.stdout)

    destination.mkdir(parents=False, exist_ok=False)
    output_file = destination / "mastered.wav"
    pass2_filter = (
        f"loudnorm=I={target_i:g}:TP={target_tp:g}:LRA={target_lra:g}"
        f":measured_I={pass1.input_i:.2f}"
        f":measured_LRA={pass1.input_lra:.2f}"
        f":measured_TP={pass1.input_tp:.2f}"
        f":measured_thresh={pass1.input_thresh:.2f}"
        f":offset={pass1.target_offset:.2f}"
        ":linear=true:print_format=json"
    )
    pass2_result = _run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-n",
            "-i",
            str(source_path),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            pass2_filter,
            "-ar",
            str(audio.sample_rate),
            "-ac",
            str(audio.channels),
            "-c:a",
            "pcm_s16le",
            str(output_file),
        ],
        timeout_seconds,
    )
    pass2 = _parse_loudnorm_json(pass2_result.stderr + "\n" + pass2_result.stdout)

    output_asset = describe_audio(destination, output_file.name)
    if (
        output_asset.sample_rate,
        output_asset.channels,
        output_asset.sample_width_bytes,
    ) != (
        audio.sample_rate,
        audio.channels,
        audio.sample_width_bytes,
    ):
        raise ValueError("loudnorm output audio format changed")
    if describe_audio(audio_root, audio.path) != audio:
        raise ValueError("loudnorm input changed during processing")

    # Measure the encoded PCM file independently: pass 2's internal prediction
    # precedes resampling/quantization and is not a measurement of the deliverable.
    final_measurement = _run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(output_file),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            pass1_filter,
            "-f",
            "null",
            "-",
        ],
        timeout_seconds,
    )
    measured_final = _parse_loudnorm_json(
        final_measurement.stderr + "\n" + final_measurement.stdout
    )
    if describe_audio(destination, output_file.name) != output_asset:
        raise ValueError("mastered output changed during measurement")

    return LoudnormReceipt(
        target_i_lufs=target_i,
        target_tp_dbtp=target_tp,
        target_lra=target_lra,
        pass1=pass1,
        pass2=pass2,
        measured_input_i_lufs=pass1.input_i,
        measured_input_tp_dbtp=pass1.input_tp,
        measured_output_i_lufs=measured_final.input_i,
        measured_output_tp_dbtp=measured_final.input_tp,
        ffmpeg_version=version,
        output=output_asset,
    )


def master_dub_mix(
    *,
    dub_root: Path,
    dub_vocals: AudioAsset,
    reference_root: Path,
    reference_vocals: AudioAsset,
    ambient_root: Path,
    ambient: AudioAsset,
    destination: Path,
    speech_intervals: Sequence[tuple[float, float]],
    highpass_hz: float = 85.0,
    max_band_gain_db: float = 4.0,
    tilt_strength: float = 0.6,
    denoise_noise_floor_db: float | None = None,
    duck_db: float = -5.0,
    attack_ms: float = 40.0,
    release_ms: float = 250.0,
    constant_ambient: bool = False,
    target_i: float = -16.0,
    target_tp: float = -1.0,
    target_lra: float = 11.0,
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 600,
) -> MasterMixReceipt:
    """Run acoustic vocal EQ match, dynamic ambient ducking, and -16 LUFS two-pass mastering."""
    dub_root = Path(dub_root)
    reference_root = Path(reference_root)
    ambient_root = Path(ambient_root)
    destination = Path(destination)
    dub_vocals = AudioAsset.model_validate_json(dub_vocals.model_dump_json())
    reference_vocals = AudioAsset.model_validate_json(reference_vocals.model_dump_json())
    ambient = AudioAsset.model_validate_json(ambient.model_dump_json())

    if any(
        destination.resolve().is_relative_to(root.resolve())
        for root in (dub_root, reference_root, ambient_root)
    ):
        raise ValueError("master mix destination must not modify input roots")
    if (
        describe_audio(dub_root, dub_vocals.path) != dub_vocals
        or describe_audio(reference_root, reference_vocals.path) != reference_vocals
        or describe_audio(ambient_root, ambient.path) != ambient
    ):
        raise ValueError("master mix input differs from its asset record")
    if (
        dub_vocals.channels != 1
        or reference_vocals.channels != 1
        or ambient.channels != 1
        or dub_vocals.sample_width_bytes != 2
        or reference_vocals.sample_width_bytes != 2
        or ambient.sample_width_bytes != 2
    ):
        raise ValueError("master_dub_mix requires mono PCM16 inputs")
    if (
        dub_vocals.sample_rate != ambient.sample_rate
        or dub_vocals.sample_count != ambient.sample_count
    ):
        raise ValueError("dub_vocals and ambient must have matching rate and sample count")

    destination.mkdir(parents=False, exist_ok=False)
    eq_dir = destination / "eq"
    eq_receipt = apply_vocal_eq_match(
        dub_root=dub_root,
        dub_vocals=dub_vocals,
        reference_root=reference_root,
        reference_vocals=reference_vocals,
        destination=eq_dir,
        highpass_hz=highpass_hz,
        max_band_gain_db=max_band_gain_db,
        tilt_strength=tilt_strength,
        denoise_noise_floor_db=denoise_noise_floor_db,
        ffmpeg=ffmpeg,
        timeout_seconds=timeout_seconds,
    )

    ducked_dir = destination / "ducked"
    effective_intervals = (
        [(0.0, dub_vocals.sample_count / dub_vocals.sample_rate)]
        if constant_ambient and dub_vocals.sample_count > 0
        else speech_intervals
    )
    ducked_asset, peak_pcm = mix_aligned_ambient(
        speech_root=eq_dir,
        speech=eq_receipt.output,
        ambient_root=ambient_root,
        ambient=ambient,
        destination=ducked_dir,
        speech_intervals=effective_intervals,
        duck_db=duck_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )

    loudnorm_dir = destination / "loudnorm"
    loudnorm_receipt = loudnorm_two_pass(
        audio_root=ducked_dir,
        audio=ducked_asset,
        destination=loudnorm_dir,
        target_i=target_i,
        target_tp=target_tp,
        target_lra=target_lra,
        ffmpeg=ffmpeg,
        timeout_seconds=timeout_seconds,
    )

    eq_rel_output = eq_receipt.output.model_copy(update={"path": f"eq/{eq_receipt.output.path}"})
    eq_rel = eq_receipt.model_copy(update={"output": eq_rel_output})
    ducked_rel = ducked_asset.model_copy(update={"path": f"ducked/{ducked_asset.path}"})
    final_rel = loudnorm_receipt.output.model_copy(
        update={"path": f"loudnorm/{loudnorm_receipt.output.path}"}
    )
    loudnorm_rel = loudnorm_receipt.model_copy(update={"output": final_rel})

    if (
        describe_audio(dub_root, dub_vocals.path) != dub_vocals
        or describe_audio(reference_root, reference_vocals.path) != reference_vocals
        or describe_audio(ambient_root, ambient.path) != ambient
    ):
        raise ValueError("master mix input changed during processing")

    receipt = MasterMixReceipt(
        dub_vocals=dub_vocals,
        reference_vocals=reference_vocals,
        ambient=ambient,
        eq_match=eq_rel,
        ambient_duck_db=duck_db,
        ambient_attack_ms=attack_ms,
        ambient_release_ms=release_ms,
        ducked_mix=ducked_rel,
        ducked_mix_peak_pcm=peak_pcm,
        loudnorm=loudnorm_rel,
        output=final_rel,
    )
    write_record_new(destination / "master-mix.json", receipt)
    return receipt


def mix_flat_background(
    *,
    dub_root: Path,
    dub_vocals: AudioAsset,
    background_root: Path,
    background: AudioAsset,
    destination: Path,
    background_gain_db: float = 0.0,
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 600,
) -> FlatBackgroundMixReceipt:
    """Sum an untouched background under the dub with no ducking or normalization.

    This is the flat counterpart to :func:`master_dub_mix`.  It performs the
    arithmetic on decoded PCM16 samples so ``0 dB`` is an exact sum, writes a
    receipt and rejects any overflow instead of invoking a hidden limiter.
    Output format and sample count must match the inputs exactly.
    """
    dub_root = Path(dub_root)
    background_root = Path(background_root)
    destination = Path(destination)
    dub_vocals = AudioAsset.model_validate_json(dub_vocals.model_dump_json())
    background = AudioAsset.model_validate_json(background.model_dump_json())

    if not math.isfinite(background_gain_db) or not -60.0 <= background_gain_db <= 12.0:
        raise ValueError("background_gain_db must be finite and between -60 and 12 dB")
    if destination.resolve().is_relative_to(
        dub_root.resolve()
    ) or destination.resolve().is_relative_to(background_root.resolve()):
        raise ValueError("flat background mix destination must not modify input roots")
    if (
        describe_audio(dub_root, dub_vocals.path) != dub_vocals
        or describe_audio(background_root, background.path) != background
    ):
        raise ValueError("flat background mix input differs from its asset record")
    if (
        dub_vocals.channels != 1
        or background.channels != 1
        or dub_vocals.sample_width_bytes != 2
        or background.sample_width_bytes != 2
    ):
        raise ValueError("flat background mix requires mono PCM16 inputs")
    if (
        dub_vocals.sample_rate != background.sample_rate
        or dub_vocals.sample_count != background.sample_count
    ):
        raise ValueError("flat background mix requires matching rate and sample count")
    if destination.exists() or destination.is_symlink():
        raise ValueError("flat background mix destination already exists")

    version = _ffmpeg_version(ffmpeg, min(timeout_seconds, 30.0))
    gain = 10.0 ** (background_gain_db / 20.0)
    dub_path = contained_file(dub_root, dub_vocals.path)
    background_path = contained_file(background_root, background.path)
    destination.mkdir(parents=False, exist_ok=False)
    temporary = destination / ".flat-mix-incomplete.wav"
    final = destination / "flat-mix.wav"
    peak = 0
    clipped = 0
    try:
        with (
            wave.open(str(dub_path), "rb") as dub_file,
            wave.open(str(background_path), "rb") as background_file,
            wave.open(str(temporary), "wb") as output,
        ):
            output.setparams((1, 2, dub_vocals.sample_rate, 0, "NONE", "not compressed"))
            remaining = dub_vocals.sample_count
            while remaining:
                count = min(8192, remaining)
                dub_samples = np.frombuffer(dub_file.readframes(count), dtype="<i2")
                bed_samples = np.frombuffer(background_file.readframes(count), dtype="<i2")
                if dub_samples.size != count or bed_samples.size != count:
                    raise ValueError("flat background mix input truncated during read")
                scaled = np.rint(bed_samples.astype(np.float64) * gain).astype(np.int64)
                mixed = dub_samples.astype(np.int64) + scaled
                peak = max(peak, int(np.max(np.abs(mixed))))
                clipped += int(np.count_nonzero((mixed < -32768) | (mixed > 32767)))
                output.writeframesraw(mixed.astype("<i2").tobytes())
                remaining -= count
        if clipped:
            raise FlatBackgroundMixClipping(clipped, peak)
        if (
            describe_audio(dub_root, dub_vocals.path) != dub_vocals
            or describe_audio(background_root, background.path) != background
        ):
            raise ValueError("flat background mix input changed during processing")
        measured = describe_audio(destination, temporary.name)
        if (
            measured.sample_count != dub_vocals.sample_count
            or measured.sample_rate != dub_vocals.sample_rate
        ):
            raise ValueError("flat background mix changed sample count or rate")
        os.link(temporary, final)
        temporary.unlink()
        output_asset = describe_audio(destination, final.name)
        if output_asset.sample_count != dub_vocals.sample_count:
            raise ValueError("flat background mix changed sample count")
    finally:
        temporary.unlink(missing_ok=True)

    receipt = FlatBackgroundMixReceipt(
        dub_vocals=dub_vocals,
        background=background,
        background_gain_db=background_gain_db,
        peak_pcm=peak,
        ffmpeg_version=version,
        output=output_asset,
    )
    write_record_new(destination / "flat-mix.json", receipt)
    return receipt


# Deterministic gain envelopes for an already aligned ambient stem


def ambient_gain_envelope(
    sample_rate: int,
    sample_count: int,
    speech_intervals: Sequence[tuple[float, float]],
    *,
    duck_db: float = -5.0,
    attack_ms: float = 40.0,
    release_ms: float = 250.0,
) -> Iterator[float]:
    """Return linear per-sample ambient gains with bounded attack and release.

    Intervals are seconds on the ambient/speech timeline, sorted and disjoint.
    A short speech or pause may end before its envelope reaches the target.
    Adjacent intervals remain continuously ducked. No samples are clipped here.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample rate must be a positive integer")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
        raise ValueError("sample count must be a nonnegative integer")
    if not all(math.isfinite(v) for v in (duck_db, attack_ms, release_ms)):
        raise ValueError("ducking settings must be finite")
    if not -6 <= duck_db <= -4 or attack_ms <= 0 or release_ms <= 0:
        raise ValueError("ducking must be -6 to -4 dB with positive attack and release")
    duration = sample_count / sample_rate
    sample_intervals = []
    previous_end = 0.0
    for start, end in speech_intervals:
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("speech intervals must be finite")
        if start < previous_end or start < 0 or end <= start or end > duration:
            raise ValueError("speech intervals must be sorted, disjoint and within the audio")
        start_sample, end_sample = round(start * sample_rate), round(end * sample_rate)
        if end_sample <= start_sample:
            raise ValueError("speech interval is shorter than the sample resolution")
        sample_intervals.append((start_sample, end_sample))
        previous_end = end
    target = 10 ** (duck_db / 20)
    attack_step = (1 - target) / max(1, round(sample_rate * attack_ms / 1000))
    release_step = (1 - target) / max(1, round(sample_rate * release_ms / 1000))

    def generate() -> Iterator[float]:
        current = 1.0
        interval_index = 0
        for sample in range(sample_count):
            while (
                interval_index < len(sample_intervals)
                and sample >= sample_intervals[interval_index][1]
            ):
                interval_index += 1
            active = (
                interval_index < len(sample_intervals)
                and sample_intervals[interval_index][0] <= sample
            )
            if active:
                current = max(target, current - attack_step)
            else:
                current = min(1.0, current + release_step)
            yield current

    return generate()


class AmbientMixClipping(ValueError):
    """The proposed mix exceeds PCM16 range and no output was published."""

    def __init__(self, clipped_samples: int, peak_pcm: int):
        self.clipped_samples = clipped_samples
        self.peak_pcm = peak_pcm
        super().__init__(f"ambient mix would clip {clipped_samples} samples (peak {peak_pcm})")


def mix_aligned_ambient(
    *,
    speech_root: Path,
    speech: AudioAsset,
    ambient_root: Path,
    ambient: AudioAsset,
    destination: Path,
    speech_intervals: Sequence[tuple[float, float]],
    duck_db: float = -5.0,
    attack_ms: float = 40.0,
    release_ms: float = 250.0,
) -> tuple[AudioAsset, int]:
    """Write a measured mono PCM16 mix; reject clipping rather than limit or normalize.

    Both assets must be aligned and have matching exact sample counts. The caller
    is responsible for stem identity, interval accuracy and listening review.
    """
    import array
    import os
    import sys
    import wave

    from maya_dub.bundles.io import contained_file, describe_audio

    speech_root = Path(speech_root)
    ambient_root = Path(ambient_root)
    destination = Path(destination)
    speech = AudioAsset.model_validate_json(speech.model_dump_json())
    ambient = AudioAsset.model_validate_json(ambient.model_dump_json())
    if destination.resolve().is_relative_to(
        speech_root.resolve()
    ) or destination.resolve().is_relative_to(ambient_root.resolve()):
        raise ValueError("mix destination must not modify input roots")
    if (
        describe_audio(speech_root, speech.path) != speech
        or describe_audio(ambient_root, ambient.path) != ambient
    ):
        raise ValueError("mix input differs from its asset record")
    if (
        speech.channels != 1
        or ambient.channels != 1
        or speech.sample_width_bytes != 2
        or ambient.sample_width_bytes != 2
    ):
        raise ValueError("ambient mixing requires mono PCM16 inputs")
    if speech.sample_rate != ambient.sample_rate or speech.sample_count != ambient.sample_count:
        raise ValueError("ambient and speech must have matching rate and sample count")
    gains = ambient_gain_envelope(
        speech.sample_rate,
        speech.sample_count,
        speech_intervals,
        duck_db=duck_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )
    speech_path = contained_file(speech_root, speech.path)
    ambient_path = contained_file(ambient_root, ambient.path)
    destination.mkdir(parents=False, exist_ok=False)
    temporary = destination / ".mix-incomplete.wav"
    final = destination / "mixed.wav"
    peak = 0
    clipped = 0
    try:
        with (
            wave.open(str(speech_path), "rb") as speech_file,
            wave.open(str(ambient_path), "rb") as ambient_file,
            wave.open(str(temporary), "wb") as output,
        ):
            output.setparams((1, 2, speech.sample_rate, 0, "NONE", "not compressed"))
            remaining = speech.sample_count
            while remaining:
                count = min(8192, remaining)
                speech_samples = array.array("h", speech_file.readframes(count))
                ambient_samples = array.array("h", ambient_file.readframes(count))
                if len(speech_samples) != count or len(ambient_samples) != count:
                    raise ValueError("mix input truncated during read")
                if sys.byteorder != "little":
                    speech_samples.byteswap()
                    ambient_samples.byteswap()
                mixed = array.array("h")
                for voice, bed in zip(speech_samples, ambient_samples, strict=True):
                    value = round(voice + bed * next(gains))
                    peak = max(peak, abs(value))
                    if not -32768 <= value <= 32767:
                        clipped += 1
                        value = 0  # Temporary file is discarded; never publish clipped audio.
                    mixed.append(value)
                if sys.byteorder != "little":
                    mixed.byteswap()
                output.writeframesraw(mixed.tobytes())
                remaining -= count
        if clipped:
            raise AmbientMixClipping(clipped, peak)
        if (
            describe_audio(speech_root, speech.path) != speech
            or describe_audio(ambient_root, ambient.path) != ambient
        ):
            raise ValueError("mix input changed during processing")
        measured = describe_audio(destination, temporary.name)
        if (
            measured.sample_count != speech.sample_count
            or measured.sample_rate != speech.sample_rate
        ):
            raise ValueError("mixed audio length or rate changed")
        os.link(temporary, final)
        temporary.unlink()
        return describe_audio(destination, final.name), peak
    finally:
        temporary.unlink(missing_ok=True)


def duck_ambient_stem(
    *,
    ambient_root: Path,
    ambient: AudioAsset,
    destination: Path,
    speech_intervals: Sequence[tuple[float, float]],
    duck_db: float = -5.0,
    attack_ms: float = 40.0,
    release_ms: float = 250.0,
) -> AudioAsset:
    """Write a dynamically ducked mono PCM16 ambient stem without mixing speech."""
    import array
    import os
    import sys
    import wave

    from maya_dub.bundles.io import contained_file, describe_audio

    ambient_root = Path(ambient_root)
    destination = Path(destination)
    ambient = AudioAsset.model_validate_json(ambient.model_dump_json())
    if destination.resolve().is_relative_to(ambient_root.resolve()):
        raise ValueError("duck destination must not modify input root")
    if describe_audio(ambient_root, ambient.path) != ambient:
        raise ValueError("ambient input differs from its asset record")
    if ambient.channels != 1 or ambient.sample_width_bytes != 2:
        raise ValueError("ambient ducking requires mono PCM16 input")
    gains = ambient_gain_envelope(
        ambient.sample_rate,
        ambient.sample_count,
        speech_intervals,
        duck_db=duck_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )
    ambient_path = contained_file(ambient_root, ambient.path)
    destination.mkdir(parents=False, exist_ok=False)
    temporary = destination / ".duck-incomplete.wav"
    final = destination / "ducked_ambient.wav"
    try:
        with (
            wave.open(str(ambient_path), "rb") as ambient_file,
            wave.open(str(temporary), "wb") as output,
        ):
            output.setparams((1, 2, ambient.sample_rate, 0, "NONE", "not compressed"))
            remaining = ambient.sample_count
            while remaining:
                count = min(8192, remaining)
                ambient_samples = array.array("h", ambient_file.readframes(count))
                if len(ambient_samples) != count:
                    raise ValueError("ambient input truncated during read")
                if sys.byteorder != "little":
                    ambient_samples.byteswap()
                ducked = array.array("h")
                for bed in ambient_samples:
                    value = max(-32768, min(32767, round(bed * next(gains))))
                    ducked.append(value)
                if sys.byteorder != "little":
                    ducked.byteswap()
                output.writeframesraw(ducked.tobytes())
                remaining -= count
        if describe_audio(ambient_root, ambient.path) != ambient:
            raise ValueError("ambient input changed during processing")
        measured = describe_audio(destination, temporary.name)
        if (
            measured.sample_count != ambient.sample_count
            or measured.sample_rate != ambient.sample_rate
        ):
            raise ValueError("ducked ambient length or rate changed")
        os.link(temporary, final)
        temporary.unlink()
        return describe_audio(destination, final.name)
    finally:
        temporary.unlink(missing_ok=True)


# Per-passage pitch locking and integrated loudness leveling for continuous dubs


class PassageConsistencyReceipt(Contract):
    """Auditable receipt for per-passage F0 locking and LUFS loudness leveling."""

    record_type: Literal["maya_passage_consistency"] = "maya_passage_consistency"
    schema_version: Literal["1.0"] = "1.0"
    segment_id: str
    source_audio: AudioAsset
    output_audio: AudioAsset
    source_f0_hz: float
    target_f0_hz: float
    applied_pitch_semitones: float
    final_f0_hz: float
    target_lufs: float
    final_lufs: float


def measure_integrated_lufs(
    wav_path: Path,
    *,
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 120.0,
) -> float:
    """Measure ITU-R BS.1770 integrated loudness (LUFS) of a WAV file via FFmpeg ebur128."""
    res = subprocess.run(
        [
            ffmpeg,
            "-nostats",
            "-i",
            str(wav_path),
            "-af",
            "ebur128=framelog=quiet",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout_seconds,
    )
    matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", res.stderr)
    if not matches:
        raise ValueError(f"FFmpeg ebur128 did not report integrated LUFS for {wav_path.name}")
    return float(matches[-1])


def _read_mono_f64(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw_arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        arr = raw_arr.astype(np.float64) / 32768.0
    return arr, sr


def level_and_pitch_align_segment(
    *,
    segment_id: str,
    audio_root: Path,
    source_audio: AudioAsset,
    destination: Path,
    target_f0_hz: float,
    target_lufs: float = -18.0,
    max_shift_semitones: float = 3.5,
    backend: RubberbandBackend = "auto",
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 120.0,
) -> PassageConsistencyReceipt:
    """Lock a segment's median F0 to target_f0_hz (zero deadband) and level to target_lufs."""
    if not math.isfinite(target_f0_hz) or target_f0_hz <= 0.0:
        raise ValueError("target_f0_hz must be finite and positive")
    if not math.isfinite(target_lufs) or not -40.0 <= target_lufs <= -6.0:
        raise ValueError("target_lufs must be finite and between -40 and -6 LUFS")
    src_path = Path(audio_root) / source_audio.path
    if describe_audio(Path(audio_root), source_audio.path) != source_audio:
        raise ValueError(f"{segment_id}: source audio differs from asset record")
    if source_audio.channels != 1 or source_audio.sample_width_bytes != 2:
        raise ValueError(f"{segment_id}: passage consistency requires mono PCM16 WAV")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    arr, sr = _read_mono_f64(src_path)
    source_f0 = compute_f0_median(arr, sr) or target_f0_hz

    pitch_st = compute_pitch_correction_semitones(
        source_f0,
        target_f0_hz,
        max_shift_semitones=max_shift_semitones,
        deadband_semitones=0.0,
    )
    current_wav = src_path
    if abs(pitch_st) >= 0.02:
        rb1_dir = destination / "rb1"
        res1 = stretch_rubberband(
            audio_root=Path(audio_root),
            audio=source_audio,
            destination=rb1_dir,
            tempo=1.0,
            pitch_semitones=round(pitch_st, 2),
            backend=backend,
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            timeout_seconds=timeout_seconds,
        )
        current_wav = rb1_dir / res1.audio.path
        post_arr, _ = _read_mono_f64(current_wav)
        post_f0 = compute_f0_median(post_arr, sr) or target_f0_hz
        if abs(post_f0 - target_f0_hz) > 1.5:
            extra_st = compute_pitch_correction_semitones(
                post_f0,
                target_f0_hz,
                max_shift_semitones=1.5,
                deadband_semitones=0.0,
            )
            if abs(extra_st) >= 0.02:
                rb2_dir = destination / "rb2"
                res2 = stretch_rubberband(
                    audio_root=current_wav.parent,
                    audio=describe_audio(current_wav.parent, current_wav.name),
                    destination=rb2_dir,
                    tempo=1.0,
                    pitch_semitones=round(extra_st, 2),
                    backend=backend,
                    ffmpeg=ffmpeg,
                    rubberband_cli=rubberband_cli,
                    timeout_seconds=timeout_seconds,
                )
                current_wav = rb2_dir / res2.audio.path
                pitch_st += extra_st

    cur_lufs = measure_integrated_lufs(current_wav, ffmpeg=ffmpeg, timeout_seconds=timeout_seconds)
    gain_db = max(-24.0, min(24.0, target_lufs - cur_lufs))
    compressed_wav = destination / f"{segment_id}-compressed.wav"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(current_wav),
            "-af",
            f"volume={gain_db:+.2f}dB,acompressor=threshold=-22dB:ratio=2.5:attack=15:release=120:makeup=1dB",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(compressed_wav),
        ],
        check=True,
        timeout=timeout_seconds,
    )

    post_comp_lufs = measure_integrated_lufs(
        compressed_wav, ffmpeg=ffmpeg, timeout_seconds=timeout_seconds
    )
    fine_db = max(-12.0, min(12.0, target_lufs - post_comp_lufs))
    out_name = f"{segment_id}.wav"
    out_wav = destination / out_name
    if abs(fine_db) >= 0.05:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(compressed_wav),
                "-af",
                f"volume={fine_db:+.2f}dB",
                "-ar",
                str(sr),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            check=True,
            timeout=timeout_seconds,
        )
    else:
        shutil.copy2(compressed_wav, out_wav)

    final_arr, _ = _read_mono_f64(out_wav)
    final_f0 = compute_f0_median(final_arr, sr) or target_f0_hz
    final_lufs = measure_integrated_lufs(out_wav, ffmpeg=ffmpeg, timeout_seconds=timeout_seconds)
    output_asset = describe_audio(destination, out_name)

    receipt = PassageConsistencyReceipt(
        segment_id=segment_id,
        source_audio=source_audio,
        output_audio=output_asset,
        source_f0_hz=round(source_f0, 2),
        target_f0_hz=round(target_f0_hz, 2),
        applied_pitch_semitones=round(pitch_st, 2),
        final_f0_hz=round(final_f0, 2),
        target_lufs=round(target_lufs, 2),
        final_lufs=round(final_lufs, 2),
    )
    write_record_new(destination / f"{segment_id}-consistency.json", receipt)
    return receipt


def apply_timeline_consistency(
    *,
    source_root: Path,
    source: AudioAsset,
    placements: list[tuple[str, int, int]],
    reference_vocals_wav: Path,
    destination: Path,
    target_f0_hz: float | None = None,
    target_lufs: float = -18.0,
    backend: RubberbandBackend = "auto",
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 120.0,
) -> tuple[AudioAsset, list[PassageConsistencyReceipt]]:
    """Apply per-passage F0 locking and LUFS leveling to an assembled speech timeline."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if target_f0_hz is None:
        ref_arr, ref_sr = _read_mono_f64(Path(reference_vocals_wav))
        target_f0_hz = compute_f0_median(ref_arr, ref_sr)
        if target_f0_hz is None:
            raise ValueError("reference pitch unavailable; passage consistency requires review")

    if describe_audio(Path(source_root), source.path) != source:
        raise ValueError("source timeline differs from its audio record")

    src_arr, sr = _read_mono_f64(Path(source_root) / source.path)
    last_end = 0
    seen: set[str] = set()
    for seg_id, start, end in placements:
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", seg_id)
            or seg_id in seen
            or start < last_end
            or end <= start
            or end > len(src_arr)
        ):
            raise ValueError("invalid or overlapping passage placement")
        if np.any(src_arr[last_end:start]):
            raise ValueError("speech exists outside passage placements")
        seen.add(seg_id)
        last_end = end
    if np.any(src_arr[last_end:]):
        raise ValueError("speech exists outside passage placements")
    out_pcm = np.zeros(len(src_arr), dtype=np.int16)
    receipts: list[PassageConsistencyReceipt] = []
    segs_dir = destination / "segments"
    segs_dir.mkdir(parents=True, exist_ok=True)

    for seg_id, start_s, end_s in placements:
        seg_slice = src_arr[start_s:end_s]
        if seg_slice.size == 0:
            continue
        raw_name = f"{seg_id}-raw.wav"
        raw_pcm = np.clip(np.rint(seg_slice * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(str(segs_dir / raw_name), "wb") as wf:
            wf.setparams((1, 2, sr, 0, "NONE", "not compressed"))
            wf.writeframes(raw_pcm.tobytes())
        receipt = level_and_pitch_align_segment(
            segment_id=seg_id,
            audio_root=segs_dir,
            source_audio=describe_audio(segs_dir, raw_name),
            destination=destination / f"align-{seg_id}",
            target_f0_hz=target_f0_hz,
            target_lufs=target_lufs,
            backend=backend,
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            timeout_seconds=timeout_seconds,
        )
        receipts.append(receipt)
        aligned_path = destination / f"align-{seg_id}" / receipt.output_audio.path
        with wave.open(str(aligned_path), "rb") as wf:
            aligned_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        span = end_s - start_s
        if len(aligned_pcm) != span:
            raise ValueError(f"{seg_id}: consistency processing changed sample count")
        out_pcm[start_s:end_s] = aligned_pcm

    out_wav = destination / "speech.wav"
    with wave.open(str(out_wav), "wb") as wf:
        wf.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        wf.writeframes(out_pcm.tobytes())
    return describe_audio(destination, "speech.wav"), receipts
