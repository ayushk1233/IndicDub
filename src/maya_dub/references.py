"""Select, extract and clean the voice reference used for synthesis.

Selection and enhancement record their source and acoustic evidence. The
original audio stays in the job so the results can be reviewed by listening.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import math
import re
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import JsonValue

from maya_dub.bundles.io import describe_audio, read_record, write_record_new
from maya_dub.composite_reference import (
    CompositeCandidateScore,
    CompositeReferenceSelection,
    FormattedReference24k,
    ReferenceWindowCandidate,
    compute_asr_agreement,
    format_reference_24k,
    select_composite_reference,
)
from maya_dub.config import AppConfig
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    Identifier,
    Interval,
    ReferenceRecord,
    Sha256,
    SourceRecord,
    Text,
    Versioned,
)
from maya_dub.media import IngestRecord, _run, load_preprocess

if TYPE_CHECKING:
    import numpy as np


class ReferenceAssessment(Contract):
    interval: Interval
    score: float | None
    reason: str
    peak_dbfs: float | None
    rms_dbfs: float | None
    silence_seconds: float


class ReferenceSelection(Versioned):
    record_type: Literal["maya_reference_selection"] = "maya_reference_selection"
    status: Literal["review_required"] = "review_required"
    job_id: Identifier
    source_sha256: Sha256
    transcript_digest: Sha256
    reference: ReferenceRecord | None
    candidates: list[ReferenceAssessment]
    limitations: str = (
        "Signal ranking does not establish a single speaker, clean speech, complete words, "
        "transcript accuracy, language, absence of music, or perceived voice quality."
    )


def extract_reference(
    job: Path, config: AppConfig, interval: Interval, transcript: str
) -> ReferenceRecord:
    source = read_record(job / "source.json", SourceRecord)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != source or describe_audio(job, ingest.full_audio.path) != ingest.full_audio:
        raise ValueError("source PCM/ingestion receipt changed before reference extraction")
    if not 3 <= interval.duration_seconds <= 10:
        raise ValueError("reference must be 3–10 seconds")
    if interval.end_seconds > source.media_duration_seconds:
        raise ValueError("reference extends past source media")
    directory = job / "reference"
    directory.mkdir(exist_ok=True)
    name = f"reference/ref-{uuid4().hex}.wav"
    conditioning = load_preprocess(job)
    gain = conditioning.applied_gain_db if conditioning else 0.0
    _run(
        [
            config.ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(job / "media/source.wav"),
            "-ss",
            str(interval.start_seconds),
            "-t",
            str(interval.duration_seconds),
            *(["-af", f"volume={gain:g}dB"] if gain else []),
            "-c:a",
            "pcm_s24le",
            str(job / name),
        ],
        config.media_timeout_seconds,
        (job / name).with_suffix(".log.json"),
    )
    reference = ReferenceRecord(
        schema_version="1.0",
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        audio=describe_audio(job, name),
        source_interval=interval,
        language=source.source_language,
        transcript=transcript,
        processing=[
            "Cut from preserved full-source PCM at original-media timestamps.",
            (
                f"Applied the job excerpt's {gain:+.1f} dB preprocessing gain so the "
                "reference matches the model input level."
                if gain
                else "No preprocessing gain was recorded for this job."
            ),
            "24-bit PCM; original sample rate/channels retained; no cleanup applied.",
        ],
    )
    write_record_new((job / name).with_suffix(".json"), reference)
    return reference


def select_reference(job: Path, config: AppConfig, transcript_path: Path, output: Path):
    """Rank complete 3–10 s transcript passages using measurable audio properties.

    The result is a review-required candidate, not a speaker, cleanliness, or
    transcript-accuracy certification. Selection never changes an approval.
    """
    import math

    from maya_dub.contracts import TranscriptRecord, digest
    from maya_dub.media import _inspection

    if output.exists():
        raise ValueError("reference selection report already exists")
    source = read_record(job / "source.json", SourceRecord)
    ingest = read_record(job / "ingest.json", IngestRecord)
    transcript = read_record(transcript_path, TranscriptRecord)
    if (
        ingest.source != source
        or transcript.job_id != source.job_id
        or transcript.source_sha256 != source.source_sha256
        or transcript.language != source.source_language
        or describe_audio(job, ingest.full_audio.path) != ingest.full_audio
    ):
        raise ValueError("reference selection input does not match source")
    previous = source.excerpt.start_seconds
    for passage in transcript.passages:
        if passage.start_seconds < previous or passage.end_seconds > source.excerpt.end_seconds:
            raise ValueError("reference transcript passages must be ordered within the excerpt")
        previous = passage.end_seconds

    conditioning = load_preprocess(job)
    gain = conditioning.applied_gain_db if conditioning else 0.0
    assessments = []
    for passage in transcript.passages:
        duration = passage.duration_seconds
        if not 3 <= duration <= 10:
            continue
        filters = [f"volume={gain:g}dB"] if gain else []
        filters.append("silencedetect=noise=-40dB:d=0.3")
        filters.append("astats=metadata=0:reset=0")
        result = _run(
            [
                config.ffmpeg,
                "-hide_banner",
                "-nostats",
                "-ss",
                str(passage.start_seconds),
                "-t",
                str(duration),
                "-i",
                str(job / ingest.full_audio.path),
                "-af",
                ",".join(filters),
                "-f",
                "null",
                "-",
            ],
            config.media_timeout_seconds,
        )
        try:
            inspection = _inspection(result.stderr, passage)
        except ValueError:
            if "level dB: -inf" not in result.stderr:
                raise
            assessments.append((passage, None, "silent or unmeasurable audio", None))
            continue
        if not math.isfinite(inspection.peak_dbfs) or not math.isfinite(inspection.rms_dbfs):
            assessments.append((passage, None, "silent or unmeasurable audio", inspection))
            continue
        silence = sum(item.duration_seconds for item in inspection.silences)
        if inspection.peak_dbfs >= -0.1:
            assessments.append((passage, None, "peak at or near full scale", inspection))
        elif inspection.rms_dbfs < -45:
            assessments.append((passage, None, "very low audio level", inspection))
        else:
            score = 100 - 40 * min(1.0, silence / duration) - abs(duration - 6.5)
            assessments.append((passage, score, "duration and detected silence", inspection))

    eligible = [item for item in assessments if item[1] is not None]
    selected = (
        max(eligible, key=lambda item: (item[1], -item[0].start_seconds)) if eligible else None
    )
    reference = None
    if selected:
        passage = selected[0]
        interval = Interval(start_seconds=passage.start_seconds, end_seconds=passage.end_seconds)
        reference = extract_reference(job, config, interval, passage.text)
    if describe_audio(job, ingest.full_audio.path) != ingest.full_audio:
        raise ValueError("source audio changed during reference selection")
    report = ReferenceSelection(
        schema_version="1.0",
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        transcript_digest=digest(transcript),
        reference=reference,
        candidates=[
            ReferenceAssessment(
                interval=Interval(start_seconds=p.start_seconds, end_seconds=p.end_seconds),
                score=score,
                reason=reason,
                peak_dbfs=i.peak_dbfs if i and math.isfinite(i.peak_dbfs) else None,
                rms_dbfs=i.rms_dbfs if i and math.isfinite(i.rms_dbfs) else None,
                silence_seconds=sum(s.duration_seconds for s in i.silences) if i else 0.0,
            )
            for p, score, reason, i in assessments
        ],
    )
    write_record_new(output, report)
    return report


def prepare_maya_reference(
    job: Path,
    config: AppConfig,
    interval: Interval,
    transcript: str,
    *,
    source_audio_path: Path | None = None,
    sample_format: Literal["pcm_s16le", "pcm_s24le"] = "pcm_s16le",
    target_peak_dbtp: float = -1.0,
    trim_silence: bool = True,
    silence_threshold_db: float = -60.0,
) -> ReferenceRecord:
    """Opt-in helper to extract and normalize a Maya reference to 24 kHz mono -1.0 dBTP."""
    source = read_record(job / "source.json", SourceRecord)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != source or describe_audio(job, ingest.full_audio.path) != ingest.full_audio:
        raise ValueError("source PCM/ingestion receipt changed before reference preparation")
    if not 3 <= interval.duration_seconds <= 10:
        raise ValueError("reference must be 3–10 seconds")
    if interval.end_seconds > source.media_duration_seconds:
        raise ValueError("reference extends past source media")

    input_wav = source_audio_path if source_audio_path is not None else job / ingest.full_audio.path
    directory = job / "reference"
    directory.mkdir(exist_ok=True)
    name = f"reference/ref-{uuid4().hex}.wav"
    destination = job / name
    formatted = format_reference_24k(
        input_wav,
        destination,
        interval=interval,
        config=config,
        sample_rate=24000,
        sample_format=sample_format,
        target_peak_dbtp=target_peak_dbtp,
        trim_silence=trim_silence,
        silence_threshold_db=silence_threshold_db,
    )
    try:
        reference = ReferenceRecord(
            schema_version="1.0",
            job_id=source.job_id,
            source_sha256=source.source_sha256,
            audio=describe_audio(job, name),
            source_interval=formatted.trimmed_interval,
            language=source.source_language,
            transcript=transcript,
            processing=list(formatted.processing),
        )
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if describe_audio(job, ingest.full_audio.path) != ingest.full_audio:
        destination.unlink(missing_ok=True)
        raise ValueError("source PCM/ingestion receipt changed during reference preparation")
    write_record_new(destination.with_suffix(".json"), reference)
    return reference


# Clean selected speech and retain a before/after receipt.
FRAME_SECONDS = 0.02
ANALYSIS_RATE = 16000
ANALYSIS_TIMEOUT_SECONDS = 120.0
DEFAULT_METHOD = "speech_clean"
LEGACY_METHOD = "afftdn"
DEFAULT_MODEL = "htdemucs"
DEFAULT_DEVICE = "cpu"
DEFAULT_HIGHPASS_HZ = 70.0
DEFAULT_NR = 12.0
DEFAULT_MIN_SNR_DB = 12.0
SILENCE_FLOOR = 1e-6  # -120 dBFS frame-RMS floor keeps metrics finite.

REVIEW_LIMITATION = (
    "Reference cleaning is Demucs vocal separation plus a high-pass and a "
    "measured-noise-floor spectral gate. Separation stems are estimates and the "
    "gate is not a generative speech enhancer. Frame-RMS percentiles and the "
    "p90/p10 SNR proxy are signal heuristics, not a certified voice-quality, "
    "intelligibility, or speaker-similarity measurement. Listening review is "
    "required before approving the cleaned reference or its conditioning mode."
)

# Requested dedicated denoisers are only detected, never silently substituted.
OPTIONAL_METHODS = {
    "mlx_audio_separator": "mlx_audio_separator",
    "resemble_enhance": "resemble_enhance",
    "mossformer": "mossformer",
}

Separator = Callable[[Path, Path], Path]

Mode = Literal["icl_spk", "spk"]


class NoiseMetrics(Versioned):
    """Signal evidence used to review the original and cleaned references."""

    """Frame-wise PCM levels for one reference WAV; a heuristic, not a model score."""

    record_type: Literal["reference_noise_metrics"] = "reference_noise_metrics"
    frame_seconds: float
    frame_count: int
    rms_p10_dbfs: float
    rms_p50_dbfs: float
    rms_p90_dbfs: float
    snr_proxy_db: float


class ReferenceEnhancement(Versioned):
    """Provenance for the enhanced file and the synthesis mode chosen from it."""

    """Before/after record for one cleaned reference attempt."""

    record_type: Literal["reference_enhancement"] = "reference_enhancement"
    job_id: Identifier
    source_sha256: Sha256
    original: AudioAsset
    enhanced: AudioAsset
    method: Text
    settings: dict[str, JsonValue]
    before: NoiseMetrics
    after: NoiseMetrics
    mode: Mode
    mode_reason: Text
    review_limitation: Text = REVIEW_LIMITATION
    separation: dict[str, JsonValue] | None = None


def measure_reference_noise(path: Path, ffmpeg: str) -> NoiseMetrics:
    """Decode to mono PCM and summarise frame RMS percentiles.

    FFmpeg only converts the container/sample layout. All measurement happens in
    ``wave``/NumPy; no model or GPU is involved.
    """
    import numpy as np

    path = path.expanduser()
    if not path.is_file():
        raise ValueError(f"reference audio is not a regular file: {path}")
    samples, rate = _mono_pcm(path, ffmpeg)
    if samples.size == 0:
        raise ValueError("reference audio has no samples")
    if not np.any(samples):
        raise ValueError("reference audio is silent or unmeasurable")
    frame_samples = max(1, int(round(rate * FRAME_SECONDS)))
    frame_count = samples.size // frame_samples
    if frame_count == 0:
        raise ValueError("reference audio is too short for frame-level measurement")
    frames = samples[: frame_count * frame_samples].astype(np.float64) / 32768.0
    rms = np.sqrt(np.mean(frames.reshape(frame_count, frame_samples) ** 2, axis=1))
    levels = 20.0 * np.log10(np.maximum(rms, SILENCE_FLOOR))
    if not np.all(np.isfinite(levels)):
        raise ValueError("reference audio produced non-finite frame levels")
    p10, p50, p90 = (float(value) for value in np.percentile(levels, [10, 50, 90]))
    snr_proxy = p90 - p10
    if not all(math.isfinite(value) for value in (p10, p50, p90, snr_proxy)):
        raise ValueError("reference audio produced non-finite noise metrics")
    return NoiseMetrics(
        schema_version="1.0",
        frame_seconds=float(frame_samples / rate),
        frame_count=int(frame_count),
        rms_p10_dbfs=p10,
        rms_p50_dbfs=p50,
        rms_p90_dbfs=p90,
        snr_proxy_db=snr_proxy,
    )


def choose_mode(
    before: NoiseMetrics,
    after: NoiseMetrics,
    *,
    forced: Mode | None = None,
    min_snr_db: float = DEFAULT_MIN_SNR_DB,
) -> Mode:
    """Pick the safer conditioning mode from the enhanced SNR proxy.

    A poor proxy keeps the ECAPA-only ``spk`` path; a usable proxy allows the
    reference-conditioned ``icl_spk`` path. This is not a voice-quality decision.
    """
    return _choose_mode(before, after, forced=forced, min_snr_db=min_snr_db)[0]


def enhance_reference(
    job: Path,
    config: AppConfig,
    reference: ReferenceRecord,
    destination: Path,
    *,
    method: str = DEFAULT_METHOD,
    nr: float = 5,
    nf: float = -55,
    denoise_nr: float = DEFAULT_NR,
    denoise_nf: float | None = None,
    highpass_hz: float = DEFAULT_HIGHPASS_HZ,
    model: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    separator: Separator | None = None,
    forced_mode: Mode | None = None,
    min_snr_db: float = DEFAULT_MIN_SNR_DB,
) -> ReferenceRecord:
    """Write a cleaned reference WAV and its records next to the original.

    The default ``speech_clean`` method keeps only the Demucs vocals stem, then
    high-passes rumble and gates residual noise using the measured floor. The
    legacy ``afftdn`` method is kept for comparison. The original WAV is
    preserved byte-for-byte; requesting a dedicated denoiser that is not
    installed fails instead of falling back silently.
    """
    if destination.suffix.lower() != ".wav":
        raise ValueError("cleaned reference destination must be a .wav path")
    destination = destination.expanduser()
    if destination.exists() or destination.is_symlink():
        raise ValueError("cleaned reference destination already exists")
    report_path = destination.with_suffix(".enhancement.json")
    record_path = destination.with_suffix(".json")
    for path in (report_path, record_path):
        if path.exists() or path.is_symlink():
            raise ValueError(f"reference enhancement record already exists: {path}")

    _require_available_method(method)
    if method == LEGACY_METHOD:
        if not math.isfinite(nr) or not 0.01 <= nr <= 97:
            raise ValueError("afftdn nr must be finite and within 0.01–97 dB")
        if not math.isfinite(nf) or not -80 <= nf <= -20:
            raise ValueError("afftdn nf must be finite and within -80–-20 dB")
    else:
        if not math.isfinite(highpass_hz) or not 0.0 < highpass_hz <= 200.0:
            raise ValueError("reference highpass must be finite and within 0–200 Hz")
        if not math.isfinite(denoise_nr) or not 0.01 <= denoise_nr <= 97:
            raise ValueError("reference denoise_nr must be finite and within 0.01–97 dB")
        if denoise_nf is not None and (
            not math.isfinite(denoise_nf) or not -80 <= denoise_nf <= -20
        ):
            raise ValueError("reference denoise_nf must be finite and within -80–-20 dB")
    if not math.isfinite(min_snr_db):
        raise ValueError("min_snr_db must be finite")

    original_path = job / reference.audio.path
    if describe_audio(job, reference.audio.path) != reference.audio:
        raise ValueError("reference audio does not match its extracted record")
    if destination.resolve() == original_path.resolve():
        raise ValueError("refusing to overwrite the original reference audio")

    destination.parent.mkdir(parents=True, exist_ok=True)
    before = measure_reference_noise(original_path, config.ffmpeg)
    sample_format = {
        2: "pcm_s16le",
        3: "pcm_s24le",
        4: "pcm_s32le",
    }[reference.audio.sample_width_bytes]
    separation_record: dict[str, JsonValue] | None = None

    if method == LEGACY_METHOD:
        filters = f"afftdn=nr={nr:g}:nf={nf:g}:tn=0"
        settings: dict[str, JsonValue] = {
            "nr": float(nr),
            "nf": float(nf),
            "tn": 0,
            "sample_rate": int(reference.audio.sample_rate),
            "channels": int(reference.audio.channels),
            "sample_format": sample_format,
            "min_snr_db": float(min_snr_db),
        }
        _run(
            [
                config.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-i",
                str(original_path),
                "-af",
                filters,
                "-ar",
                str(reference.audio.sample_rate),
                "-ac",
                str(reference.audio.channels),
                "-c:a",
                sample_format,
                str(destination),
            ],
            config.media_timeout_seconds,
            destination.with_suffix(".log.json"),
        )
        processing_note = (
            f"Denoised with FFmpeg afftdn (nr={nr:g}, nf={nf:g}, tn=0); "
            "this is a spectral denoiser, not a generative enhancer."
        )
    else:
        with tempfile.TemporaryDirectory(
            prefix="maya-reference-clean-", dir=destination.parent
        ) as directory:
            workspace = Path(directory)
            run_separator: Separator = separator or (
                lambda source, work: _separate_vocals(
                    source, work, model=model, device=device, config=config
                )
            )
            vocals = Path(run_separator(original_path, workspace))
            if not vocals.is_file() or vocals.is_symlink():
                raise ValueError("reference separator did not produce a vocals stem")
            vocals_metrics = measure_reference_noise(vocals, config.ffmpeg)
            resolved_nf = (
                denoise_nf
                if denoise_nf is not None
                else min(-20.0, max(-80.0, vocals_metrics.rms_p10_dbfs))
            )
            filters = (
                f"highpass=f={highpass_hz:g},"
                f"afftdn=nr={denoise_nr:g}:nf={resolved_nf:g}:tn=1,"
                f"aresample={reference.audio.sample_rate},"
                f"apad=whole_len={reference.audio.sample_count},"
                f"atrim=end_sample={reference.audio.sample_count}"
            )
            cleaned = workspace / "cleaned.wav"
            _run(
                [
                    config.ffmpeg,
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(vocals),
                    "-af",
                    filters,
                    "-ar",
                    str(reference.audio.sample_rate),
                    "-ac",
                    str(reference.audio.channels),
                    "-c:a",
                    sample_format,
                    str(cleaned),
                ],
                config.media_timeout_seconds,
                destination.with_suffix(".log.json"),
            )
            cleaned.replace(destination)
            separation_record = {
                "model": model,
                "device": device,
                "demucs_version": _demucs_version(),
                "vocals_sha256": hashlib.sha256(vocals.read_bytes()).hexdigest(),
                "vocals_noise": vocals_metrics.model_dump(mode="json"),
                "noise_floor_used_db": float(resolved_nf),
            }
        settings = {
            "model": model,
            "device": device,
            "highpass_hz": float(highpass_hz),
            "denoise_nr": float(denoise_nr),
            "denoise_nf": None if denoise_nf is None else float(denoise_nf),
            "tn": 1,
            "sample_rate": int(reference.audio.sample_rate),
            "channels": int(reference.audio.channels),
            "sample_format": sample_format,
            "min_snr_db": float(min_snr_db),
        }
        processing_note = (
            "Reference background removed with Demucs two-stem separation; only the "
            f"vocals stem was kept, high-passed at {highpass_hz:g} Hz and gated with "
            f"afftdn (nr={denoise_nr:g}, nf={resolved_nf:g}, tn=1)."
        )

    if describe_audio(job, reference.audio.path) != reference.audio:
        destination.unlink(missing_ok=True)
        raise ValueError("original reference audio changed during cleaning")

    enhanced_audio = _describe(job, destination)
    if (
        enhanced_audio.sample_rate != reference.audio.sample_rate
        or enhanced_audio.channels != reference.audio.channels
        or enhanced_audio.sample_width_bytes != reference.audio.sample_width_bytes
        or enhanced_audio.sample_count != reference.audio.sample_count
    ):
        destination.unlink(missing_ok=True)
        raise ValueError("cleaned reference changed sample rate, channels, bit depth or length")
    after = measure_reference_noise(destination, config.ffmpeg)
    mode, mode_reason = _choose_mode(before, after, forced=forced_mode, min_snr_db=min_snr_db)
    enhanced = ReferenceRecord(
        schema_version=reference.schema_version,
        job_id=reference.job_id,
        source_sha256=reference.source_sha256,
        audio=enhanced_audio,
        source_interval=reference.source_interval,
        language=reference.language,
        transcript=reference.transcript,
        processing=[
            *reference.processing,
            processing_note,
            (
                "The original reference WAV was preserved unchanged; the cleaned "
                "WAV is a separate file."
            ),
            (
                "Listening review is required. The SNR proxy and conditioning-mode "
                "choice are not certified voice-quality decisions."
            ),
        ],
    )
    report = ReferenceEnhancement(
        schema_version="1.0",
        job_id=reference.job_id,
        source_sha256=reference.source_sha256,
        original=reference.audio,
        enhanced=enhanced_audio,
        method=method,
        settings=settings,
        before=before,
        after=after,
        mode=mode,
        mode_reason=mode_reason,
        review_limitation=REVIEW_LIMITATION,
        separation=separation_record,
    )
    write_record_new(record_path, enhanced)
    write_record_new(report_path, report)
    return enhanced


def _choose_mode(
    before: NoiseMetrics,
    after: NoiseMetrics,
    *,
    forced: Mode | None,
    min_snr_db: float,
) -> tuple[Mode, str]:
    if forced is not None:
        if forced not in ("icl_spk", "spk"):
            raise ValueError(f"unsupported Maya conditioning mode: {forced!r}")
        return forced, (
            f"The caller forced {forced!r}; this is not a certified voice-quality decision."
        )
    if not math.isfinite(min_snr_db):
        raise ValueError("min_snr_db must be finite")
    change = f"SNR proxy {before.snr_proxy_db:.2f} → {after.snr_proxy_db:.2f} dB"
    if after.snr_proxy_db < min_snr_db:
        return "spk", (
            f"{change}, still below {min_snr_db:g} dB; use the ECAPA-only spk fallback. "
            "Listening review is required."
        )
    return "icl_spk", (
        f"{change}, at or above {min_snr_db:g} dB; use the reference-conditioned "
        "icl_spk path subject to listening review."
    )


def _require_available_method(method: str) -> None:
    if method in (DEFAULT_METHOD, LEGACY_METHOD):
        return
    module = OPTIONAL_METHODS.get(method)
    if module is None:
        raise ValueError(
            f"unsupported reference enhancement method {method!r}; "
            f"the available local methods are {DEFAULT_METHOD!r} and {LEGACY_METHOD!r}"
        )
    if not _module_available(module):
        raise ValueError(
            f"reference enhancement method {method!r} requires the {module!r} package, "
            f"which is not installed; the available local methods are "
            f"{DEFAULT_METHOD!r} and {LEGACY_METHOD!r}, and neither was substituted "
            "automatically"
        )
    raise ValueError(
        f"reference enhancement method {method!r} is installed but is not wired into "
        f"this local enhancer; use {DEFAULT_METHOD!r} explicitly"
    )


def _demucs_version() -> str:
    try:
        return importlib.metadata.version("demucs")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _separate_vocals(
    source: Path,
    workspace: Path,
    *,
    model: str,
    device: str,
    config: AppConfig,
) -> Path:
    """Run Demucs on the reference clip and return the vocals stem."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
        raise ValueError("separation model name contains unsupported characters")
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("unsupported separation device")
    output = workspace / "separated"
    output.mkdir(parents=True, exist_ok=False)
    _run(
        [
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
        ],
        config.separation_timeout_seconds,
        workspace / "demucs.log.json",
    )
    vocals = output / model / source.stem / "vocals.wav"
    if not vocals.is_file() or vocals.is_symlink():
        raise ValueError("reference separation did not produce a vocals stem")
    return vocals


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _mono_pcm(path: Path, ffmpeg: str) -> tuple[np.ndarray, int]:
    """Decode arbitrary integer PCM to 16 kHz mono with FFmpeg, then read via wave."""
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="maya-dub-noise-") as directory:
        temporary = Path(directory) / "mono.wav"
        try:
            result = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(path),
                    "-ac",
                    "1",
                    "-ar",
                    str(ANALYSIS_RATE),
                    "-c:a",
                    "pcm_s16le",
                    str(temporary),
                ],
                capture_output=True,
                text=True,
                timeout=ANALYSIS_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError(
                f"reference noise measurement could not run FFmpeg: {error}"
            ) from error
        if result.returncode:
            raise ValueError(
                f"reference noise measurement could not decode audio: {result.stderr[-1500:]}"
            )
        try:
            with wave.open(str(temporary), "rb") as handle:
                if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
                    raise ValueError("reference noise measurement expected mono 16-bit PCM")
                rate = handle.getframerate()
                raw = handle.readframes(handle.getnframes())
        except (OSError, wave.Error) as error:
            raise ValueError(f"reference noise measurement could not read PCM: {error}") from error
    return np.frombuffer(raw, dtype="<i2").copy(), rate


def _describe(job: Path, path: Path) -> AudioAsset:
    try:
        relative = path.resolve().relative_to(job.resolve())
    except ValueError:
        return describe_audio(path.parent, path.name)
    return describe_audio(job, relative.as_posix())


__all__ = [
    "DEFAULT_METHOD",
    "DEFAULT_MIN_SNR_DB",
    "OPTIONAL_METHODS",
    "REVIEW_LIMITATION",
    "NoiseMetrics",
    "ReferenceEnhancement",
    "choose_mode",
    "enhance_reference",
    "measure_reference_noise",
    "CompositeCandidateScore",
    "CompositeReferenceSelection",
    "FormattedReference24k",
    "ReferenceAssessment",
    "ReferenceSelection",
    "ReferenceWindowCandidate",
    "compute_asr_agreement",
    "extract_reference",
    "format_reference_24k",
    "prepare_maya_reference",
    "select_composite_reference",
    "select_reference",
]
