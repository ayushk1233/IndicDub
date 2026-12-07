"""Worker-side Indic ASR over caller-supplied, excerpt-relative audio windows.

The models return text only in the benchmarked interface. Windows therefore
remain approximate passage boundaries and are never presented as word timings.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
import wave
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from typing import Protocol

from maya_dub.bundles.io import write_record_new
from maya_dub.contracts import Interval, digest
from maya_dub.languages import INDIC_CODES, LANG_REGISTRY
from maya_dub.transcription import (
    ASRChunk,
    ASRDraft,
    ASRProvenance,
    _verified_ingest,
    prepare_asr_draft,
)

# Source-language identification and transcript quality checks.
# Unicode ranges include the script's combining marks as well as letters.
_SCRIPT_RANGES = {
    "as": (0x0980, 0x09FF),
    "bn": (0x0980, 0x09FF),
    "en": (0x0041, 0x007A),
    "gu": (0x0A80, 0x0AFF),
    "hi": (0x0900, 0x097F),
    "kn": (0x0C80, 0x0CFF),
    "ml": (0x0D00, 0x0D7F),
    "mr": (0x0900, 0x097F),
    "or": (0x0B00, 0x0B7F),
    "pa": (0x0A00, 0x0A7F),
    "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F),
}


@dataclass(frozen=True)
class ASRQuality:
    """Review flags and script counts for one recognized passage."""

    flags: tuple[str, ...]
    native_letters: int
    latin_letters: int
    other_letters: int
    warnings: tuple[str, ...] = ()


def screen_asr(text: str, language: str, *, confidence: float | None = None) -> ASRQuality:
    """Flag suspicious output for review, allowing Latin code-switching.

    Confidence must be a calibrated probability supplied by the caller. Missing
    confidence is not inferred from the text.
    """
    if language not in _SCRIPT_RANGES:
        raise ValueError(f"unsupported ASR language: {language}")
    if confidence is not None and not 0 <= confidence <= 1:
        raise ValueError("confidence must be between zero and one")
    low, high = _SCRIPT_RANGES[language]
    native = latin = other = 0
    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        is_latin = "LATIN" in unicodedata.name(char, "")
        if language == "en":
            if is_latin:
                native += 1
            else:
                other += 1
        elif low <= ord(char) <= high:
            native += 1
        elif is_latin:
            latin += 1
        else:
            other += 1
    flags = []
    if not text.strip() or not (native + latin + other):
        flags.append("empty_or_no_letters")
    if other:
        flags.append("unexpected_script")
    if "\ufffd" in text or any(
        unicodedata.category(char) in {"Cc", "Cs"} and char not in "\n\r\t" for char in text
    ):
        flags.append("invalid_character")
    if latin and not native:
        flags.append("no_native_script")
    tokens = text.casefold().split()
    if any(tokens[i : i + 3] == tokens[i + 3 : i + 6] for i in range(len(tokens) - 5)):
        flags.append("repeated_phrase")
    if confidence is not None and confidence < 0.5:
        flags.append("low_confidence")
    # A repeated word can be a stutter or emphasis. Report it separately
    # instead of replacing or rejecting the recognized transcript.
    normalized = unicodedata.normalize("NFC", text).casefold()
    words = []
    for token in normalized.split():
        token = token.strip(".,!?;:।॥…—-()[]{}\"'")
        if token and any(unicodedata.category(char).startswith("L") for char in token):
            words.append(token)
    warnings = []
    if any(left == right for left, right in pairwise(words)):
        warnings.append("adjacent_repeated_word")
    return ASRQuality(tuple(flags), native, latin, other, tuple(warnings))


def choose_language(probes: list[list[tuple[str, float]]]) -> str:
    """Require agreement between probes; never force an unsupported language."""
    if not probes or any(not row for row in probes):
        raise ValueError("Language detection found no usable speech; select a source language.")
    votes = Counter(row[0][0] for row in probes)
    language, count = votes.most_common(1)[0]
    if count <= len(probes) // 2:
        raise ValueError("Language detection is uncertain; select the source language manually.")
    if language not in INDIC_CODES:
        raise ValueError(
            f"Detected source language {language!r} is not supported by this web flow; "
            "select a supported source language."
        )
    return language


def detect_source_language(
    video: Path, duration: float, model_dir: Path, ffmpeg: str
) -> tuple[str, list]:
    """Probe three parts of the recording on CPU using Bodhan's LID head."""
    model = BodhanRecognizer(model_dir, device="cpu")
    probes = []
    with tempfile.TemporaryDirectory(prefix="maya-lid-") as directory:
        for index, fraction in enumerate((0.2, 0.5, 0.8)):
            start = max(0.0, min(duration - 8.0, duration * fraction - 4.0))
            clip = Path(directory) / f"{index}.wav"
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-ss",
                    str(start),
                    "-i",
                    str(video),
                    "-t",
                    "8",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(clip),
                ],
                check=True,
                capture_output=True,
            )
            probes.append(model.model.identify(str(clip)))
    return choose_language(probes), probes


class WindowRecognizer(Protocol):
    """Interface shared by ASR engines that transcribe one audio window."""

    def transcribe(self, audio_path: Path, language: str) -> str: ...


class SraVaaniRecognizer:
    """Lazy wrapper for the SraVaani interface used in the GPU benchmark."""

    def __init__(self, model_dir: Path, device: str = "cuda"):
        from transformers import AutoModel

        self.model = (
            AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
            .to(device)
            .eval()
        )

    def transcribe(self, audio_path: Path, language: str) -> str:
        del language  # SraVaani infers the language from the audio.
        return self.model.transcribe([str(audio_path)], return_hypotheses=True)[0].text.strip()


class IndicConformerRecognizer:
    """Wrapper for the IndicConformer CTC interface benchmarked on CPU."""

    def __init__(self, model_dir: Path):
        from transformers import AutoConfig, AutoModel

        local_path = str(model_dir.resolve(strict=True))
        # The model's from_pretrained treats even local paths as Hub repository IDs.
        config = AutoConfig.from_pretrained(
            local_path, trust_remote_code=True, local_files_only=True
        )
        config.ts_folder = local_path
        self.model = AutoModel.from_config(config, trust_remote_code=True).to("cpu").eval()

    def transcribe(self, audio_path: Path, language: str) -> str:
        if language == "en":
            raise ValueError(
                "IndicConformerRecognizer does not support English ('en'); use FasterWhisperCPU"
            )
        import torch
        import torchaudio

        audio, rate = torchaudio.load(str(audio_path))
        audio = torch.mean(audio, dim=0, keepdim=True)
        if rate != 16000:
            audio = torchaudio.transforms.Resample(rate, 16000)(audio)
        with torch.inference_mode():
            return self.model(audio, language, "ctc").strip()


class FasterWhisperCPU:
    """Offline CPU-only fallback recognizer using faster-whisper for English."""

    def __init__(self, model_dir: Path, *, compute_type: str = "int8") -> None:
        from faster_whisper import WhisperModel

        local_path = str(Path(model_dir).resolve(strict=True))
        self.model = WhisperModel(
            local_path,
            device="cpu",
            compute_type=compute_type,
            local_files_only=True,
        )

    def transcribe(self, audio_path: Path, language: str) -> str:
        segments, _info = self.model.transcribe(
            str(audio_path),
            language=language,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


class BodhanRecognizer:
    """Lazy wrapper for the Bodhan flex Indic ASR interface used on the GPU worker.

    The benchmarked interface takes a path and a two-letter language code and
    returns text. The model package is imported from the model directory itself.
    """

    def __init__(self, model_dir: Path, device: str = "cuda"):
        import sys

        import torch

        local_path = str(Path(model_dir).resolve(strict=True))
        if local_path not in sys.path:
            sys.path.insert(0, local_path)
        from indic_transcribe import IndicTranscribe

        if device == "cpu":
            dtype = torch.float32
        elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        self.model = IndicTranscribe.from_pretrained(local_path, device=device, dtype=dtype)

    def transcribe(self, audio_path: Path, language: str) -> str:
        return str(self.model(str(audio_path), lang=language)).strip()


def fallback_backend_for_language(src_lang: str) -> str:
    """Return the canonical fallback ASR backend name for ``src_lang``."""
    lang_spec = LANG_REGISTRY.get(src_lang)
    if lang_spec is None:
        raise ValueError(f"unsupported ASR source language: {src_lang}")
    return lang_spec.asr_fallback


def select_fallback_recognizer(src_lang: str, fallback_dir: Path) -> WindowRecognizer:
    """Instantiate the language-appropriate CPU fallback recognizer."""
    backend = fallback_backend_for_language(src_lang)
    if backend == "Faster-Whisper":
        return FasterWhisperCPU(fallback_dir)
    if backend == "IndicConformer":
        return IndicConformerRecognizer(fallback_dir)
    raise ValueError(f"unsupported ASR fallback backend: {backend}")


PRIMARY_MODEL_IDS = {
    "bodhan": "bodhan-ai/indic-transcribe-flex",
    "sravaani": "ARTPARK-IISc/SraVaani-1.0",
    "indicconformer": "ai4bharat/indic-conformer-600m-multilingual",
}


def select_primary_recognizer(
    engine: str, src_lang: str, model_dir: Path, *, device: str = "cuda"
) -> WindowRecognizer:
    """Instantiate the measured primary ASR engine for a source language.

    Bodhan flex is the measured default for Indic sources and is not used for
    English. SraVaani remains available for comparison runs.
    """
    if engine not in PRIMARY_MODEL_IDS:
        raise ValueError(f"unsupported ASR primary engine: {engine}")
    if engine in {"bodhan", "indicconformer"} and src_lang == "en":
        raise ValueError(f"{engine} does not support English; use SraVaani or Faster-Whisper")
    if device not in {"cpu", "cuda"}:
        raise ValueError("primary ASR device must be cpu or cuda")
    if engine == "indicconformer":
        if device != "cpu":
            raise ValueError("IndicConformer worker supports CPU only")
        return IndicConformerRecognizer(model_dir)
    if engine == "bodhan":
        return (
            BodhanRecognizer(model_dir) if device == "cuda" else BodhanRecognizer(model_dir, device)
        )
    return (
        SraVaaniRecognizer(model_dir) if device == "cuda" else SraVaaniRecognizer(model_dir, device)
    )


@dataclass(frozen=True)
class ASRWindowResult:
    interval: Interval
    primary_text: str
    primary_quality: ASRQuality
    fallback_text: str | None
    fallback_quality: ASRQuality | None
    selected: str | None

    @property
    def chunk(self) -> ASRChunk | None:
        if self.selected is None:
            return None
        text = self.primary_text if self.selected == "primary" else self.fallback_text
        assert text is not None
        return ASRChunk(
            start_seconds=self.interval.start_seconds,
            end_seconds=self.interval.end_seconds,
            text=text,
        )


@dataclass(frozen=True)
class WorkerASRResult:
    """All observations and an unreviewed draft only when every window passes."""

    windows: list[ASRWindowResult]
    draft: ASRDraft | None


def _bound_resampled_chunk(chunk: ASRChunk, duration: float, sample_rate: int) -> ASRChunk:
    """Clamp at most one resampled sample; leave measured window evidence untouched."""
    if chunk.end_seconds <= duration:
        return chunk
    if chunk.end_seconds - duration > 1 / sample_rate or chunk.start_seconds >= duration:
        raise ValueError("ASR window exceeds source interval by more than resampling tolerance")
    return ASRChunk.model_validate({**chunk.model_dump(), "end_seconds": duration})


def transcribe_ingested_windows(
    job: Path,
    windows: list[Interval],
    primary: WindowRecognizer,
    fallback: WindowRecognizer,
    provenance: ASRProvenance,
    *,
    audio_path: Path | None = None,
) -> WorkerASRResult:
    """Bind worker observations to the existing job and unreviewed draft contract.

    Provenance is supplied by the worker and is self-reported, including model
    identities. Returned window observations must be retained with the draft.
    """
    source, ingest = _verified_ingest(job)
    if provenance.language != source.source_language:
        raise ValueError("ASR language differs from declared source language")
    settings = provenance.settings
    if settings.get("timestamp_granularity") != "window":
        raise ValueError("worker provenance must declare window timestamp granularity")
    if not all(
        isinstance(settings.get(key), str) and settings[key]
        for key in ("primary_model", "fallback_model", "fallback_revision", "fallback_sha256")
    ):
        raise ValueError("worker provenance must identify both models")
    if not re.fullmatch(r"[a-f0-9]{64}", str(settings["fallback_sha256"])) or not re.fullmatch(
        r"(?:[a-f0-9]{40}|[a-f0-9]{64})", str(settings["fallback_revision"])
    ):
        raise ValueError("fallback model revision and SHA-256 must be valid digests")
    if (
        source.source_language == "en"
        and "indic-conformer" in str(settings["fallback_model"]).lower()
    ):
        raise ValueError("English ASR fallback must use faster-whisper, not IndicConformer")
    asr_audio = Path(audio_path) if audio_path is not None else job / ingest.excerpt_audio.path
    if audio_path is not None:
        with wave.open(str(asr_audio), "rb") as stream:
            if (
                stream.getframerate() != 16000
                or stream.getnchannels() != 1
                or stream.getsampwidth() != 2
                or stream.getcomptype() != "NONE"
            ):
                raise ValueError("worker ASR audio must be 16 kHz mono PCM16 WAV")
            if (
                abs(stream.getnframes() / stream.getframerate() - source.excerpt.duration_seconds)
                > 1 / 16000
            ):
                raise ValueError("worker ASR audio duration differs from the source excerpt")
    results = transcribe_windows(asr_audio, source.source_language, windows, primary, fallback)
    source_after, ingest_after = _verified_ingest(job)
    if source_after != source or ingest_after != ingest:
        raise ValueError("ingestion record changed during recognition")
    chunks = [result.chunk for result in results]
    if any(chunk is None for chunk in chunks):
        return WorkerASRResult(results, None)
    with wave.open(str(asr_audio), "rb") as stream:
        sample_rate = stream.getframerate()
    bounded_chunks = [
        _bound_resampled_chunk(chunk, source.excerpt.duration_seconds, sample_rate)
        for chunk in chunks
        if chunk is not None
    ]
    draft = prepare_asr_draft(
        source,
        ingest.excerpt_audio,
        source.excerpt,
        provenance,
        bounded_chunks,
    )
    return WorkerASRResult(results, draft)


def transcribe_windows(
    audio_path: Path,
    language: str,
    windows: list[Interval],
    primary: WindowRecognizer,
    fallback: WindowRecognizer,
) -> list[ASRWindowResult]:
    """Screen each window and use fallback on a flagged primary observation.

    Input boundaries are not word alignments. Any window where both observations
    are flagged has no selected transcript and must be reviewed or retried.
    """
    if not windows:
        raise ValueError("at least one ASR window is required")
    if language == "en" and isinstance(fallback, IndicConformerRecognizer):
        raise ValueError("English ASR fallback must use FasterWhisperCPU, not IndicConformer")
    with wave.open(str(audio_path), "rb") as source:
        if source.getcomptype() != "NONE":
            raise ValueError("ASR windows require uncompressed WAV audio")
        rate = source.getframerate()
        frames = source.getnframes()
        previous_end = 0.0
        for window in windows:
            if window.start_seconds < previous_end or window.end_seconds > frames / rate:
                raise ValueError("ASR windows must be ordered and within the excerpt")
            if round(window.end_seconds * rate) <= round(window.start_seconds * rate):
                raise ValueError("ASR window is shorter than one audio sample")
            previous_end = window.end_seconds
        results = []
        with tempfile.TemporaryDirectory(prefix="maya-asr-") as directory:
            clip = Path(directory) / "window.wav"
            for window in windows:
                start = round(window.start_seconds * rate)
                end = round(window.end_seconds * rate)
                source.setpos(start)
                samples = source.readframes(end - start)
                expected_bytes = (end - start) * source.getnchannels() * source.getsampwidth()
                if len(samples) != expected_bytes:
                    raise ValueError("ASR excerpt is truncated")
                with wave.open(str(clip), "wb") as out:
                    out.setnchannels(source.getnchannels())
                    out.setsampwidth(source.getsampwidth())
                    out.setframerate(rate)
                    out.writeframes(samples)
                text = primary.transcribe(clip, language)
                quality = screen_asr(text, language)
                fallback_text = None
                fallback_quality = None
                selected = "primary"
                if quality.flags:
                    fallback_text = fallback.transcribe(clip, language)
                    fallback_quality = screen_asr(fallback_text, language)
                    selected = "fallback" if not fallback_quality.flags else None
                measured_window = Interval(start_seconds=start / rate, end_seconds=end / rate)
                results.append(
                    ASRWindowResult(
                        measured_window, text, quality, fallback_text, fallback_quality, selected
                    )
                )
    return results


# Execute a worker attempt and retain the recognition receipts.
class _LazyRecognizer:
    """Construct a recognizer only when a window actually needs it."""

    def __init__(self, factory):
        self._factory = factory
        self._inner = None

    def transcribe(self, audio_path: Path, language: str) -> str:
        if self._inner is None:
            self._inner = self._factory()
        return self._inner.transcribe(audio_path, language)


def model_tree_digest(directory: Path) -> str:
    """Bind relative names and bytes of a local, non-symlinked model tree."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("model directory must exist and not be a symlink")
    files = []
    for parent, directories, names in os.walk(directory, followlinks=False):
        # Importing model code writes bytecode caches into a writable model
        # directory. Caches are not model assets and must not change the digest.
        directories[:] = sorted(
            name for name in directories if name not in {"__pycache__", ".cache"}
        )
        for name in [*directories, *names]:
            if (Path(parent) / name).is_symlink():
                raise ValueError("model directory must not contain symlinks")
        for name in names:
            if name.endswith((".pyc", ".pyo")):
                continue
            path = Path(parent) / name
            if not path.is_file():
                raise ValueError("model assets must be regular files")
            files.append(path)
    if not files:
        raise ValueError("model directory is empty")
    tree = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(directory).as_posix()):
        name = path.relative_to(directory).as_posix().encode()
        content = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                content.update(chunk)
        tree.update(len(name).to_bytes(8, "big"))
        tree.update(name)
        tree.update(content.digest())
    return tree.hexdigest()


def run_worker(
    *,
    job: Path,
    windows_file: Path,
    output: Path,
    primary_dir: Path,
    primary_revision: str,
    primary_engine: str | None = None,
    fallback_dir: Path,
    fallback_revision: str,
    asr_audio: Path | None = None,
    primary_device: str = "cuda",
) -> dict:
    """Write a new output directory, retaining incomplete artifacts on failure."""
    if output.resolve().is_relative_to(job.resolve()):
        raise ValueError("worker output must be outside the job directory")
    if primary_device not in {"cpu", "cuda"}:
        raise ValueError("primary ASR device must be cpu or cuda")
    source, ingest = _verified_ingest(job)
    window_bytes = windows_file.read_bytes()
    raw_windows = json.loads(window_bytes)
    if not isinstance(raw_windows, list):
        raise ValueError("windows file must contain a JSON array")
    windows = [Interval.model_validate(item) for item in raw_windows]
    if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", fallback_revision):
        raise ValueError("fallback revision must be a full commit or SHA-256")
    asr_audio_sha256 = None
    if asr_audio is not None:
        asr_audio = Path(asr_audio)
        if asr_audio.is_symlink() or not asr_audio.is_file():
            raise ValueError("worker ASR audio must be a regular file")
        asr_audio_sha256 = hashlib.sha256(asr_audio.read_bytes()).hexdigest()
    primary_hash = model_tree_digest(primary_dir)
    fallback_hash = model_tree_digest(fallback_dir)
    fallback_backend = fallback_backend_for_language(source.source_language)
    if primary_engine is None:
        primary_engine = "sravaani" if source.source_language == "en" else "bodhan"
    if primary_engine not in PRIMARY_MODEL_IDS:
        raise ValueError(f"unsupported ASR primary engine: {primary_engine}")
    if primary_engine == "bodhan" and source.source_language == "en":
        raise ValueError("Bodhan flex does not support English; use SraVaani")
    if fallback_backend == "Faster-Whisper":
        fallback_tag = "faster-whisper"
        fallback_model_id = "dropbox-dash/faster-whisper-large-v3-turbo"
    elif fallback_backend == "IndicConformer":
        fallback_tag = "indicconformer"
        fallback_model_id = "ai4bharat/indic-conformer-600m-multilingual"
    else:
        raise ValueError(f"unsupported ASR fallback backend: {fallback_backend}")
    engine_prefix = {
        "bodhan": "bodhan-flex",
        "sravaani": "sravaani",
        "indicconformer": "indicconformer",
    }[primary_engine]
    engine = f"{engine_prefix}-{fallback_tag}-window-worker"
    primary_model_id = PRIMARY_MODEL_IDS[primary_engine]
    provenance = ASRProvenance(
        engine=engine,
        engine_version=version("transformers"),
        model_id=primary_model_id,
        model_revision=primary_revision,
        model_files_sha256=primary_hash,
        language=source.source_language,
        settings={
            "device": primary_device,
            "timestamp_granularity": "window",
            "primary_engine": primary_engine,
            "primary_model": primary_model_id,
            "fallback_model": fallback_model_id,
            "fallback_revision": fallback_revision,
            "fallback_sha256": fallback_hash,
            "fallback_device": "cpu",
            **(
                {
                    "asr_audio_sha256": asr_audio_sha256,
                    "asr_audio_sample_rate": 16000,
                    "asr_audio_channels": 1,
                }
                if asr_audio_sha256 is not None
                else {}
            ),
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    primary: WindowRecognizer = (
        SraVaaniRecognizer(primary_dir)
        if primary_engine == "sravaani" and primary_device == "cuda"
        else SraVaaniRecognizer(primary_dir, primary_device)
        if primary_engine == "sravaani"
        else select_primary_recognizer(primary_engine, source.source_language, primary_dir)
        if primary_device == "cuda"
        else select_primary_recognizer(
            primary_engine, source.source_language, primary_dir, device=primary_device
        )
    )
    fallback: WindowRecognizer = _LazyRecognizer(
        lambda: (
            FasterWhisperCPU(fallback_dir)
            if fallback_backend == "Faster-Whisper"
            else IndicConformerRecognizer(fallback_dir)
        )
    )
    result = transcribe_ingested_windows(
        job, windows, primary, fallback, provenance, audio_path=asr_audio
    )
    if (
        model_tree_digest(primary_dir) != primary_hash
        or model_tree_digest(fallback_dir) != fallback_hash
    ):
        raise ValueError("model assets changed during recognition")
    observations = []
    for item in result.windows:
        observations.append(
            {
                "interval": item.interval.model_dump(mode="json"),
                "primary_text": item.primary_text,
                "primary_flags": list(item.primary_quality.flags),
                "primary_warnings": list(item.primary_quality.warnings),
                "fallback_text": item.fallback_text,
                "fallback_warnings": (
                    list(item.fallback_quality.warnings)
                    if item.fallback_quality is not None
                    else None
                ),
                "fallback_flags": (
                    list(item.fallback_quality.flags) if item.fallback_quality is not None else None
                ),
                "selected": item.selected,
            }
        )
    if result.draft is not None:
        write_record_new(output / "asr.json", result.draft)
    receipt = {
        "schema_version": "1.0",
        "record_type": "maya_asr_worker_receipt",
        "status": "unreviewed" if result.draft is not None else "review_required",
        "job_id": source.job_id,
        "source_sha256": source.source_sha256,
        "audio_sha256": ingest.excerpt_audio.sha256,
        "windows_sha256": hashlib.sha256(window_bytes).hexdigest(),
        "provenance": provenance.model_dump(mode="json"),
        "asr_digest": digest(result.draft) if result.draft is not None else None,
        "windows": observations,
    }
    with (output / "receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return receipt
