"""Local, review-only FastAPI surface for an explicitly selected dubbing job.

Preview generation needs explicit per-run Metal authorization. Groq suggestions
are requested separately during review. Workers are injectable for offline testing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from maya_dub.bundles.io import contained_file, read_record, write_record_new
from maya_dub.config import LocalAsrConfig
from maya_dub.contracts import TranscriptRecord, digest
from maya_dub.mixed_slack import MixedSlackMasterReceipt
from maya_dub.request_export import export_request
from maya_dub.review import approve_review, load_snapshot
from maya_dub.rubberband import RubberbandBackend
from maya_dub.segment_redub import finalize_single_segment_redub, prepare_segment_redub
from maya_dub.speech_activity import Interval as ActivityInterval
from maya_dub.speech_activity import SpeechActivityResult
from maya_dub.translation_checkpoint import TranslationCheckpoint, apply_translation_checkpoint
from maya_dub.translation_draft import TranslationDraft


@dataclass(frozen=True)
class ReviewPaths:
    """All accessible paths are supplied by the local operator, not the browser."""

    job: Path
    request_bundle: Path | None = None
    draft: Path | None = None
    checkpoint: Path | None = None
    original: Path | None = None
    dubbed: Path | None = None
    result_bundle: Path | None = None
    gpu: Path | None = None
    wheel: Path | None = None
    activity_json: Path | None = None
    vocals_wav: Path | None = None
    ambient_wav: Path | None = None
    derived_root: Path | None = None
    max_speed: float = 1.18
    rubberband_backend: RubberbandBackend = "auto"
    ffmpeg: str = "ffmpeg"
    rubberband_cli: str = "rubberband"
    timeout_seconds: float = 600
    allow_unevaluated: bool = False
    local_config: Path | None = None


RUN_NAME = re.compile(r"attempt-[0-9a-f]{32}")
THUMBNAIL_NAME = "dub-thumbnail.jpg"


def _versioned_media_url(base: str, path: Path | None) -> str:
    """Give a stable media URL a file-version query so clients refetch ranges.

    Browsers cache duration/content-length per URL; when the selected attempt
    changes, a stale byte range can exceed the new file and produce 416 loops.
    """
    if path is None:
        return base
    try:
        version = int(path.stat().st_mtime_ns)
    except OSError:
        version = 0
    return f"{base}?v={version}"


def attempt_video(job: Path, run: str) -> Path | None:
    """Return one attempt's review video, rejecting names outside the job."""
    if not RUN_NAME.fullmatch(run):
        return None
    video = job / "review-ui-runs" / run / "review-dub.mp4"
    if (
        video.parent.parent.is_symlink()
        or video.parent.is_symlink()
        or video.is_symlink()
        or not video.is_file()
    ):
        return None
    if (video.parent / "redub-edits.json").is_file():
        try:
            status = json.loads((video.parent / "status.json").read_text(encoding="utf-8"))
            if status.get("status") != "review_required" or status.get("stage") != "complete":
                return None
        except (OSError, ValueError, AttributeError):
            return None
    return video


def completed_attempts(job: Path) -> list[Path]:
    """List attempts that have a finished review video, newest first."""
    runs = job / "review-ui-runs"
    if runs.is_symlink() or not runs.is_dir():
        return []
    attempts: list[Path] = []
    for path in runs.iterdir():
        if path.is_symlink() or not path.is_dir() or not RUN_NAME.fullmatch(path.name):
            continue
        if attempt_video(job, path.name) is None:
            continue
        attempts.append(path)
    attempts.sort(key=lambda item: (item / "review-dub.mp4").stat().st_mtime, reverse=True)
    return attempts


def _render_thumbnail(video: Path, ffmpeg: str, seek_seconds: float) -> bytes:
    """Read one frame of the saved dub and encode it as a small JPEG."""
    for offset in dict.fromkeys((seek_seconds, 0.0)):
        rendered = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-ss",
                str(offset),
                "-threads",
                "1",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-an",
                "-vf",
                "scale=480:480:force_original_aspect_ratio=decrease",
                "-threads",
                "1",
                "-c:v",
                "mjpeg",
                "-q:v",
                "4",
                "-f",
                "image2pipe",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
        if rendered.stdout:
            return rendered.stdout
    raise ValueError("the dubbed video has no thumbnail frame")


def segment_timing(directory: Path) -> dict[str, dict[str, Any]]:
    """Source slot and dub placement per segment for the review list."""
    timing: dict[str, dict[str, Any]] = {}
    segmentation = directory / "segmentation.json"
    if segmentation.is_file():
        try:
            raw = json.loads(segmentation.read_text(encoding="utf-8"))
            rows = raw.get("segments", {})
            rows = rows.get("segments", []) if isinstance(rows, dict) else rows
            for row in rows:
                start = float(row["start_seconds"])
                slot_end = float(row["slot_end_seconds"])
                timing[row["segment_id"]] = {
                    "start_seconds": round(start, 3),
                    "end_seconds": round(float(row["end_seconds"]), 3),
                    "slot_seconds": round(slot_end - start, 3),
                }
        except (OSError, ValueError, KeyError, TypeError):
            pass
    placements = directory / "placements.json"
    if placements.is_file():
        try:
            for row in json.loads(placements.read_text(encoding="utf-8")):
                entry = timing.setdefault(row["segment_id"], {})
                entry["dub_start_seconds"] = round(float(row["start_sample"]) / 24000, 3)
                entry["dub_end_seconds"] = round(float(row["end_sample"]) / 24000, 3)
                entry["tempo"] = row.get("tempo")
                entry["silent"] = bool(row.get("overflow_fallback"))
                entry["timing_overflow"] = bool(row.get("timing_overflow"))
                entry["delay_seconds"] = row.get("delay_seconds", 0)
                entry["speech_cut_seconds"] = row.get("speech_cut_seconds", 0)
                entry["speech_omitted"] = bool(row.get("speech_omitted"))
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return timing


def attempt_metadata(attempt: Path) -> dict[str, Any]:
    """Best-effort language, duration and status labels for the library."""
    source_language = target_language = None
    report = attempt / "translation-report.json"
    if report.is_file():
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
            source_language = data.get("source_language")
            target_language = data.get("target_language")
        except (OSError, ValueError):
            pass
    duration = None
    review_warnings = []
    placements = attempt / "placements.json"
    if placements.is_file():
        try:
            rows = json.loads(placements.read_text(encoding="utf-8"))
            duration = max(float(row["end_sample"]) for row in rows) / 24000.0
            originals = sum(bool(row.get("source_audio_fallback")) for row in rows)
            omitted = sum(
                bool(row.get("overflow_fallback") or row.get("speech_omitted")) for row in rows
            )
            cut = sum(float(row.get("speech_cut_seconds") or 0) > 0 for row in rows)
            timing = sum(
                bool(row.get("timing_overflow"))
                or float(row.get("delay_seconds") or 0) > 0.001
                or float(row.get("tempo") or 0) > 1.23
                for row in rows
            )
            for count, label in (
                (originals, "with original speech"),
                (omitted, "without dubbed speech"),
                (cut, "cut at the video end"),
                (timing, "with timing warnings"),
            ):
                if count:
                    review_warnings.append(f"{count} passage(s) {label}")
        except (OSError, ValueError, KeyError, TypeError):
            duration = None
    status = None
    status_path = attempt / "status.json"
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8")).get("status")
        except (OSError, ValueError):
            status = None
    return {
        "source_language": source_language,
        "target_language": target_language,
        "duration_seconds": round(duration, 3) if duration else None,
        "status": status,
        "review_warnings": review_warnings,
    }


class LocalConfig(LocalAsrConfig):
    """Operator-owned paths: browsers cannot choose the Python executable or model paths."""

    pipeline_python: Path
    english_asr: LocalAsrConfig | None = None
    indic_to_english_model: Path | None = None
    indic_to_english_revision: str | None = None
    english_to_indic_model: Path | None = None
    english_to_indic_revision: str | None = None
    translation_python: Path | None = None
    mimi_dir: Path | None = None
    voice_encoder_dir: Path | None = None
    maya_model_dir: Path | None = None
    groq_budget: int = Field(default=0, ge=0)
    groq_retry_reserve: int = Field(default=8, ge=0)
    groq_polish_share: float = Field(default=0.4, ge=0.0, le=1.0)
    groq_polish: Literal["all", "off"] = "all"


def load_local_config(path: Path) -> LocalConfig:
    """Resolve JSON paths relative to the config file while preserving venv executables."""
    path = path.expanduser().absolute()
    config = LocalConfig.model_validate_json(path.read_bytes())

    def resolve_paths(section: LocalAsrConfig) -> dict[str, Path]:
        return {
            name: Path(os.path.abspath(path.parent / value.expanduser()))
            for name, value in section
            if isinstance(value, Path)
        }

    resolved = resolve_paths(config)
    if config.english_asr is not None:
        english = config.english_asr.model_copy(update=resolve_paths(config.english_asr))
        return config.model_copy(update={**resolved, "english_asr": english})
    return config.model_copy(update=resolved)


@dataclass(frozen=True)
class ModelSetup:
    field: str
    name: str
    repo: str
    files: tuple[str, ...]
    folder: str
    revision: str | None = None
    gated: bool = False
    translation: bool = False
    env_dir: str | None = None


MODEL_SETUP = (
    ModelSetup(
        "asr_model",
        "Indic speech recognition",
        "bodhan-ai/indic-transcribe-flex",
        ("config.json", "model.safetensors", "indic_transcribe.py"),
        "bodhan",
        gated=True,
    ),
    ModelSetup(
        "asr_fallback",
        "Indic speech recognition fallback",
        "ai4bharat/indic-conformer-600m-multilingual",
        ("config.json", "assets/encoder.onnx", "assets/ctc_decoder.onnx"),
        "indicconformer",
        gated=True,
    ),
    ModelSetup(
        "english_asr.asr_model",
        "English speech recognition",
        "ARTPARK-IISc/SraVaani-1.0",
        ("config.json", "model-asr.fp16.ts", "preproc.pt", "tokenizer.model"),
        "sravaani",
        gated=True,
    ),
    ModelSetup(
        "english_asr.asr_fallback",
        "English speech recognition fallback",
        "dropbox-dash/faster-whisper-large-v3-turbo",
        ("config.json", "model.bin", "tokenizer.json"),
        "faster-whisper",
    ),
    ModelSetup(
        "indic_to_english_model",
        "Indic to English translation",
        "ai4bharat/indictrans2-indic-en-dist-200M",
        ("config.json", "tokenizer_config.json", "model.SRC", "model.TGT"),
        "indictrans2-indic-en",
        gated=True,
        translation=True,
    ),
    ModelSetup(
        "english_to_indic_model",
        "English to Indic translation",
        "ai4bharat/indictrans2-en-indic-1B",
        ("config.json", "tokenizer_config.json", "model.SRC", "model.TGT"),
        "indictrans2-en-indic",
        gated=True,
        translation=True,
    ),
    ModelSetup(
        "maya_model_dir",
        "Maya voice generation",
        "maya-research/maya2-native",
        (
            "maya3_config.json",
            "backbone/config.json",
            "backbone/tokenizer.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ),
        "maya",
        revision="87a83efdd6551e038246b6b37836a6264713eec3",
    ),
    ModelSetup(
        "mimi_dir",
        "Maya audio codec",
        "kyutai/mimi",
        ("config.json", "model.safetensors"),
        "mimi",
        revision="89091b3e466eb6a9d11e537bf26b144f194978f7",
        env_dir="MAYA3_MIMI_DIR",
    ),
    ModelSetup(
        "voice_encoder_dir",
        "Maya speaker encoder",
        "speechbrain/spkrec-ecapa-voxceleb",
        ("hyperparams.yaml", "embedding_model.ckpt"),
        "ecapa",
        revision="0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
        env_dir="MAYA3_ECAPA_DIR",
    ),
)


def _setup_hf_cli(config: LocalConfig) -> str:
    sibling = config.pipeline_python.with_name("hf")
    return str(sibling) if sibling.is_file() and os.access(sibling, os.X_OK) else "hf"


def _model_download_command(field: str) -> str:
    return f".venv/bin/indicdub-review --download-model {field}"


def _cached_model_folder(repo: str, revision: str) -> Path:
    hf_home = Path(
        os.environ.get("HF_HOME")
        or Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    ).expanduser()
    cache = Path(
        os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or hf_home / "hub"
    ).expanduser()
    return cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def _model_file_present(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _missing_model_files(model: ModelSetup, path: Path | None) -> list[str]:
    if path is None:
        return []
    missing = [name for name in model.files if not _model_file_present(path / name)]
    if model.translation and not any(
        _model_file_present(path / name) for name in ("model.safetensors", "pytorch_model.bin")
    ):
        missing.append("model.safetensors")
    return missing


def _linked_model_folder(model: ModelSetup, path: Path) -> bool:
    return model.revision is None and (
        path.is_symlink()
        or (model.translation and any(item.is_symlink() for item in path.rglob("*")))
    )


def _find_local_model(
    model: ModelSetup, expected: Path | None, revision: str, profile_path: Path
) -> Path | None:
    """Look in known model folders and the pinned Hub snapshot without a disk-wide scan."""
    names = (model.folder, model.repo.rsplit("/", 1)[-1])
    roots = [
        profile_path.parent.parent / "models",
        Path.home() / "models",
        Path.home() / "Downloads",
    ]
    if expected is not None:
        roots.insert(0, expected.parent)
    if root := os.environ.get("INDICDUB_MODEL_DIR"):
        roots.insert(0, Path(root).expanduser().absolute())
    candidates = [_cached_model_folder(model.repo, revision)]
    candidates.extend(
        root / name
        for root in roots
        for alias in names
        for name in (alias, f"{alias}-{revision[:8]}")
    )
    for candidate in dict.fromkeys(candidates):
        if (
            candidate != expected
            and candidate.is_dir()
            and not _missing_model_files(model, candidate)
        ):
            return candidate
    return None


def _display_model_path(path: Path | None) -> str | None:
    if path is None:
        return None
    home = Path.home()
    return str(Path("~") / path.relative_to(home)) if path.is_relative_to(home) else str(path)


def local_model_setup(
    config: LocalConfig, *, discover_from: Path | None = None
) -> list[dict[str, Any]]:
    """Inspect local model files and prepare arguments for the terminal downloader."""
    models = []
    for model in MODEL_SETUP:
        profile = config.english_asr if model.field.startswith("english_asr.") else config
        field = model.field.rsplit(".", 1)[-1]
        path = getattr(profile, field, None)
        revision = model.revision or getattr(
            profile, field.removesuffix("_model") + "_revision", None
        )
        has_revision = revision is not None and re.fullmatch(r"[a-f0-9]{40}", revision) is not None
        override = os.environ.get(model.env_dir) if model.env_dir else None
        if path is None and override:
            path = Path(override).expanduser().absolute()
        configured_dir = path is not None
        if path is None and model.revision is not None:
            path = _cached_model_folder(model.repo, model.revision)
        missing = _missing_model_files(model, path)
        linked = path is not None and _linked_model_folder(model, path)
        if path is None or not has_revision:
            status = "unconfigured"
        elif linked:
            status = "linked"
        else:
            status = "missing" if missing else "present"
        found = None
        if discover_from is not None and status != "present" and has_revision and revision:
            found = _find_local_model(model, path, revision, discover_from)
        download_args = None
        if status == "missing" and configured_dir and revision is not None:
            download_args = [
                _setup_hf_cli(config),
                "download",
                model.repo,
                "--revision",
                revision,
                "--local-dir",
                str(path),
            ]
            if model.translation:
                download_args.extend(["--exclude", "pytorch_model.bin"])
        models.append(
            {
                "field": model.field,
                "name": model.name,
                "url": f"https://huggingface.co/{model.repo}",
                "gated": model.gated,
                "path": str(path) if path is not None else None,
                "status": status,
                "missing": missing,
                "download_args": download_args,
                "found_path": _display_model_path(found),
                "expected_path": _display_model_path(path),
                "needs_local_copy": (
                    (found is not None and _linked_model_folder(model, found)) or linked
                ),
            }
        )
    return models


async def hugging_face_access() -> dict[str, Any]:
    """Check read access to the app's fixed gated repos using the local HF login."""
    try:
        import httpx
        from huggingface_hub import get_token
    except ImportError:
        return {"state": "runtime_missing", "reports": []}
    if os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}:
        return {"state": "offline", "reports": []}
    gated = [model for model in MODEL_SETUP if model.gated]
    token = get_token()
    if not token:
        return {
            "state": "sign_in_required",
            "reports": [
                {"name": model.name, "repo": model.repo, "access": "sign_in_required"}
                for model in gated
            ],
        }
    async with httpx.AsyncClient(
        base_url="https://huggingface.co",
        headers={"Authorization": f"Bearer {token}"},
        timeout=5.0,
        follow_redirects=False,
    ) as http:
        try:
            account = await http.get("/api/whoami-v2")
        except httpx.HTTPError:
            return {"state": "unavailable", "reports": []}
        if account.status_code in {401, 403}:
            return {"state": "invalid_login", "reports": []}
        if not account.is_success:
            return {"state": "unavailable", "reports": []}

        async def check(model: ModelSetup) -> dict[str, str]:
            try:
                response = await http.get(f"/api/models/{model.repo}/auth-check")
            except httpx.HTTPError:
                access = "unavailable"
            else:
                if response.is_success:
                    access = "granted"
                elif response.status_code in {401, 403}:
                    access = "needs_access"
                else:
                    access = "unavailable"
            return {"name": model.name, "repo": model.repo, "access": access}

        return {"state": "checked", "reports": await asyncio.gather(*(check(m) for m in gated))}


def local_runtime_issues(config: LocalConfig, *, show_paths: bool = True) -> list[str]:
    """Check interpreters and tools without loading models or touching Metal."""
    issues = [
        f"Install {tool} and put it on PATH."
        for tool in ("ffmpeg", "ffprobe", "rubberband")
        if shutil.which(tool) is None
    ]
    mac_version = platform.mac_ver()[0]
    if platform.machine() != "arm64" or not mac_version:
        issues.append("Local dubbing requires a native Apple Silicon macOS environment.")
    elif int(mac_version.split(".", 1)[0]) < 26:
        issues.append("This setup uses an MLX wheel that requires macOS 26 or later.")

    pipeline = [
        "maya_dub",
        "mlx",
        "maya2_mlx",
        "torch",
        "torchaudio",
        "transformers",
        "silero_vad",
        "onnxruntime",
        "librosa",
        "faster_whisper",
        "demucs",
    ]
    translation = ["maya_dub", "transformers", "IndicTransToolkit"]
    for label, executable, modules in (
        ("pipeline_python", config.pipeline_python, pipeline),
        ("translation_python", config.translation_python or config.pipeline_python, translation),
    ):
        location = f" ({executable})" if show_paths else ""
        if not executable.is_file() or not os.access(executable, os.X_OK):
            issues.append(f"Set {label} to the Python executable in its environment{location}.")
            continue
        try:
            probe = subprocess.run(
                [
                    str(executable),
                    "-I",
                    "-c",
                    "import importlib.util,json,sys; "
                    "print(json.dumps([n for n in sys.argv[1:] "
                    "if importlib.util.find_spec(n) is None]))",
                    *modules,
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            missing = json.loads(probe.stdout)
        except (OSError, subprocess.SubprocessError, ValueError):
            issues.append(f"Could not check dependencies in {label}{location}.")
        else:
            if missing:
                issues.append(f"Install these packages in {label}: {', '.join(missing)}")
    return issues


def local_setup_issues(config: LocalConfig) -> list[str]:
    """Check the local profile without inference."""
    issues = local_runtime_issues(config)
    for model in local_model_setup(config):
        if model["status"] == "missing":
            issues.append(
                f"{model['field']} at {model['path']} is missing {', '.join(model['missing'])}."
            )
        elif model["status"] == "linked":
            issues.append(f"Use a regular local directory for {model['field']} at {model['path']}.")
        elif model["status"] == "unconfigured" and not model["field"].startswith("english_asr."):
            issues.append(f"Set the model directory and revision for {model['field']}.")
    return issues


class LocalRun(BaseModel):
    model_config = {"extra": "forbid"}
    video_path: Path
    source_language: str = "auto"
    target_language: str
    keep_background: bool = True
    allow_groq: bool = False
    execute_metal: bool = False


class DeleteLocalVideo(BaseModel):
    model_config = {"extra": "forbid"}
    video_path: Path


def _local_asr_for_source(config: LocalConfig, source_language: str) -> LocalAsrConfig:
    if source_language != "en":
        return config
    english = config.english_asr
    if english is None:
        raise ValueError("English source requires local SraVaani and Faster-Whisper model folders.")
    english.validate_directories()
    return english


def build_local_pipeline_command(
    local_config: LocalConfig,
    request: LocalRun,
    output: Path,
    *,
    pipeline_config: Path | None = None,
) -> list[str]:
    """Build the automated review-preview command.

    The reference is always cleaned with Demucs vocals plus the measured
    noise-floor gate, so the clone does not inherit the recording's noise floor
    even if the CLI default changes later.
    """
    command = [str(local_config.pipeline_python), "-m", "maya_dub.cli"]
    if pipeline_config is not None:
        command.extend(["--config", str(pipeline_config)])
    command.extend(
        [
            "dub-local",
            str(request.video_path),
            str(output),
            "--source-language",
            request.source_language,
            "--target-language",
            request.target_language,
            "--execute-metal",
            "--reference-method",
            "speech_clean",
        ]
    )
    asr = _local_asr_for_source(local_config, request.source_language)
    for field in LocalAsrConfig.model_fields:
        command.extend(["--" + field.replace("_", "-"), str(getattr(asr, field))])
    if request.source_language == "auto" and local_config.english_asr is not None:
        for field in LocalAsrConfig.model_fields:
            command.extend(
                [
                    "--english-" + field.replace("_", "-"),
                    str(getattr(local_config.english_asr, field)),
                ]
            )
    for field in (
        "indic_to_english_model",
        "indic_to_english_revision",
        "english_to_indic_model",
        "english_to_indic_revision",
        "translation_python",
        "mimi_dir",
        "voice_encoder_dir",
        "maya_model_dir",
    ):
        value = getattr(local_config, field)
        if value is not None:
            command.extend(["--" + field.replace("_", "-"), str(value)])
    if not request.keep_background:
        command.append("--mute-background")
    return command


def review_source_jobs(workspace: Path) -> Path:
    """Keep new source jobs with the library and preserve legacy cache boundaries."""
    workspace = workspace.resolve()
    if workspace.parent.name == "artifacts":
        return workspace.parent
    return workspace / "source-jobs"


class Edit(BaseModel):
    segment_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=10000)


class RedubEdit(Edit):
    reviewer: str = Field(default="local-operator", min_length=1, max_length=128)
    notes: list[str] = Field(default_factory=list)


class LocalRedubEdit(Edit):
    execute_metal: bool = False


class QueuePassageEdit(BaseModel):
    run: str
    segment_id: str = Field(min_length=1, max_length=128)
    text: str | None = Field(default=None, max_length=10000)


class StartQueuedRedub(BaseModel):
    run: str
    expected_edits: dict[str, str]
    execute_metal: bool = False


class PendingPassages(BaseModel):
    edits: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class LocalRedubJob:
    attempt: Path
    edits: dict[str, str]
    from_queue: bool = False


def _pending_passages(attempt: Path) -> PendingPassages:
    queue = attempt / "pending-redub.json"
    return read_record(queue, PendingPassages) if queue.exists() else PendingPassages()


def _replace_review_record(path: Path, record: BaseModel) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(record.model_dump_json() + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class GroqRetryRequest(BaseModel):
    model_config = {"extra": "forbid"}
    segment_id: str = Field(min_length=1, max_length=128)
    fresh: bool = False


class GroqProposal(BaseModel):
    candidate: str = Field(min_length=1)
    uncertainty: str | None = None
    measured_seconds: float | None
    slot_seconds: float = Field(gt=0)


def prepare_groq_retry(
    attempt: Path, segment_id: str, client: Any, *, fresh: bool = False
) -> dict[str, Any]:
    """Generate a review-only proposal from this attempt's recorded evidence."""
    from maya_dub.groq_rewrite import request_measured_rewrite

    checkpoint = read_record(attempt / "translation-checkpoint.json", TranslationCheckpoint)
    draft = read_record(attempt / "translation-draft.json", TranslationDraft)
    if (
        checkpoint.draft_digest != digest(draft)
        or checkpoint.target_language != draft.translation.target_language
        or [row.segment_id for row in checkpoint.segments]
        != [item.segment_id for item in draft.translation.translations]
        or any(row.source != draft.source_texts.get(row.segment_id) for row in checkpoint.segments)
    ):
        raise ValueError("checkpoint does not match the translation draft")
    rows = checkpoint.segments
    matches = [i for i, row in enumerate(rows) if row.segment_id == segment_id]
    if len(matches) != 1:
        raise ValueError("passage is not in the selected attempt")
    index = matches[0]
    row = rows[index]
    generated = json.loads((attempt / "generation.json").read_text(encoding="utf-8"))
    items = {item["segment_id"]: item for item in generated}
    timing = segment_timing(attempt).get(segment_id, {})
    if len(items) != len(generated) or segment_id not in items or not timing.get("slot_seconds"):
        raise ValueError("this passage has no saved audio and slot measurement")
    item = items[segment_id]
    source_audio = item.get("variant") == "source_audio_fallback"
    audio = item.get("speech_audio") or item["audio"]
    seconds = None if source_audio else float(audio["duration_seconds"])
    if seconds is not None and not (0 < seconds < float("inf")):
        raise ValueError("this passage has no positive measured audio duration")

    def neighbor(position: int) -> dict[str, str] | None:
        if not 0 <= position < len(rows):
            return None
        nearby = rows[position]
        take = items.get(nearby.segment_id, {})
        wording = take.get("text") if take.get("variant") != "source_audio_fallback" else None
        return {"source": nearby.source, "translation": wording or nearby.target}

    slot = timing["slot_seconds"]
    context = {
        "segment_id": segment_id,
        "source": row.source,
        "draft": row.target,
        "source_language": draft.translation.source_language,
        "target_language": draft.translation.target_language,
        "slot_seconds": slot,
        "previous_text": row.target if source_audio else item["text"],
        "measured_seconds": seconds,
        "context_before": neighbor(index - 1),
        "context_after": neighbor(index + 1),
        "retry_feedback": (
            "The machine translation was flagged as unusable. Translate from the source "
            "and aim for the available time; the preview currently plays source audio."
            if source_audio
            else ""
        ),
        "needs_shortening": seconds is not None and seconds > slot,
        "repair_from_source": source_audio,
    }
    identity = json.dumps([1, client.model, context], sort_keys=True, allow_nan=False)
    key = hashlib.sha256(identity.encode()).hexdigest()
    path = attempt / "groq-proposals" / f"{key}.json"
    if path.is_file():
        try:
            proposal = read_record(path, GroqProposal)
            if not fresh:
                return {**proposal.model_dump(), "review_required": True, "cached": True}
            context["retry_feedback"] += (
                " Offer a different faithful wording from the last suggestion: "
                f"{proposal.candidate}"
            )
        except (OSError, ValueError):
            pass
    candidate, response = request_measured_rewrite(client, **context)
    uncertainty = response.get("uncertainty")
    proposal = GroqProposal(
        candidate=candidate,
        uncertainty=uncertainty if isinstance(uncertainty, str) else None,
        measured_seconds=seconds,
        slot_seconds=slot,
    )
    try:
        path.parent.mkdir(exist_ok=True)
        _replace_review_record(path, proposal)
    except OSError:
        pass  # An unwritable cache must not discard a usable review suggestion.
    return {**proposal.model_dump(), "review_required": True, "cached": False}


class WorkCancelled(Exception):
    """The worker stopped before completing its operation."""


@dataclass(frozen=True)
class RedubRegenerationContext:
    """Inputs and controls passed to an injected selective-regeneration runner."""

    source_request: Path
    source_result: Path
    target_request: Path
    retry_dir: Path
    segment_id: str
    cancel_event: threading.Event
    log: Callable[[str], None]


Worker = Callable[[Any, threading.Event, Callable[[str], None]], str]
RedubRunner = Callable[[RedubRegenerationContext], Path | None]


class WorkController:
    """One active review operation per app; no shell or arbitrary commands."""

    def __init__(
        self,
        worker: Worker,
        *,
        original_url: str | None = None,
        dubbed_path: Path | None = None,
    ):
        self.worker = worker
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.status = "idle"
        self.stage = "idle"
        self.logs: list[str] = []
        self.result: str | None = None
        self.error: str | None = None
        self.last_edit: Edit | LocalRun | LocalRedubJob | None = None
        self.last_worker: Worker | None = None
        self.last_initial_log: str = "Preparing an unapproved review revision."
        self.last_initial_stage: str = "prepare"
        self.dubbed_path: Path | None = dubbed_path
        self.original_path: Path | None = None
        self.output: Path | None = None
        self.player: dict[str, Any] = {
            "original_url": original_url,
            "dubbed_url": "/api/media/dubbed" if dubbed_path is not None else None,
            "updated": False,
        }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": self.status,
                "stage": self.stage,
                "run": self.output.name if self.output is not None else None,
                "logs": list(self.logs),
                "result": self.result,
                "error": self.error,
                "player": dict(self.player),
            }

    def current_dubbed_path(self) -> Path | None:
        with self.lock:
            return self.dubbed_path

    def set_output(self, path: Path | None) -> None:
        with self.lock:
            self.output = path

    def current_output(self) -> Path | None:
        with self.lock:
            return self.output

    def set_original(self, path: Path | None) -> None:
        with self.lock:
            self.original_path = path
            self.player["original_url"] = (
                _versioned_media_url("/api/media/original", path) if path is not None else None
            )

    def current_original_path(self) -> Path | None:
        with self.lock:
            return self.original_path

    def set_stage(self, stage: str, message: str | None = None) -> None:
        with self.lock:
            self.stage = stage
            if message is not None:
                self.logs.append(message)

    def update_player(self, dubbed_path: Path | None, player_state: dict[str, Any]) -> None:
        with self.lock:
            self.dubbed_path = dubbed_path
            self.player = dict(player_state)

    def _log(self, message: str) -> None:
        with self.lock:
            self.logs.append(str(message))

    def start(
        self,
        edit: Edit | LocalRun | LocalRedubJob,
        *,
        worker: Worker | None = None,
        initial_log: str = "Preparing an unapproved review revision.",
        initial_stage: str = "prepare",
    ) -> None:
        active_worker = worker or self.worker
        with self.lock:
            if self.status in {"running", "cancelling"}:
                raise RuntimeError("another review operation is running")
            self.status = "running"
            self.stage = initial_stage
            self.cancel_event = threading.Event()
            self.logs = [initial_log]
            self.result = None
            self.error = None
            self.last_edit = edit
            self.last_worker = active_worker
            self.last_initial_log = initial_log
            self.last_initial_stage = initial_stage
        threading.Thread(target=self._run, args=(edit, active_worker), daemon=True).start()

    def _run(self, edit: Edit | LocalRun | LocalRedubJob, active_worker: Worker) -> None:
        try:
            result = active_worker(edit, self.cancel_event, self._log)
        except WorkCancelled:
            with self.lock:
                self.status = "cancelled"
                self.stage = "cancelled"
                self.logs.append("Operation interrupted before completion.")
        except Exception as error:
            with self.lock:
                self.status = "failed"
                self.stage = "failed"
                self.error = str(error)
                self.logs.append("Operation failed; inspect the error before retrying.")
        else:
            with self.lock:
                self.status = "complete"
                self.stage = "complete"
                self.result = result
                self.logs.append(
                    "All done. Your video is ready to review."
                    if isinstance(edit, LocalRedubJob)
                    else "Operation completed."
                )

    def cancel(self) -> None:
        with self.lock:
            if self.status != "running":
                raise RuntimeError("no review operation is running")
            self.cancel_event.set()
            self.status = "cancelling"
            self.logs.append("Interruption requested; waiting for the worker to stop safely.")

    def retry(self) -> None:
        with self.lock:
            if self.status not in {"failed", "cancelled"} or self.last_edit is None:
                raise RuntimeError("only a failed or interrupted operation can be retried")
            edit = self.last_edit
            worker = self.last_worker
            initial_log = self.last_initial_log
            initial_stage = self.last_initial_stage
        self.start(edit, worker=worker, initial_log=initial_log, initial_stage=initial_stage)


def preflight() -> dict[str, bool]:
    """Report presence only; do not expose secrets or load models."""
    return {
        "groq_api_key": bool(os.environ.get("GROQ_API_KEY")),
        "hf_token": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "rubberband_cli": bool(shutil.which("rubberband")),
        "mlx": importlib.util.find_spec("mlx") is not None,
        "maya2_mlx": importlib.util.find_spec("maya2_mlx") is not None,
    }


def checkpoint_duration_summary(checkpoint_data: dict[str, Any]) -> dict[str, Any]:
    """Build a read-only predicted vs. measured duration summary from checkpoint render data."""
    passages: list[dict[str, Any]] = []
    predicted_total = 0.0
    measured_total = 0.0
    measured_count = 0
    overflow_count = 0
    for row in checkpoint_data.get("segments", []):
        predicted = row.get("predicted_seconds")
        measured = row.get("measured_seconds")
        error = row.get("error_seconds")
        if error is None:
            error = row.get("duration_error_seconds")
        if error is None and predicted is not None and measured is not None:
            error = round(measured - predicted, 6)
        overflow = bool(row.get("measured_overflow"))
        if predicted is not None:
            predicted_total += predicted
        if measured is not None:
            measured_total += measured
            measured_count += 1
        if overflow:
            overflow_count += 1
        passages.append(
            {
                "segment_id": row["segment_id"],
                "predicted_seconds": predicted,
                "measured_seconds": measured,
                "error_seconds": error,
                "measured_overflow": overflow,
            }
        )
    return {
        "total_passages": len(passages),
        "measured_passages": measured_count,
        "overflow_passages": overflow_count,
        "total_predicted_seconds": round(predicted_total, 6),
        "total_measured_seconds": round(measured_total, 6),
        "total_error_seconds": round(measured_total - predicted_total, 6)
        if measured_count
        else None,
        "passages": passages,
    }


def _validate_paths(paths: ReviewPaths) -> ReviewPaths:
    job = paths.job.resolve(strict=True)
    if not job.is_dir():
        raise ValueError("job must be an existing directory")
    for field in (
        "request_bundle",
        "draft",
        "checkpoint",
        "original",
        "dubbed",
        "result_bundle",
        "gpu",
        "wheel",
        "activity_json",
        "vocals_wav",
        "ambient_wav",
        "derived_root",
        "local_config",
    ):
        path = getattr(paths, field)
        if path is not None and not path.exists():
            raise ValueError(f"{field} does not exist")
    return paths


def _load_activity(path: Path) -> SpeechActivityResult:
    raw = json.loads(path.read_text(encoding="utf-8"))
    fields = {
        "audio_sha256",
        "sample_rate",
        "sample_count",
        "original_start_seconds",
        "model_identity",
        "intervals",
    }
    if not isinstance(raw, dict) or set(raw) != fields or not isinstance(raw["intervals"], list):
        raise ValueError("activity JSON must contain exactly the source-bound VAD fields")
    if any(
        not isinstance(item, dict) or set(item) != {"start", "end"} for item in raw["intervals"]
    ):
        raise ValueError("activity intervals must contain start and end")
    return SpeechActivityResult(
        audio_sha256=raw["audio_sha256"],
        sample_rate=raw["sample_rate"],
        sample_count=raw["sample_count"],
        original_start_seconds=raw["original_start_seconds"],
        model_identity=raw["model_identity"],
        intervals=tuple(ActivityInterval(item["start"], item["end"]) for item in raw["intervals"]),
    )


def create_app(
    paths: ReviewPaths,
    *,
    worker: Worker | None = None,
    redub_runner: RedubRunner | None = None,
    local_runner: Callable | None = None,
) -> FastAPI:
    paths = _validate_paths(paths)

    def prepare(edit: Edit, cancel: threading.Event, log: Callable[[str], None]) -> str:
        if paths.request_bundle is None:
            raise ValueError("No synthesis request bundle was configured for this job")
        if cancel.is_set():
            raise WorkCancelled()
        log("Validating the approved request and preparing the revision.")
        revision = prepare_segment_redub(
            paths.job, paths.request_bundle, edit.segment_id, edit.text
        )
        return str(revision)

    controller = WorkController(
        worker or prepare,
        original_url="/api/media/original" if paths.original is not None else None,
        dubbed_path=paths.dubbed,
    )

    if paths.original is not None:
        controller.set_original(paths.original)

    def initial_review() -> tuple[Path | None, Path | None, bool]:
        if paths.checkpoint is not None:
            return (paths.draft, paths.checkpoint, True)
        # A local preview keeps its unsealed checkpoint inside the attempt. On a
        # restart, show the newest completed attempt instead of an empty panel.
        for attempt in completed_attempts(paths.job):
            checkpoint = attempt / "translation-checkpoint.json"
            if not checkpoint.is_file():
                continue
            draft = attempt / "translation-draft.json"
            return (draft if draft.is_file() else None, checkpoint, False)
        return (paths.draft, None, True)

    active_review = {"selection": initial_review()}

    def saved_video(run: str) -> Path:
        video = attempt_video(paths.job, run)
        if video is None:
            raise HTTPException(404, "Saved video is unavailable")
        return video

    def attempt_source(attempt: Path) -> tuple[Path | None, float]:
        """Resolve the source preview that belongs to one attempt."""
        try:
            status = json.loads((attempt / "status.json").read_text(encoding="utf-8"))
            job = status.get("job")
            if not job:
                return None, 0.0
            ingest = json.loads((Path(job) / "ingest.json").read_text(encoding="utf-8"))
            preview = contained_file(Path(job), ingest["preview"]["path"])
        except (OSError, ValueError, KeyError, TypeError):
            return None, 0.0
        try:
            start = float(ingest.get("source", {}).get("excerpt", {}).get("start_seconds", 0))
        except (AttributeError, TypeError, ValueError):
            start = 0.0
        return preview, start if math.isfinite(start) and start >= 0 else 0.0

    def attempt_original(attempt: Path) -> Path | None:
        return attempt_source(attempt)[0]

    def sync_review_player() -> None:
        """Point both players at the selected attempt, never a mixed pair."""
        _, checkpoint, sealed = active_review["selection"]
        if sealed or checkpoint is None:
            return
        attempt = checkpoint.parent
        original = attempt_original(attempt)
        if original is not None:
            controller.set_original(original)
        original = controller.current_original_path()
        video = attempt / "review-dub.mp4"
        if video.is_file():
            controller.update_player(
                video,
                {
                    "original_url": (
                        _versioned_media_url("/api/media/original", original) if original else None
                    ),
                    "dubbed_url": f"/api/media/dubbed?run={attempt.name}",
                    "updated": True,
                    "segment_id": "full-video",
                    "run_id": attempt.name,
                },
            )

    sync_review_player()

    def can_prepare_redub() -> bool:
        active_draft, active_checkpoint, active_sealed = active_review["selection"]
        if (
            not active_sealed
            or not active_draft
            or not active_checkpoint
            or not paths.request_bundle
        ):
            return False
        try:
            from maya_dub.bundles.io import validate_request_bundle

            draft = read_record(active_draft, TranslationDraft)
            checkpoint = read_record(active_checkpoint, TranslationCheckpoint)
            request = validate_request_bundle(paths.request_bundle)
            return (
                checkpoint.draft_digest == digest(draft)
                and draft.source_digest == digest(request.source)
                and draft.transcript_digest == digest(request.transcript)
                and draft.segments_digest == digest(request.segments)
                and digest(draft.translation) == digest(request.translation)
            )
        except (ValueError, OSError):
            return False

    local_config = load_local_config(paths.local_config) if paths.local_config is not None else None

    def run_local(request: LocalRun, cancel: threading.Event, log: Callable[[str], None]) -> str:
        assert local_config is not None
        run_root = paths.job / "review-ui-runs"
        run_root.mkdir(parents=True, exist_ok=True)
        output = run_root / f"attempt-{uuid.uuid4().hex}"
        controller.set_original(request.video_path)
        controller.set_output(output)
        if local_runner is not None:
            result = Path(local_runner(request, output, cancel, log))
        else:
            log("Starting local pipeline; outputs are unapproved and preserved in a new attempt.")
            log_path = run_root / f"{output.name}.log"
            with (
                tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", suffix=".json"
                ) as config_file,
                log_path.open("x", encoding="utf-8") as stream,
            ):
                json.dump({"artifacts_dir": str(review_source_jobs(paths.job))}, config_file)
                config_file.flush()
                command = build_local_pipeline_command(
                    local_config, request, output, pipeline_config=Path(config_file.name)
                )
                process = subprocess.Popen(
                    command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
                )
                previous_stage = None
                reported_cache = False
                while process.poll() is None:
                    if cancel.wait(0.5):
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        raise WorkCancelled()
                    status_path = output / "status.json"
                    if status_path.exists():
                        try:
                            status = json.loads(status_path.read_text(encoding="utf-8"))
                            if not reported_cache and any(
                                "Verified saved source transcript reused" in warning
                                for warning in status.get("warnings", [])
                            ):
                                log("Reused saved media and transcript. Continuing to translation.")
                                reported_cache = True
                            stage = status.get("stage")
                            if stage and stage != previous_stage:
                                controller.set_stage(stage, f"Pipeline stage: {stage}")
                                previous_stage = stage
                        except (OSError, ValueError):
                            pass
                if process.returncode:
                    message = "Local pipeline failed"
                    status_path = output / "status.json"
                    if status_path.is_file():
                        try:
                            failure = json.loads(status_path.read_text(encoding="utf-8"))
                            detail = str(failure.get("error") or "")[:600]
                            for name in ("GROQ_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                                secret = os.environ.get(name)
                                if secret:
                                    detail = detail.replace(secret, "[redacted]")
                            if detail:
                                message += f": {detail}"
                        except (OSError, ValueError):
                            pass
                    raise ValueError(f"{message}. Log: {log_path}")
            status_path = output / "status.json"
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") not in ("complete", "review_required") or not status.get(
                "video"
            ):
                raise ValueError("Pipeline finished without a completed preview status")
            result = Path(status["video"])
        # Never allow a worker to make the media endpoint expose a path outside its attempt.
        if not result.is_file() or not result.resolve().is_relative_to(output.resolve()):
            raise ValueError(
                "Local pipeline did not return an output video in its attempt directory"
            )
        # Local previews have their own unsealed translation checkpoint. Never
        # pair the new video with the previously configured job's checkpoint.
        draft_path = output / "translation-draft.json"
        checkpoint_path = output / "translation-checkpoint.json"
        active_review["selection"] = (
            draft_path if draft_path.is_file() else None,
            checkpoint_path if checkpoint_path.is_file() else None,
            False,
        )
        sync_review_player()
        controller.update_player(
            result,
            {
                "original_url": _versioned_media_url(
                    "/api/media/original", attempt_original(output) or request.video_path
                ),
                "dubbed_url": f"/api/media/dubbed?run={output.name}",
                "updated": True,
                "segment_id": "full-video",
                "run_id": output.name,
            },
        )
        return str(result)

    def run_local_redub(
        request: LocalRedubJob, cancel: threading.Event, log: Callable[[str], None]
    ) -> str:
        if local_config is None:
            raise ValueError("local configuration is required for a re-dub")
        attempt = request.attempt
        output = attempt.parent / f"attempt-{uuid.uuid4().hex}"
        controller.set_output(None)
        command = [
            str(local_config.pipeline_python),
            "-m",
            "maya_dub.cli",
            "redub-local",
            str(attempt),
            "--output",
            str(output),
        ]
        for name in ("mimi_dir", "voice_encoder_dir", "maya_model_dir"):
            path = getattr(local_config, name)
            if path is not None:
                command.extend(["--" + name.replace("_", "-"), str(path)])
        count = len(request.edits)
        noun = "passage" if count == 1 else "passages"
        controller.set_stage("synthesis", f"Creating new speech for {count} edited {noun}.")
        log_path = output.with_suffix(".log")
        with (
            tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as edits_file,
            log_path.open("x", encoding="utf-8") as stream,
            log_path.open(encoding="utf-8") as reader,
        ):
            json.dump(request.edits, edits_file, ensure_ascii=False)
            edits_file.flush()
            process = subprocess.Popen(
                [*command, "--edits-file", edits_file.name],
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + 1800
            while process.poll() is None:
                for line in reader:
                    event = line.strip()
                    if event == "measured_fit":
                        controller.set_stage(
                            "measured_fit", "Matching the new speech to your video."
                        )
                    elif event == "master":
                        controller.set_stage("master", "Putting your updated video together.")
                    elif event.startswith("Regenerating passage "):
                        passage = event.removeprefix("Regenerating passage ")
                        log(f"Creating new speech for passage {passage}")
                interrupted = cancel.wait(0.5)
                if interrupted or time.monotonic() >= deadline:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=10)
                    except ProcessLookupError:
                        pass
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    if interrupted:
                        raise WorkCancelled()
                    raise ValueError("Updating the video took too long. Please try again.")
            if process.returncode:
                raise ValueError("We couldn't update your video. Please try again.")
        video = output / "review-dub.mp4"
        if not video.is_file():
            raise ValueError("re-dub finished without a preview video")
        if cancel.is_set():
            raise WorkCancelled()
        draft_path = output / "translation-draft.json"
        checkpoint_path = output / "translation-checkpoint.json"
        if not draft_path.is_file() or not checkpoint_path.is_file():
            raise ValueError("re-dub finished without a review transcript")
        if request.from_queue:
            try:
                (attempt / "pending-redub.json").unlink(missing_ok=True)
            except OSError:
                log("The new preview is ready. Its previous queue could not be cleared.")
        active_review["selection"] = (
            draft_path,
            checkpoint_path,
            False,
        )
        controller.set_output(output)
        sync_review_player()
        controller.update_player(
            video,
            {
                "original_url": _versioned_media_url(
                    "/api/media/original", attempt_original(output)
                ),
                "dubbed_url": f"/api/media/dubbed?run={output.name}",
                "updated": True,
                "segment_id": next(iter(request.edits))
                if len(request.edits) == 1
                else "full-video",
                "run_id": output.name,
            },
        )
        return str(video)

    def run_one_action_redub(
        edit: Edit, cancel: threading.Event, log: Callable[[str], None]
    ) -> str:
        missing = [
            name
            for name in (
                "request_bundle",
                "result_bundle",
                "gpu",
                "wheel",
                "activity_json",
                "vocals_wav",
                "ambient_wav",
            )
            if getattr(paths, name) is None
        ]
        if missing:
            raise ValueError(f"One-action re-dub requires configured paths: {', '.join(missing)}")
        assert paths.request_bundle is not None
        assert paths.result_bundle is not None
        assert paths.gpu is not None
        assert paths.wheel is not None
        assert paths.activity_json is not None
        assert paths.vocals_wav is not None
        assert paths.ambient_wav is not None

        def check_cancelled() -> None:
            if cancel.is_set():
                raise WorkCancelled()

        check_cancelled()
        controller.set_stage("prepare", f"Preparing single-segment revision for {edit.segment_id}.")
        revision = prepare_segment_redub(
            paths.job, paths.request_bundle, edit.segment_id, edit.text
        )

        check_cancelled()
        controller.set_stage("approve", f"Approving review revision {revision.name}.")
        snapshot = load_snapshot(paths.job, revision)
        reviewer = edit.reviewer if isinstance(edit, RedubEdit) else "local-operator"
        notes = (
            list(edit.notes)
            if isinstance(edit, RedubEdit) and edit.notes
            else [f"Approved via local review UI for {edit.segment_id}."]
        )
        approve_review(
            paths.job,
            revision,
            expected_digest=snapshot.inputs_digest,
            reviewer=reviewer,
            notes=notes,
        )

        check_cancelled()
        run_id = f"redub-{uuid.uuid4().hex[:12]}"
        run_root = paths.job.parent / f"{paths.job.name}-redub-runs" / run_id
        run_root.mkdir(parents=True, exist_ok=False)
        target_request = run_root / "request"
        controller.set_stage("export", f"Exporting synthesis request to {target_request.name}.")
        export_request(
            paths.job,
            revision,
            paths.gpu,
            paths.wheel,
            target_request,
            allow_unevaluated=paths.allow_unevaluated,
        )

        check_cancelled()
        if redub_runner is None:
            controller.set_stage(
                "gated",
                "Selective regeneration is gated; GPU/Metal synthesis is not auto-run.",
            )
            raise RuntimeError(
                "Selective regeneration is gated: no local regeneration runner is configured; "
                "GPU/Metal synthesis requires explicit operator execution."
            )

        controller.set_stage("regenerate", f"Running selective regeneration for {edit.segment_id}.")
        retry_dir = run_root / "retry"
        ctx = RedubRegenerationContext(
            source_request=paths.request_bundle,
            source_result=paths.result_bundle,
            target_request=target_request,
            retry_dir=retry_dir,
            segment_id=edit.segment_id,
            cancel_event=cancel,
            log=log,
        )
        returned_retry = redub_runner(ctx)
        effective_retry = returned_retry if returned_retry is not None else retry_dir

        check_cancelled()
        controller.set_stage(
            "finalize",
            "Finalizing mixed result with measured Rubber Band fit and mastering.",
        )
        activity = _load_activity(paths.activity_json)
        final_dest = run_root / "finalized"
        receipt = finalize_single_segment_redub(
            paths.request_bundle,
            paths.result_bundle,
            target_request,
            effective_retry,
            paths.job,
            activity,
            final_dest,
            vocals_wav=paths.vocals_wav,
            ambient_wav=paths.ambient_wav,
            derived_root=paths.derived_root,
            max_speed=paths.max_speed,
            backend=paths.rubberband_backend,
            ffmpeg=paths.ffmpeg,
            rubberband_cli=paths.rubberband_cli,
            timeout_seconds=paths.timeout_seconds,
        )
        master_receipt = read_record(
            final_dest / "final" / "mixed-slack-master.json", MixedSlackMasterReceipt
        )
        master_audio = final_dest / "final" / master_receipt.output.path
        controller.update_player(
            master_audio,
            {
                "original_url": (
                    _versioned_media_url("/api/media/original", paths.original)
                    if paths.original is not None
                    else None
                ),
                "dubbed_url": f"/api/media/dubbed?v={run_id}",
                "updated": True,
                "run_id": run_id,
                "segment_id": edit.segment_id,
                "revision": str(revision),
                "target_request": str(target_request),
                "final_dir": str(final_dest),
                "master_audio": str(master_audio),
                "receipt": receipt.model_dump(mode="json"),
            },
        )
        return str(final_dest)

    app = FastAPI(title="IndicDub", docs_url=None, redoc_url=None, openapi_url=None)
    thumbnail_workers = asyncio.Semaphore(2)
    groq_proposal_lock = asyncio.Lock()
    app.state.controller = controller

    @app.middleware("http")
    async def restrict_local_requests(request: Request, call_next: Callable) -> Any:
        # Host and Origin checks prevent browser requests from remote sites from
        # issuing local mutations or reading configured local files.
        host = request.headers.get("host", "").split(":", 1)[0].lower()
        origin = request.headers.get("origin")
        if host not in {"127.0.0.1", "localhost"}:
            return JSONResponse({"detail": "local access only"}, status_code=403)
        if origin:
            parsed = urlparse(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or parsed.hostname not in {"127.0.0.1", "localhost"}
                or parsed.netloc != request.headers.get("host")
            ):
                return JSONResponse({"detail": "cross-origin request rejected"}, status_code=403)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return PAGE

    @app.get("/library", response_class=HTMLResponse)
    async def library_page() -> str:
        return LIBRARY_PAGE

    @app.get("/review/{run}", response_class=HTMLResponse)
    async def saved_review_page(run: str) -> str:
        saved_video(run)
        return PAGE.replace("<body>", f'<body data-saved-run="{run}">', 1)

    @app.get("/setup", response_class=HTMLResponse)
    async def setup_page() -> str:
        return SETUP_PAGE

    @app.get("/api/library")
    async def library() -> dict[str, Any]:
        videos: list[dict[str, Any]] = []
        for attempt in completed_attempts(paths.job):
            video = attempt / "review-dub.mp4"
            stat = video.stat()
            videos.append(
                {
                    "run": attempt.name,
                    "review_url": f"/review/{attempt.name}",
                    "video_url": f"/api/media/library/{attempt.name}",
                    "thumbnail_url": f"/api/library/{attempt.name}/thumbnail?v={stat.st_mtime_ns}",
                    "download_name": f"dub-{attempt.name}.mp4",
                    "created": stat.st_mtime,
                    "size_bytes": stat.st_size,
                    **attempt_metadata(attempt),
                }
            )
        return {"videos": videos}

    @app.get("/api/library/{run}/review")
    async def saved_review(run: str) -> dict[str, Any]:
        video = saved_video(run)
        original, start = attempt_source(video.parent)
        return {
            **attempt_metadata(video.parent),
            "original_url": (
                _versioned_media_url(f"/api/media/library/{run}/original", original)
                if original is not None
                else None
            ),
            "dubbed_url": _versioned_media_url(f"/api/media/library/{run}", video),
            "source_start_seconds": start,
        }

    @app.get("/api/library/{run}/thumbnail", response_model=None)
    async def library_thumbnail(run: str) -> Response:
        async with thumbnail_workers:
            video = attempt_video(paths.job, run)
            if video is None:
                raise HTTPException(404, "Dubbed video is unavailable")
            thumbnail = video.with_name(THUMBNAIL_NAME)
            headers = {"Cache-Control": "no-cache"}
            try:
                version = video.stat().st_mtime_ns
                if (
                    not thumbnail.is_symlink()
                    and thumbnail.is_file()
                    and thumbnail.stat().st_mtime_ns >= version
                ):
                    return Response(
                        thumbnail.read_bytes(), media_type="image/jpeg", headers=headers
                    )
                duration = attempt_metadata(video.parent)["duration_seconds"]
                seek = min(10.0, duration * 0.1) if duration else 1.0
                jpeg = await asyncio.to_thread(_render_thumbnail, video, paths.ffmpeg, seek)
                if video.stat().st_mtime_ns != version:
                    raise ValueError("the dubbed video changed during thumbnail generation")
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                raise HTTPException(404, "Thumbnail is unavailable") from error
            try:
                with tempfile.NamedTemporaryFile(dir=video.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(jpeg)
                try:
                    temporary.replace(thumbnail)
                finally:
                    temporary.unlink(missing_ok=True)
            except OSError:
                pass  # A read-only workspace can still serve the generated image.
            return Response(jpeg, media_type="image/jpeg", headers=headers)

    @app.delete("/api/library/{run}")
    async def delete_library_video(run: str) -> dict[str, str]:
        with controller.lock:
            if controller.status in {"running", "cancelling"}:
                raise HTTPException(409, "Wait for the current operation to finish.")
            video = attempt_video(paths.job, run)
            if video is None:
                raise HTTPException(404, "Dubbed video is unavailable")
            _, checkpoint, _ = active_review["selection"]
            selected = (checkpoint is not None and checkpoint.parent == video.parent) or (
                controller.dubbed_path is not None
                and controller.dubbed_path.resolve() == video.resolve()
            )
            try:
                video.unlink()
            except FileNotFoundError as error:
                raise HTTPException(404, "Dubbed video is unavailable") from error
            except OSError as error:
                raise HTTPException(409, "Unable to delete the dubbed video.") from error
            try:
                video.with_name(THUMBNAIL_NAME).unlink(missing_ok=True)
            except OSError:
                pass  # The unavailable dub can no longer serve its cached thumbnail.
            if selected:
                controller.output = None
                controller.dubbed_path = None
                controller.original_path = None
                controller.player = {"original_url": None, "dubbed_url": None, "updated": True}
        if selected:
            active_review["selection"] = initial_review()
            sync_review_player()
        return {"status": "deleted"}

    @app.get("/api/media/library/{run}")
    async def library_media(run: str) -> FileResponse:
        return FileResponse(saved_video(run), media_type="video/mp4")

    @app.get("/api/media/library/{run}/original")
    async def saved_original_media(run: str) -> FileResponse:
        original = attempt_original(saved_video(run).parent)
        if original is None:
            raise HTTPException(404, "Original video is unavailable")
        return FileResponse(original, headers={"Cache-Control": "no-store"})

    @app.get("/api/preflight")
    async def prerequisites() -> dict[str, bool]:
        result = preflight()
        if local_config is not None:
            result["pipeline_python"] = local_config.pipeline_python.is_file()
            if result["pipeline_python"]:
                try:
                    check = subprocess.run(
                        [
                            str(local_config.pipeline_python),
                            "-c",
                            "import importlib.util,json; "
                            "print(json.dumps({n: importlib.util.find_spec(n) is not None "
                            "for n in ('mlx','maya2_mlx')}))",
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    result.update(json.loads(check.stdout))
                except (OSError, subprocess.SubprocessError, ValueError):
                    result.update(mlx=False, maya2_mlx=False)
        return result

    @app.get("/api/local/setup")
    def local_setup(locations: bool = False) -> dict[str, Any]:
        if local_config is None:
            result: dict[str, Any] = {"configured": False}
            if locations:
                result["locations"] = [
                    {"name": model.name, "field": model.field, "status": "unconfigured"}
                    for model in MODEL_SETUP
                ]
            return result
        models = local_model_setup(
            local_config, discover_from=paths.local_config if locations else None
        )
        result = {
            "configured": True,
            "models": [],
            "runtime_issues": local_runtime_issues(local_config, show_paths=False),
        }
        for model in models:
            if model["status"] == "present" or (
                model["status"] == "unconfigured" and model["field"].startswith("english_asr.")
            ):
                continue
            result["models"].append(
                {
                    "name": model["name"],
                    "url": model["url"],
                    "gated": model["gated"],
                    "command": (
                        _model_download_command(model["field"]) if model["download_args"] else None
                    ),
                    **(
                        {
                            "field": model["field"],
                            "expected_path": model["expected_path"],
                            "found_path": model["found_path"],
                            "needs_local_copy": model["needs_local_copy"],
                        }
                        if locations
                        else {}
                    ),
                }
            )
        if locations:
            result["locations"] = [
                {
                    "name": model["name"],
                    "field": model["field"],
                    "status": model["status"],
                    "expected_path": model["expected_path"],
                    "found_path": model["found_path"],
                    "needs_local_copy": model["needs_local_copy"],
                    "can_download": bool(model["download_args"]),
                }
                for model in models
            ]
            result["installed"] = [
                {"name": model["name"], "location": model["expected_path"]}
                for model in models
                if model["status"] == "present"
            ]
        return result

    @app.get("/api/local/setup/commands")
    def local_setup_commands() -> dict[str, Any]:
        return {
            "models": [
                {
                    "name": model.name,
                    "url": f"https://huggingface.co/{model.repo}",
                    "gated": model.gated,
                    "command": _model_download_command(model.field),
                }
                for model in MODEL_SETUP
            ]
        }

    @app.post("/api/local/setup/hf-access")
    async def local_setup_hf_access() -> dict[str, Any]:
        return await hugging_face_access()

    @app.get("/api/local/config")
    async def local_pipeline_config() -> dict[str, Any]:
        from maya_dub.languages import LANG_REGISTRY, SYNTHESIS_LANGUAGES

        english_asr_configured = False
        if local_config is not None:
            try:
                _local_asr_for_source(local_config, "en")
                english_asr_configured = True
            except ValueError:
                pass
        return {
            "enabled": local_config is not None,
            "english_asr_configured": english_asr_configured,
            "groq_key": bool(os.environ.get("GROQ_API_KEY")),
            "source_languages": sorted(LANG_REGISTRY),
            "target_languages": sorted(SYNTHESIS_LANGUAGES),
            "message": (
                "Local model configuration loaded."
                if local_config is not None
                else "Local pipeline configuration is not set; start with --local-config."
            ),
        }

    @app.post("/api/local/upload")
    async def upload_local_video(request: Request) -> dict[str, str]:
        filename = unquote(request.headers.get("x-filename", ""))
        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
            raise HTTPException(400, "Choose an MP4, MOV, MKV, WebM or M4V video")
        uploads = paths.job / "review-ui-uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        destination = uploads / f"video-{uuid.uuid4().hex}{suffix}"
        size = 0
        try:
            with destination.open("xb") as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 2 * 1024**3:
                        raise HTTPException(413, "Video exceeds the 2 GiB local upload limit")
                    stream.write(chunk)
            if size == 0:
                raise HTTPException(400, "Video file is empty")
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        return {"video_path": str(destination.resolve())}

    @app.post("/api/local/delete-video")
    async def delete_local_video(request: DeleteLocalVideo) -> dict[str, str]:
        from maya_dub.source_cache import file_hash

        uploads = paths.job / "review-ui-uploads"
        video = request.video_path
        if (
            video.is_symlink()
            or not video.is_file()
            or not uploads.is_dir()
            or video.resolve().parent != uploads.resolve()
            or not re.fullmatch(r"video-[0-9a-f]{32}\.(?:mp4|mov|mkv|webm|m4v)", video.name)
        ):
            raise HTTPException(400, "Select a video uploaded to this workspace")
        with controller.lock:
            if controller.status in {"running", "cancelling"}:
                raise HTTPException(409, "Wait for the current operation to finish")
            video_hash = file_hash(video)
            cache_root = paths.job / "review-ui-runs" / ".source-cache"
            cache = cache_root / video_hash
            if cache_root.is_symlink() or cache.is_symlink():
                raise HTTPException(409, "Source cache is unsafe to delete")
            if cache.is_dir():
                shutil.rmtree(cache)
            deleted = cache_root / ".deleted"
            if deleted.is_symlink():
                raise HTTPException(409, "Source cache is unsafe to delete")
            deleted.mkdir(parents=True, exist_ok=True)
            (deleted / video_hash).touch()
            video.unlink()
        return {"status": "deleted"}

    @app.post("/api/local/run")
    async def start_local_pipeline(request: LocalRun) -> dict[str, str]:
        from maya_dub.languages import require_local_asr_source, supports_synthesis

        if local_config is None:
            raise HTTPException(409, "Local model configuration is not set")
        if not request.execute_metal:
            raise HTTPException(400, "Approve this Metal run to generate the preview")
        if request.source_language != "auto":
            try:
                require_local_asr_source(request.source_language)
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
        if not supports_synthesis(request.target_language) or (
            request.source_language == request.target_language
        ):
            raise HTTPException(400, "Select different supported source and target languages")
        try:
            _local_asr_for_source(local_config, request.source_language)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        if request.video_path.is_symlink() or not request.video_path.is_file():
            raise HTTPException(400, "Select an existing local video file")
        if not local_config.pipeline_python.is_file():
            raise HTTPException(409, "Configured pipeline Python is unavailable")
        # A new attempt must start blank: never show the previous run's review.
        active_review["selection"] = (None, None, False)
        try:
            controller.start(
                request,
                worker=run_local,
                initial_stage="preflight",
                initial_log="Preparing a new local dubbing preview.",
            )
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "started", "scope": "unapproved local dubbing preview"}

    @app.get("/api/live")
    async def live(run: str | None = None) -> dict[str, Any]:
        """Progressive transcript and checkpoint for the attempt in progress."""
        output = saved_video(run).parent if run is not None else controller.current_output()
        live_output = run is None and output is not None
        if output is None:
            _, selected_checkpoint, sealed = active_review["selection"]
            if selected_checkpoint is not None and not sealed:
                output = selected_checkpoint.parent
        if output is None or not output.is_dir():
            return {"transcript": None, "checkpoint": None}
        transcript: dict[str, Any] | None = None
        transcript_path = output / "transcript.json"
        if transcript_path.is_file() and (run is None or not transcript_path.is_symlink()):
            try:
                record = read_record(transcript_path, TranscriptRecord)
            except (OSError, ValueError):
                record = None
            if record is not None:
                transcript = {
                    "language": record.language,
                    "method": record.method,
                    "passages": [
                        {
                            "start_seconds": item.start_seconds,
                            "end_seconds": item.end_seconds,
                            "text": item.text,
                        }
                        for item in record.passages
                    ],
                }
        checkpoint: dict[str, Any] | None = None
        checkpoint_path = output / "translation-checkpoint.json"
        if live_output and checkpoint_path.is_file():
            try:
                record = read_record(checkpoint_path, TranslationCheckpoint)
            except (OSError, ValueError):
                record = None
            if record is not None:
                timing = segment_timing(output)
                checkpoint = {
                    "source_language": transcript["language"] if transcript else None,
                    "target_language": record.target_language,
                    "segments": [
                        {
                            "segment_id": row.segment_id,
                            "source": row.source,
                            "target": row.target,
                            "flagged": row.flagged,
                            "notes": list(row.notes),
                            "candidates": [
                                candidate.model_dump(mode="json") for candidate in row.candidates
                            ],
                            **timing.get(row.segment_id, {}),
                        }
                        for row in record.segments
                    ],
                }
        return {"transcript": transcript, "checkpoint": checkpoint}

    @app.get("/api/checkpoint")
    async def checkpoint(run: str | None = None) -> dict[str, Any]:
        if run is None:
            active_draft, active_checkpoint, active_sealed = active_review["selection"]
        else:
            attempt = saved_video(run).parent
            draft_path = attempt / "translation-draft.json"
            checkpoint_path = attempt / "translation-checkpoint.json"
            active_draft = (
                draft_path if draft_path.is_file() and not draft_path.is_symlink() else None
            )
            active_checkpoint = (
                checkpoint_path
                if checkpoint_path.is_file() and not checkpoint_path.is_symlink()
                else None
            )
            active_sealed = False
        if active_checkpoint is None:
            empty: dict[str, Any] = {
                "segments": [],
                "note": "No checkpoint configured.",
                "capabilities": {"prepare_redub": False},
            }
            empty["summary"] = checkpoint_duration_summary(empty)
            return empty
        checkpoint = read_record(active_checkpoint, TranslationCheckpoint)
        data = checkpoint.model_dump(mode="json")
        if active_draft is not None:
            try:
                draft = read_record(active_draft, TranslationDraft)
                if digest(draft) == checkpoint.draft_digest:
                    data["source_language"] = draft.translation.source_language
            except (OSError, ValueError):
                pass
        timing = segment_timing(active_checkpoint.parent)
        for row in data["segments"]:
            row.update(timing.get(row["segment_id"], {}))
        generation_path = active_checkpoint.parent / "generation.json"
        if not active_sealed and generation_path.is_file():
            generated = json.loads(generation_path.read_text(encoding="utf-8"))
            by_id = {item["segment_id"]: item for item in generated}
            rewrite_path = active_checkpoint.parent / "v3-rewrite.json"
            rewrite_rows = (
                json.loads(rewrite_path.read_text(encoding="utf-8"))
                if rewrite_path.is_file()
                else []
            )
            skipped_ids = {
                item["segment_id"]
                for item in rewrite_rows
                if "rate limit" in str(item.get("skipped", "")).lower()
            }
            for row in data["segments"]:
                item = by_id.get(row["segment_id"])
                quota_skipped = (
                    row["segment_id"] in skipped_ids
                    or any(
                        "rate limit" in str(attempt.get("skipped", "")).lower()
                        or "rate limit" in str(attempt.get("skipped", "")).lower().replace("-", " ")
                        for attempt in (item or {}).get("attempts", [])
                    )
                    or any("rate limit" in str(note).lower() for note in row.get("notes", []))
                )
                row["groq_rate_limited"] = quota_skipped
                if quota_skipped and row.get("editor_status") not in {"applied", "rejected"}:
                    # Quota unavailability is not a fidelity concern. Record it for
                    # display without turning every raw-MT passage into a review flag.
                    row["editor_status"] = "rate_limited"
                if row.get("silent"):
                    row["flagged"] = True
                    row["notes"] = [
                        *row.get("notes", []),
                        "Silent passage: speech did not fit the time slot.",
                    ]
                if row.get("speech_cut_seconds", 0) > 0:
                    row["flagged"] = True
                    message = (
                        "Entire passage omitted after the video ended."
                        if row.get("speech_omitted")
                        else "Speech was cut at the end of the video."
                    )
                    row["notes"] = [*row.get("notes", []), message]
                if row.get("timing_overflow") or row.get("delay_seconds", 0) > 0.001:
                    row["flagged"] = True
                    row["notes"] = [
                        *row.get("notes", []),
                        "Speech timing differs from the source to preserve complete passages.",
                    ]
                elif (row.get("tempo") or 0) > 1.23:
                    row["flagged"] = True
                    row["notes"] = [
                        *row.get("notes", []),
                        "Emergency speech speed requires review.",
                    ]
                if item and item.get("variant") == "source_audio_fallback":
                    row["source_audio_fallback"] = True
                    row["flagged"] = True
                    row["notes"] = [
                        *row.get("notes", []),
                        "Original speech retained. Edit the wording and re-dub this passage.",
                    ]
                elif item and item.get("text"):
                    row["spoken_text"] = item["text"]
                    row["spoken_variant"] = item.get("variant")
                    if str(item.get("variant", "")).startswith("measured_retry_"):
                        row["flagged"] = True
                        row["notes"] = [
                            *row.get("notes", []),
                            "Measured rewrite requires source meaning and listening review.",
                        ]
        if active_draft is not None:
            draft = read_record(active_draft, TranslationDraft)
            if (
                checkpoint.draft_digest != digest(draft)
                or checkpoint.target_language != draft.translation.target_language
                or [row.segment_id for row in checkpoint.segments]
                != [row.segment_id for row in draft.translation.translations]
                or any(
                    row.source != draft.source_texts.get(row.segment_id)
                    for row in checkpoint.segments
                )
            ):
                raise HTTPException(400, "Checkpoint does not match the selected draft")
        # Measurements are displayed only after the result bundle has been
        # verified, even when a checkpoint file already contains such fields.
        for row in data["segments"]:
            row["measured_seconds"] = None
            row["duration_error_seconds"] = None
            row["error_seconds"] = None
            row["measured_overflow"] = False
        if (
            active_sealed
            and paths.request_bundle is not None
            and paths.result_bundle is not None
            and active_draft
        ):
            from maya_dub.duration_model import compare_measured_durations

            report = compare_measured_durations(paths.request_bundle, paths.result_bundle)
            draft = read_record(active_draft, TranslationDraft)
            if (
                checkpoint.draft_digest == digest(draft)
                and draft.source_digest == report.source_digest
                and draft.transcript_digest == report.transcript_digest
                and draft.segments_digest == report.segments_digest
                and draft.translation.target_language == report.target_language
            ):
                measured = {item.segment_id: item for item in report.passages}
                for row in data["segments"]:
                    item = measured.get(row["segment_id"])
                    if item is not None and item.text in (
                        row["target"],
                        row.get("compact_target"),
                    ):
                        row.update(
                            predicted_seconds=item.predicted_seconds,
                            measured_seconds=item.measured_seconds,
                            duration_error_seconds=item.duration_error_seconds,
                            error_seconds=item.error_seconds,
                            measured_overflow=item.measured_overflow,
                        )
                data["timing_note"] = "Measured original slots; slack requires separate review."
            else:
                data["timing_note"] = "Timing evidence does not match this draft."
        data["summary"] = checkpoint_duration_summary(data)
        data["capabilities"] = {
            "prepare_redub": run is None and can_prepare_redub(),
            "local_redub": (run is None and not active_sealed and local_config is not None),
            "groq_retry": bool(
                run is None and not active_sealed and os.environ.get("GROQ_API_KEY")
            ),
        }
        attempt = active_checkpoint.parent
        if run is None and not active_sealed and attempt_video(paths.job, attempt.name) is not None:
            data["run"] = attempt.name
            try:
                data["queued_edits"] = _pending_passages(attempt).edits
            except (OSError, ValueError):
                data["queue_error"] = "Saved passage edits are unavailable for this preview."
        return data

    @app.post("/api/redub/groq-proposal")
    async def groq_proposal(request: GroqRetryRequest) -> dict[str, Any]:
        from maya_dub.config import AppConfig
        from maya_dub.groq_rewrite import GroqRateLimitError, GroqRewriteClient, GroqRewriteError

        _, active_checkpoint, active_sealed = active_review["selection"]
        if active_sealed or active_checkpoint is None:
            raise HTTPException(409, "Groq retry requires an unsealed local preview")
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise HTTPException(
                409, "Groq suggestions need a configured key. You can edit the wording manually."
            )
        try:
            client = GroqRewriteClient(
                api_key=key,
                model=AppConfig().rewrite.model,
                allow_external=True,
                retry_rate_limits=False,
            )
            async with groq_proposal_lock:
                return await asyncio.to_thread(
                    prepare_groq_retry,
                    active_checkpoint.parent,
                    request.segment_id,
                    client,
                    fresh=request.fresh,
                )
        except GroqRateLimitError as error:
            detail = "Groq is rate limited. You can edit the wording manually or retry later."
            if error.retry_after_seconds is not None:
                detail += f" Retry after approximately {error.retry_after_seconds:.0f} seconds."
            raise HTTPException(429, detail) from None
        except GroqRewriteError:
            raise HTTPException(502, "Groq could not generate a proposal; please retry.") from None
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(400, f"Unable to prepare the passage: {error}") from None

    @app.post("/api/checkpoint/edit")
    async def edit_checkpoint(edit: Edit) -> dict[str, str]:
        active_draft, active_checkpoint, _ = active_review["selection"]
        if active_checkpoint is None or active_draft is None:
            raise HTTPException(400, "A draft and checkpoint are required")
        checkpoint = read_record(active_checkpoint, TranslationCheckpoint)
        draft = read_record(active_draft, TranslationDraft)
        if any(row.source != draft.source_texts.get(row.segment_id) for row in checkpoint.segments):
            raise HTTPException(400, "Checkpoint source does not match the selected draft")
        rows = [row for row in checkpoint.segments if row.segment_id == edit.segment_id]
        if len(rows) != 1 or not edit.text.strip():
            raise HTTPException(400, "Invalid segment or empty text")
        checkpoint = checkpoint.model_copy(
            update={
                "segments": [
                    row.model_copy(
                        update={
                            "target": edit.text.strip(),
                            "predicted_seconds": None,
                            "measured_seconds": None,
                            "duration_error_seconds": None,
                        }
                    )
                    if row.segment_id == edit.segment_id
                    else row
                    for row in checkpoint.segments
                ]
            }
        )
        destination = paths.job / "review-ui-edits" / f"edit-{uuid.uuid4().hex}"
        destination.mkdir(parents=True, exist_ok=False)
        try:
            # apply validates checkpoint provenance; files remain unapproved.
            apply_translation_checkpoint(draft, checkpoint, destination / "draft.json")
            write_record_new(destination / "checkpoint.json", checkpoint)
        except (ValueError, OSError) as error:
            raise HTTPException(400, str(error)) from error
        return {"revision": str(destination), "status": "unapproved"}

    @app.get("/api/media/{kind}")
    async def media(kind: str) -> FileResponse:
        selected = {
            "original": controller.current_original_path(),
            "dubbed": controller.current_dubbed_path(),
        }.get(kind)
        if selected is None or not selected.is_file():
            raise HTTPException(404, "Configured media is unavailable")
        return FileResponse(selected, headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return controller.snapshot()

    @app.get("/api/events")
    async def events(once: bool = False) -> StreamingResponse:
        async def stream():
            previous = ""
            while True:
                current = json.dumps(controller.snapshot(), ensure_ascii=False)
                if current != previous:
                    yield f"data: {current}\n\n"
                    previous = current
                if once:
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/api/redub/prepare")
    async def start(edit: Edit) -> dict[str, str]:
        if worker is None and not can_prepare_redub():
            raise HTTPException(409, "A matching approved synthesis request is required")
        try:
            controller.start(edit)
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "started", "scope": "unapproved review revision only"}

    @app.post("/api/redub/run")
    async def run_redub(edit: RedubEdit) -> dict[str, str]:
        if redub_runner is None and not can_prepare_redub():
            raise HTTPException(409, "A matching approved synthesis request is required")
        try:
            controller.start(
                edit,
                worker=run_one_action_redub,
                initial_log=f"Starting one-action re-dub for {edit.segment_id}.",
                initial_stage="prepare",
            )
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "started", "scope": "one-action single-segment re-dub"}

    @app.post("/api/redub/segment")
    async def redub_local_segment_endpoint(edit: LocalRedubEdit) -> dict[str, str]:
        _, active_checkpoint, active_sealed = active_review["selection"]
        if active_sealed or active_checkpoint is None:
            raise HTTPException(409, "Local re-dub requires an unsealed local preview")
        if local_config is None:
            raise HTTPException(409, "Local model configuration is not set")
        if not edit.execute_metal:
            raise HTTPException(400, "Approve the Metal run to regenerate a passage")
        try:
            controller.start(
                LocalRedubJob(active_checkpoint.parent, {edit.segment_id: edit.text}),
                worker=run_local_redub,
                initial_log=f"Preparing a single-passage re-dub for {edit.segment_id}.",
                initial_stage="prepare",
            )
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "started", "scope": "local single-segment re-dub"}

    def queue_checkpoint(run: str) -> Path:
        _, selected, sealed = active_review["selection"]
        if (
            local_config is None
            or sealed
            or selected is None
            or selected.parent.name != run
            or attempt_video(paths.job, run) is None
        ):
            raise HTTPException(409, "Reload the selected local preview and try again.")
        if controller.snapshot()["status"] in {"running", "cancelling"}:
            raise HTTPException(409, "Wait for the current operation to finish.")
        return selected

    @app.post("/api/redub/queue")
    async def queue_passage(edit: QueuePassageEdit) -> dict[str, dict[str, str]]:
        selected = queue_checkpoint(edit.run)
        try:
            checkpoint = read_record(selected, TranslationCheckpoint)
            if not any(row.segment_id == edit.segment_id for row in checkpoint.segments):
                raise ValueError("The passage does not belong to the selected preview.")
            queue = _pending_passages(selected.parent)
            if edit.text is None:
                queue.edits.pop(edit.segment_id, None)
            elif not edit.text.strip():
                raise ValueError("Enter wording before saving the edit.")
            else:
                queue.edits[edit.segment_id] = edit.text.strip()
            _replace_review_record(selected.parent / "pending-redub.json", queue)
        except (OSError, ValueError) as error:
            raise HTTPException(400, str(error)) from error
        return {"edits": queue.edits}

    @app.post("/api/redub/queued")
    async def redub_queued(request: StartQueuedRedub) -> dict[str, int | str]:
        selected = queue_checkpoint(request.run)
        if not request.execute_metal:
            raise HTTPException(400, "Approve the Metal run to regenerate the saved passages.")
        try:
            edits = _pending_passages(selected.parent).edits
        except (OSError, ValueError) as error:
            raise HTTPException(409, "Could not read the saved passage edits.") from error
        if not edits:
            raise HTTPException(400, "Save at least one passage edit before re-dubbing.")
        if edits != request.expected_edits:
            raise HTTPException(
                409, "Saved passage edits changed. Reload the preview and review them."
            )
        try:
            controller.start(
                LocalRedubJob(selected.parent, edits, from_queue=True),
                worker=run_local_redub,
                initial_stage="prepare",
                initial_log="Getting your saved changes ready.",
            )
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "started", "passage_count": len(edits)}

    @app.post("/api/cancel")
    async def cancel() -> dict[str, str]:
        try:
            controller.cancel()
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "cancelling"}

    @app.post("/api/retry")
    async def retry() -> dict[str, str]:
        if controller.last_worker in (run_local, run_local_redub):
            raise HTTPException(409, "Start the operation again with fresh Metal authorization.")
        try:
            controller.retry()
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "started"}

    return app


PAGE = files("maya_dub").joinpath("review_page.html").read_text(encoding="utf-8")
LIBRARY_PAGE = files("maya_dub").joinpath("library_page.html").read_text(encoding="utf-8")
SETUP_PAGE = files("maya_dub").joinpath("setup_page.html").read_text(encoding="utf-8")


class ReviewDefaults(BaseModel):
    """Paths selected by this Mac user for ordinary app launches."""

    model_config = {"extra": "forbid"}
    job: Path | None = None
    local_config: Path | None = None


def _review_data_dir() -> Path:
    override = os.environ.get("INDICDUB_DATA_DIR")
    if override:
        return Path(override).expanduser().absolute()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "IndicDub"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "indicdub"


def _load_review_defaults(path: Path) -> ReviewDefaults:
    try:
        defaults = ReviewDefaults.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return ReviewDefaults()
    if any(value is not None and not value.is_absolute() for _, value in defaults):
        raise ValueError(f"Saved paths must be absolute in {path}")
    return defaults


def _save_review_defaults(path: Path, defaults: ReviewDefaults) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(defaults.model_dump_json(indent=2, exclude_none=True) + "\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _launch_roots() -> tuple[Path, ...]:
    # The venv lives inside the checkout in the documented install.
    return tuple(dict.fromkeys((Path.cwd(), Path(sys.prefix).parent)))


def _discover_local_profile() -> Path | None:
    for root in _launch_roots():
        for name in ("local-web.json", "local-web.example.json"):
            profile = root / "config" / name
            if profile.is_file():
                return profile
    return None


def _legacy_review_workspace() -> Path | None:
    for root in _launch_roots():
        job = root / "artifacts" / "review"
        if any((job / name).is_dir() for name in ("review-ui-runs", "review-ui-uploads")):
            return job.resolve()
    return None


def main() -> None:
    """Start only on loopback, using a per-user workspace unless overridden."""
    import uvicorn

    from maya_dub.config import discover_env_file, load_env_file

    parser = argparse.ArgumentParser(description="Run the local IndicDub web app")
    parser.add_argument(
        "--job",
        type=Path,
        help="override the saved or per-user review workspace for this launch",
    )
    parser.add_argument("--request-bundle", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--dubbed", type=Path)
    parser.add_argument("--result-bundle", type=Path)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--activity-json", type=Path)
    parser.add_argument("--vocals-wav", type=Path)
    parser.add_argument("--ambient-wav", type=Path)
    parser.add_argument("--derived-root", type=Path)
    parser.add_argument("--local-config", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--check-setup",
        action="store_true",
        help="check the local profile and exit without inference",
    )
    action.add_argument(
        "--save-defaults",
        action="store_true",
        help="remember the selected --job and/or --local-config for future launches, then exit",
    )
    action.add_argument(
        "--download-model",
        choices=[model.field for model in MODEL_SETUP],
        help="download one pinned model into the configured folder, then exit",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        help="KEY=VALUE secrets for this server (default: nearest .env)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    explicit_job = args.job is not None
    if args.save_defaults and not (explicit_job or args.local_config):
        parser.error("--save-defaults requires --job or --local-config")
    data_dir = _review_data_dir()
    settings = data_dir / "defaults.json"
    try:
        defaults = (
            _load_review_defaults(settings)
            if not explicit_job or args.save_defaults
            else ReviewDefaults()
        )
        if args.local_config is not None:
            args.local_config = args.local_config.expanduser().resolve()
        elif not explicit_job or args.save_defaults:
            args.local_config = defaults.local_config
            if args.local_config is not None and not args.local_config.is_file():
                print(f"Saved model profile is unavailable: {args.local_config}", file=sys.stderr)
                args.local_config = None
            args.local_config = args.local_config or _discover_local_profile()
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read the local app settings at {settings}: {error}")
    if args.download_model:
        if args.local_config is None:
            parser.error("--download-model requires a local model profile")
        try:
            model = next(
                model
                for model in local_model_setup(load_local_config(args.local_config))
                if model["field"] == args.download_model
            )
            if model["status"] == "present":
                print(f"{model['name']} is already available.")
                return
            if model["download_args"] is None:
                parser.error(f"Set {model['field']} to a regular local directory in your profile.")
            result = subprocess.run(model["download_args"], check=False)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if result.returncode:
            raise SystemExit(result.returncode)
        return
    if args.check_setup:
        if args.local_config is None:
            parser.error("--check-setup requires --local-config")
        try:
            issues = local_setup_issues(load_local_config(args.local_config))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if issues:
            print("Local setup needs attention:", file=sys.stderr)
            for issue in issues:
                print(f"- {issue}", file=sys.stderr)
            raise SystemExit(1)
        print("Local paths and Python packages are available. No models were loaded.")
        return
    try:
        legacy_job = None
        if explicit_job:
            args.job = args.job.expanduser().resolve()
        elif defaults.job is not None:
            args.job = defaults.job
            if not args.job.is_dir():
                parser.error(
                    f"Saved workspace {args.job} is unavailable. "
                    "Restore it or select another with --job."
                )
        else:
            default_job = data_dir / "workspace"
            legacy_job = _legacy_review_workspace() if not default_job.exists() else None
            args.job = legacy_job or default_job
        if args.save_defaults:
            if explicit_job and not args.job.is_dir():
                parser.error(f"Workspace {args.job} does not exist. Choose an existing workspace.")
            if args.local_config is not None:
                load_local_config(args.local_config)
            saved_job = args.job if explicit_job else defaults.job or legacy_job
            _save_review_defaults(
                settings, ReviewDefaults(job=saved_job, local_config=args.local_config)
            )
            print(f"Saved local workspace {args.job} in {settings}")
            return
        args.job.mkdir(mode=0o700, parents=True, exist_ok=True)
        if legacy_job is not None:
            _save_review_defaults(settings, defaults.model_copy(update={"job": legacy_job}))
    except (OSError, ValueError) as error:
        parser.error(f"Cannot set up the review workspace: {error}")
    print(f"Local workspace: {args.job}", file=sys.stderr)
    env_file = args.env_file or discover_env_file()
    if env_file is not None:
        loaded = load_env_file(env_file)
        if loaded:
            print(f"Loaded {', '.join(loaded)} from {env_file}", file=sys.stderr)
    app = create_app(
        ReviewPaths(
            args.job,
            args.request_bundle,
            args.draft,
            args.checkpoint,
            args.original,
            args.dubbed,
            args.result_bundle,
            gpu=args.gpu,
            wheel=args.wheel,
            activity_json=args.activity_json,
            vocals_wav=args.vocals_wav,
            ambient_wav=args.ambient_wav,
            derived_root=args.derived_root,
            local_config=args.local_config,
        )
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
