"""Small, explicit local configuration; never load legacy environments."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class AsrDefaults(_Section):
    """Frozen ASR choices; no further model benchmarking."""

    indic_engine: Literal["bodhan"] = "bodhan"
    english_engine: Literal["sravaani", "faster-whisper"] = "sravaani"
    fallback_indic: Literal["IndicConformer"] = "IndicConformer"
    fallback_english: Literal["Faster-Whisper"] = "Faster-Whisper"


class LocalAsrConfig(_Section):
    """ASR model directories and pinned revisions for a local run."""

    asr_model: Path
    asr_revision: str
    asr_fallback: Path
    asr_fallback_revision: str

    def validate_directories(self) -> None:
        for path in (self.asr_model, self.asr_fallback):
            if path.is_symlink() or not path.is_dir():
                raise ValueError(f"Model directory is missing or unsafe: {path}")


class TranslationDefaults(_Section):
    """Frozen MT choices: IndicTrans2 direct, English pivot for Indic -> Indic."""

    engine: Literal["indictrans2"] = "indictrans2"
    indic_to_english_model: str = "ai4bharat/indictrans2-indic-en-dist-200M"
    english_to_indic_model: str = "ai4bharat/indictrans2-en-indic-1B"
    english_pivot: bool = True
    min_speed: float = Field(default=0.87, ge=0.5, le=1.5)
    max_speed: float = Field(default=1.23, ge=1.0, le=1.5)


class RewriteDefaults(_Section):
    """Live rewrite defaults. ``review_only`` disables the external call."""

    provider: Literal["groq"] = "groq"
    model: str = "openai/gpt-oss-120b"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_env: str = "GROQ_API_KEY"
    review_only: bool = False
    dual_candidates: bool = True
    max_speed: float = Field(default=1.23, ge=1.0, le=1.5)
    min_speed: float = Field(default=0.87, ge=0.5, le=1.5)


class AudioDefaults(_Section):
    """Delivery-audio defaults for the bound-slack finalizer."""

    target_i: float = -16.0
    target_tp: float = -1.0
    ambient_duck_db: float = -5.0
    crossfade_ms: int = Field(default=65, ge=0, le=200)
    max_speed: float = Field(default=1.23, ge=1.0, le=1.5)
    # Residual-background voice smoothing. These are post-processing aids,
    # not a substitute for a cleaner reference or a new synthesis.
    voice_denoise_nf: float = Field(default=-55.0, ge=-80.0, le=-20.0)
    voice_deess: float = Field(default=0.35, ge=0.0, le=1.0)
    voice_lowpass_hz: float = Field(default=10500.0, ge=6000.0, le=12000.0)
    voice_presence_db: float = Field(default=-2.0, ge=-6.0, le=0.0)
    voice_compression_ratio: float = Field(default=1.4, ge=1.0, le=6.0)
    # Graceful overflow ladder: allow a faster emergency tempo before leaving
    # a flagged silent slot. Normal targets still use rewrite.max_speed.
    emergency_max_speed: float = Field(default=1.5, ge=1.23, le=2.0)
    source_pause_match: bool = True
    source_pause_duck_db: float = Field(default=-18.0, ge=-30.0, le=0.0)
    source_pause_fade_ms: float = Field(default=20.0, ge=1.0, le=100.0)
    # Residual beds carry Demucs' bright noise floor under source speech. A
    # gentle duck there matches the original's noise floor without pumping.
    background_speech_gate_db: float = Field(default=-6.0, ge=-30.0, le=0.0)
    background_speech_fade_ms: float = Field(default=120.0, ge=0.0, le=200.0)
    # Reference cleaning before cloning: Demucs vocals only, then a measured
    # noise-floor gate. Keeps the reference speech-only so the clone does not
    # inherit the recording's noise floor.
    reference_clean: bool = True
    reference_highpass_hz: float = Field(default=70.0, gt=0.0, le=200.0)
    reference_denoise_nr: float = Field(default=12.0, ge=0.01, le=97.0)
    reference_denoise_nf: float | None = Field(default=None, ge=-80.0, le=-20.0)


class MlxDefaults(_Section):
    """Local Apple Silicon backend; disabled until explicitly enabled."""

    enabled: bool = False
    model_id: str = "aruntemme/maya2-native-mlx-8bit"
    # User-selected voice profile (ears, not similarity score): full-precision
    # bf16 backbone, icl_spk conditioning, temperature 0.70.
    backbone_bits: Literal[4, 8] | None = None
    depth_dtype: str = "bf16"
    temperature: float = Field(default=0.70, ge=0.1, le=1.5)
    top_k: int = Field(default=64, ge=1, le=1000)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.0)


class WebDefaults(_Section):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    artifacts_dir: Path = Path("artifacts")
    ffmpeg: str = Field(default="ffmpeg", min_length=1)
    ffprobe: str = Field(default="ffprobe", min_length=1)
    rubberband: str = Field(default="rubberband", min_length=1)
    tool_timeout_seconds: float = Field(default=10, gt=0, le=120)
    media_timeout_seconds: float = Field(default=600, gt=0, le=7200)
    separation_timeout_seconds: float = Field(default=3600, gt=0, le=7200)
    asr: AsrDefaults = AsrDefaults()
    translation: TranslationDefaults = TranslationDefaults()
    rewrite: RewriteDefaults = RewriteDefaults()
    audio: AudioDefaults = AudioDefaults()
    mlx: MlxDefaults = MlxDefaults()
    web: WebDefaults = WebDefaults()


def load_config(path: Path | None = None) -> AppConfig:
    """Resolve relative artifact paths against the config, or the caller's cwd."""
    if path is None:
        data = {}
        base = Path.cwd()
    else:
        path = path.expanduser().resolve()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("configuration must be a YAML mapping")
        base = path.parent
    config = AppConfig.model_validate(data)
    artifacts = config.artifacts_dir.expanduser()
    if not artifacts.is_absolute():
        artifacts = base / artifacts
    return config.model_copy(update={"artifacts_dir": artifacts.resolve()})


# Local environment settings

DEFAULT_ENV_FILE = ".env"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines, allowing comments, ``export`` and quotes."""
    values: dict[str, str] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not (key[0].isalpha() or key[0] == "_"):
            continue
        if not all(character.isalnum() or character == "_" for character in key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_env_file(path: Path, *, environ: dict[str, str] | None = None) -> list[str]:
    """Copy missing variables from ``path`` into ``environ`` and return their names."""
    target = os.environ if environ is None else environ
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        return []
    loaded: list[str] = []
    for key, value in parse_env_file(path).items():
        if target.get(key):
            continue
        target[key] = value
        loaded.append(key)
    return loaded


def discover_env_file(start: Path | None = None) -> Path | None:
    """Find ``.env`` in ``start``, the working directory, or the repository root."""
    candidates: list[Path] = []
    if start is not None:
        candidate = Path(start)
        candidates.append(
            candidate if candidate.name == DEFAULT_ENV_FILE else candidate / DEFAULT_ENV_FILE
        )
    candidates.append(Path.cwd() / DEFAULT_ENV_FILE)
    candidates.append(Path(__file__).resolve().parents[2] / DEFAULT_ENV_FILE)
    for candidate in candidates:
        if candidate.is_file() and not candidate.is_symlink():
            return candidate
    return None


# Read-only setup checks


def _tool_receipt(command: str, timeout: float) -> dict:
    executable = shutil.which(command)
    if executable is None:
        return {"ok": False, "command": command, "error": "executable not found on PATH"}
    try:
        result = subprocess.run(
            [executable, "-version"], capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "command": command, "path": executable, "error": str(exc)}
    lines = (result.stdout or result.stderr).splitlines()
    return {
        "ok": result.returncode == 0,
        "path": executable,
        "version": lines[0] if lines else "no version output",
        "exit_code": result.returncode,
    }


def diagnose(config: AppConfig) -> dict:
    """Report CPU-side tool and backend prerequisites for the doctor command."""
    from maya_dub.backend_identity import all_backend_capabilities

    python_ok = sys.version_info[:2] == (3, 11)
    tools = {
        name: _tool_receipt(getattr(config, name), config.tool_timeout_seconds)
        for name in ("ffmpeg", "ffprobe")
    }
    backends = {
        name: capability.model_dump()
        for name, capability in all_backend_capabilities(config=config).items()
    }
    return {
        "ok": python_ok and all(tool["ok"] for tool in tools.values()),
        "python": {"ok": python_ok, "version": platform.python_version(), "path": sys.executable},
        "tools": tools,
        "backends": backends,
        "artifacts_dir": str(config.artifacts_dir),
        "scope": "local CPU preparation; Maya GPU runtime is separate and unverified",
    }
