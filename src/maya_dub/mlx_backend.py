"""Local Apple Silicon Maya 2 Native backend via the MLX port.

The plugin is imported lazily and never at module import time. A caller may
inject a loader for tests; production loads ``maya2_mlx`` only when enabled.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from maya_dub.contracts import RuntimeReceipt
from maya_dub.languages import supports_synthesis

DEFAULT_MODEL_ID = "aruntemme/maya2-native-mlx-8bit"


class MlxTts:
    """Small adapter over the MLX port's Maya2MLX interface."""

    def __init__(
        self,
        *,
        backbone_bits: int | None = 8,
        depth_dtype: str = "bf16",
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        model_dir: Path | None = None,
        loader: Any | None = None,
    ) -> None:
        if backbone_bits not in (None, 4, 8):
            raise ValueError("backbone_bits must be None, 4 or 8")
        self.backbone_bits = backbone_bits
        self.depth_dtype = depth_dtype
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.model_dir = model_dir
        self._loader = loader
        self._tts: Any | None = None

    def load(self) -> Any:
        if self._tts is not None:
            return self._tts
        if self._loader is not None:
            self._tts = self._loader()
            return self._tts
        try:
            from maya2_mlx.tts import Maya2MLX
        except ImportError as error:
            raise RuntimeError(
                "the MLX backend requires maya2-mlx on Apple Silicon; install it with "
                "pip install 'maya2-mlx @ git+https://huggingface.co/aruntemme/maya2-native-mlx'"
            ) from error
        kwargs: dict[str, Any] = {"depth_dtype": self.depth_dtype}
        if self.backbone_bits is not None:
            kwargs["backbone_bits"] = self.backbone_bits
        if self.model_dir is not None:
            kwargs["repo"] = str(self.model_dir)
        self._tts = Maya2MLX.from_pretrained(**kwargs)
        return self._tts

    def register_voice(
        self,
        name: str,
        *,
        ref_audio: Path,
        ref_text: str,
        lang: str,
        mode: str = "icl_spk",
    ) -> None:
        if mode not in ("icl_spk", "spk"):
            raise ValueError(f"unsupported Maya conditioning mode: {mode!r}")
        if mode == "icl_spk" and not ref_text.strip():
            raise ValueError("reference transcript is required for voice cloning")
        self.load().register_voice(
            name,
            ref_audio=str(ref_audio),
            ref_text=ref_text,
            lang=lang,
            mode=mode,
        )

    def generate(
        self,
        text: str,
        *,
        lang: str,
        voice: str | None = None,
        seed: int | None = None,
        normalize: bool = True,
    ) -> Any:
        if not text.strip():
            raise ValueError("text is required")
        kwargs: dict[str, Any] = {"lang": lang, "normalize": normalize}
        if voice is not None:
            kwargs["voice"] = voice
        if seed is not None:
            kwargs["seed"] = seed
        for name, value in (
            ("temperature", self.temperature),
            ("top_k", self.top_k),
            ("top_p", self.top_p),
            ("repetition_penalty", self.repetition_penalty),
        ):
            if value is not None:
                kwargs[name] = value
        return self.load().generate(text, **kwargs)

    def stream(
        self,
        text: str,
        *,
        lang: str,
        voice: str | None = None,
        normalize: bool = True,
    ) -> Iterator[Any]:
        kwargs: dict[str, Any] = {"lang": lang, "normalize": normalize}
        if voice is not None:
            kwargs["voice"] = voice
        for name, value in (
            ("temperature", self.temperature),
            ("top_k", self.top_k),
            ("top_p", self.top_p),
            ("repetition_penalty", self.repetition_penalty),
        ):
            if value is not None:
                kwargs[name] = value
        yield from self.load().stream(text, **kwargs)

    def write_wav(self, wav: Any, destination: Path, sample_rate: int = 24000) -> Path:
        import numpy as np
        import soundfile as sf

        samples = np.asarray(wav)
        if samples.ndim > 1:
            samples = samples.reshape(-1)
        if samples.size == 0:
            raise ValueError("MLX backend returned empty audio")
        destination.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(destination), samples, sample_rate, subtype="PCM_16")
        return destination


class MlxEngineAdapter:
    """Adapt ``MlxTts`` to the sequential ``worker.Engine`` protocol."""

    def __init__(
        self,
        tts: MlxTts,
        verified_runtime: RuntimeReceipt,
        *,
        voice_id: str = "approved-reference",
        mode: str = "icl_spk",
    ) -> None:
        if mode not in ("icl_spk", "spk"):
            raise ValueError(f"unsupported Maya conditioning mode: {mode!r}")
        self.tts = tts
        self.runtime = RuntimeReceipt.model_validate_json(verified_runtime.model_dump_json())
        self.voice_id = voice_id
        self.mode = mode
        self.registered = False
        self._seed = self.runtime.seed
        self._normalize = bool(self.runtime.inference_settings.get("normalize", True))

    def runtime_receipt(self) -> RuntimeReceipt:
        return self.runtime

    def register_reference(
        self, audio: Path, text: str, language: str, *, mode: str | None = None
    ) -> None:
        if self.registered:
            raise ValueError("reference already registered for this engine")
        if not supports_synthesis(language):
            raise ValueError(f"Maya cannot synthesize language {language!r}")
        effective_mode = self.mode if mode is None else mode
        if effective_mode not in ("icl_spk", "spk"):
            raise ValueError(f"unsupported Maya conditioning mode: {effective_mode!r}")
        self.tts.register_voice(
            self.voice_id,
            ref_audio=audio,
            ref_text=text,
            lang=language,
            mode=effective_mode,
        )
        self.mode = effective_mode
        self.registered = True

    def generate(self, text: str, language: str, destination: Path) -> dict[str, JsonValue] | None:
        if not self.registered:
            raise ValueError("reference voice must be registered before synthesis")
        if not supports_synthesis(language):
            raise ValueError(f"Maya cannot synthesize language {language!r}")
        wav = self.tts.generate(
            text,
            lang=language,
            voice=self.voice_id,
            seed=self._seed,
            normalize=self._normalize,
        )
        self.tts.write_wav(wav, destination)
        return {
            "backend": "mlx",
            "voice_id": self.voice_id,
            "mode": self.mode,
            "backbone_bits": self.tts.backbone_bits,
            "depth_dtype": self.tts.depth_dtype,
        }
