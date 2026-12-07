"""Maya stream adapter for an already verified, loaded single-seat CUDA runtime.

This module never imports Maya or initializes CUDA. Provisioning and actual runtime
verification must occur before constructing this adapter; it is not a GPU launcher.
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from maya_dub.contracts import RuntimeReceipt, canonical_bytes

DEFAULT_TEMPERATURE = 0.85
DEFAULT_TOP_K = 64


@dataclass(frozen=True)
class VoiceHandle:
    """In-memory handle for a registered speaker reference voice."""

    voice_id: str
    ref_embedding: object | None = None
    ref_f0_median_hz: float | None = None
    ref_mode: Literal["icl_spk", "spk"] = "icl_spk"
    ref_text_trusted: bool = True
    speaker_id: str = "default"
    ref_audio: Path | None = None
    ref_text: str = ""
    language: str = ""


def _validate_temperature(temperature: Any) -> float:
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Maya sampling temperature must be positive (greedy decoding disallowed)")
    return float(temperature)


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Maya sampling seed must be an integer in [0, 2**32 - 1]")
    return seed


class MayaStreamAdapter:
    """Manage verified in-memory cloned voices for one loaded Maya session."""

    def __init__(
        self,
        tts: Any,
        verified_runtime: RuntimeReceipt,
        *,
        allow_multi_voice: bool = False,
        allow_spk_fallback: bool = False,
        allow_sampling_override: bool = False,
    ) -> None:
        settings = verified_runtime.inference_settings
        required = {
            "mode",
            "normalize",
            "seed",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "timeout",
        }
        if set(settings) != required or settings["mode"] not in ("icl_spk", "spk"):
            raise ValueError("unsupported Maya generation settings")
        if settings["seed"] != verified_runtime.seed:
            raise ValueError("Maya sampling seed differs from runtime seed")
        _validate_temperature(settings["temperature"])
        self.tts = tts
        # Detach mutable persisted settings from the caller. A conditioning mode
        # is part of the approved runtime unless explicitly opted in per policy.
        self.runtime = RuntimeReceipt.model_validate_json(verified_runtime.model_dump_json())
        self._runtime_identity = canonical_bytes(self.runtime)
        self.mode: Literal["icl_spk", "spk"] = settings["mode"]
        self.registered = False
        self.voice_id = "approved-reference" if self.mode == "icl_spk" else "approved-reference-spk"
        self._voices: dict[str, VoiceHandle] = {}
        self._spk_fallback_voice_ids: dict[str, str] = {}
        self._allow_multi_voice = allow_multi_voice
        self._allow_spk_fallback = allow_spk_fallback
        self._allow_sampling_override = allow_sampling_override

    def _check_runtime(self) -> None:
        expected_voice = (
            "approved-reference" if self.mode == "icl_spk" else "approved-reference-spk"
        )
        if (
            canonical_bytes(self.runtime) != self._runtime_identity
            or self.mode != self.runtime.inference_settings["mode"]
            or self.voice_id != expected_voice
        ):
            raise ValueError("Maya runtime settings changed after adapter initialization")

    def runtime_receipt(self) -> RuntimeReceipt:
        return self.runtime

    @property
    def voices(self) -> MappingProxyType[str, VoiceHandle]:
        return MappingProxyType(self._voices)

    def get_voice(self, speaker_id: str = "default") -> VoiceHandle:
        if speaker_id not in self._voices:
            raise ValueError(f"voice not registered for speaker {speaker_id!r}")
        return self._voices[speaker_id]

    def supports_spk_fallback(self) -> bool:
        return self._allow_spk_fallback and bool(getattr(self.tts, "supports_spk", True))

    def _register_tts_voice(
        self, voice_id: str, audio: Path, text: str, language: str, mode: Literal["icl_spk", "spk"]
    ) -> None:
        if mode == "icl_spk":
            self.tts.register_voice(
                voice_id, ref_audio=str(audio), ref_text=text, lang=language, mode=mode
            )
        else:
            self.tts.register_voice(voice_id, ref_audio=str(audio), mode=mode)

    def register_reference(self, audio: Path, text: str, language: str) -> None:
        self._check_runtime()
        if self.registered or "default" in self._voices:
            raise ValueError("reference already registered for this engine")
        self._register_tts_voice(self.voice_id, audio, text, language, self.mode)
        self._voices["default"] = VoiceHandle(
            voice_id=self.voice_id,
            ref_mode=self.mode,
            speaker_id="default",
            ref_audio=audio,
            ref_text=text,
            language=language,
        )
        if self.mode == "spk":
            self._spk_fallback_voice_ids["default"] = self.voice_id
        self.registered = True

    def register_voice(
        self,
        speaker_id: str,
        audio: Path,
        text: str,
        language: str,
        *,
        mode: Literal["icl_spk", "spk"] | None = None,
        ref_f0_median_hz: float | None = None,
        ref_embedding: object | None = None,
        ref_text_trusted: bool = True,
    ) -> VoiceHandle:
        """Register one reference handle per speaker within this session."""
        self._check_runtime()
        if not speaker_id or not isinstance(speaker_id, str):
            raise ValueError("speaker_id must be a non-empty string")
        if speaker_id in self._voices:
            raise ValueError(f"voice already registered for speaker {speaker_id!r}")
        if self._voices and not self._allow_multi_voice:
            raise ValueError("multi-voice registration requires allow_multi_voice")
        if mode is None:
            if not ref_text_trusted and self.mode == "icl_spk" and self._allow_spk_fallback:
                effective_mode: Literal["icl_spk", "spk"] = "spk"
            else:
                effective_mode = self.mode
        else:
            if mode not in ("icl_spk", "spk"):
                raise ValueError(f"unsupported Maya conditioning mode: {mode!r}")
            if mode != self.mode and not self._allow_spk_fallback:
                raise ValueError("conditioning mode override requires allow_spk_fallback")
            effective_mode = mode
        if speaker_id == "default":
            voice_id = (
                "approved-reference" if effective_mode == "icl_spk" else "approved-reference-spk"
            )
        else:
            voice_id = (
                f"voice-{speaker_id}" if effective_mode == "icl_spk" else f"voice-{speaker_id}-spk"
            )
        self._register_tts_voice(voice_id, audio, text, language, effective_mode)
        handle = VoiceHandle(
            voice_id=voice_id,
            ref_embedding=ref_embedding,
            ref_f0_median_hz=ref_f0_median_hz,
            ref_mode=effective_mode,
            ref_text_trusted=ref_text_trusted,
            speaker_id=speaker_id,
            ref_audio=audio,
            ref_text=text,
            language=language,
        )
        self._voices[speaker_id] = handle
        if effective_mode == "spk":
            self._spk_fallback_voice_ids[speaker_id] = voice_id
        if speaker_id == "default" and effective_mode == self.mode:
            self.registered = True
        return handle

    def _stream_to_wav(
        self,
        text: str,
        language: str,
        voice_id: str,
        destination: Path,
        settings: dict[str, Any],
    ) -> dict:
        info: dict = {}
        with wave.open(str(destination), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            for chunk in self.tts.stream(
                text,
                lang=language,
                voice=voice_id,
                info=info,
                **settings,
            ):
                if str(chunk.dtype) != "int16" or chunk.ndim != 1:
                    raise ValueError("unexpected Maya PCM chunk format")
                output.writeframes(chunk.tobytes())
        stops = info.get("stops")
        if (
            not isinstance(stops, list)
            or not stops
            or any(
                not isinstance(stop, dict) or not str(stop.get("reason", "")).startswith("aeos")
                for stop in stops
            )
        ):
            raise ValueError("Maya generation did not reach natural audio EOS")
        return info

    def generate(self, text: str, language: str, destination: Path) -> dict:
        self._check_runtime()
        if not self.registered or "default" not in self._voices:
            raise ValueError("approved reference not registered")
        return self._stream_to_wav(
            text, language, self.voice_id, destination, dict(self.runtime.inference_settings)
        )

    def generate_for_voice(
        self,
        speaker_id: str,
        text: str,
        language: str,
        destination: Path,
        *,
        seed: int | None = None,
        temperature: float | None = None,
        normalize: bool | None = None,
        mode: Literal["icl_spk", "spk"] | None = None,
    ) -> dict:
        """Synthesize using a registered speaker handle and opt-in per-attempt controls."""
        self._check_runtime()
        handle = self.get_voice(speaker_id)
        effective_mode: Literal["icl_spk", "spk"] = handle.ref_mode if mode is None else mode
        if effective_mode not in ("icl_spk", "spk"):
            raise ValueError(f"unsupported Maya conditioning mode: {effective_mode!r}")
        if effective_mode != handle.ref_mode:
            if not self.supports_spk_fallback() or effective_mode != "spk":
                raise ValueError("conditioning mode fallback requires allow_spk_fallback")
            if speaker_id not in self._spk_fallback_voice_ids:
                if handle.ref_audio is None:
                    raise ValueError("cannot register spk fallback without reference audio")
                fallback_voice_id = (
                    handle.voice_id
                    if handle.voice_id.endswith("-spk")
                    else f"{handle.voice_id}-spk"
                )
                self._register_tts_voice(
                    fallback_voice_id,
                    handle.ref_audio,
                    handle.ref_text,
                    handle.language,
                    "spk",
                )
                self._spk_fallback_voice_ids[speaker_id] = fallback_voice_id
            target_voice_id = self._spk_fallback_voice_ids[speaker_id]
        else:
            target_voice_id = handle.voice_id

        settings = dict(self.runtime.inference_settings)
        settings["mode"] = effective_mode
        if seed is not None:
            if not self._allow_sampling_override:
                raise ValueError("per-attempt seed override requires allow_sampling_override")
            settings["seed"] = _validate_seed(seed)
        if temperature is not None:
            if not self._allow_sampling_override:
                raise ValueError(
                    "per-attempt temperature override requires allow_sampling_override"
                )
            settings["temperature"] = _validate_temperature(temperature)
        if normalize is not None:
            if not isinstance(normalize, bool):
                raise ValueError("normalize must be a boolean")
            if normalize != settings["normalize"] and not self._allow_sampling_override:
                raise ValueError("normalize override requires allow_sampling_override")
            settings["normalize"] = normalize
        elif self._allow_sampling_override:
            settings["normalize"] = True
        return self._stream_to_wav(text, language, target_voice_id, destination, settings)
