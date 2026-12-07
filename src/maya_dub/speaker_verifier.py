"""Opt-in, local-only speaker embedding adapter and offline model loaders.

No model is downloaded by this module. Callers must provide a local model
directory or `.onnx` file (or an explicit loader); all loaders operate strictly
offline on CPU. Scores are observations and are not calibrated acceptance
decisions.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol


class LocalEmbeddingModel(Protocol):
    def embed(self, mono_samples: object, sample_rate: int) -> object:
        """Produce a single speaker embedding from 16 kHz mono samples."""
        ...


LocalLoader = Callable[[Path], LocalEmbeddingModel]


def _resolve_onnx_path(path: Path) -> Path:
    resolved = Path(path).expanduser().resolve(strict=True)
    if resolved.is_dir():
        candidates = [
            entry
            for entry in sorted(resolved.iterdir())
            if entry.is_file() and entry.suffix.lower() == ".onnx"
        ]
        if not candidates:
            raise ValueError("local WeSpeaker directory is missing a .onnx model file")
        if len(candidates) > 1:
            raise ValueError("local WeSpeaker directory contains multiple .onnx files")
        resolved = candidates[0]
    elif not resolved.is_file() or resolved.suffix.lower() != ".onnx":
        raise ValueError("WeSpeaker model path must be a local .onnx file")
    if resolved.stat().st_size <= 0:
        raise ValueError("local WeSpeaker .onnx file is empty")
    return resolved


def _extract_log_mel_fbank(samples: Any, sample_rate: int, *, n_mels: int = 80) -> Any:
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("WeSpeaker feature extraction requires librosa") from exc
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=n_mels,
        fmin=20.0,
        fmax=min(7600.0, sample_rate / 2.0),
    )
    feats = np.log(np.maximum(mel, 1e-10)).T.astype(np.float32)
    feats = feats - feats.mean(axis=0, keepdims=True)
    return feats[None, :, :]


class WeSpeakerOnnxModel:
    """Offline CPU-only wrapper around an ONNX Runtime WeSpeaker session."""

    def __init__(self, session: Any) -> None:
        inputs = list(session.get_inputs())
        outputs = list(session.get_outputs())
        if not inputs or not outputs:
            raise ValueError("WeSpeaker ONNX session must declare at least one input and output")
        self._session = session
        self._input_name = inputs[0].name
        self._input_shape = tuple(inputs[0].shape or ())

    def embed(self, mono_samples: object, sample_rate: int) -> object:
        import numpy as np

        audio = np.asarray(mono_samples, dtype=np.float32).reshape(-1)
        rank = len(self._input_shape)
        if rank == 3:
            last_dim = self._input_shape[-1]
            n_mels = int(last_dim) if isinstance(last_dim, int) and last_dim > 1 else 80
            model_input = _extract_log_mel_fbank(audio, sample_rate, n_mels=n_mels)
        elif rank == 1:
            model_input = audio
        else:
            model_input = audio[None, :]
        outputs = self._session.run(None, {self._input_name: model_input})
        if not outputs:
            raise ValueError("WeSpeaker ONNX model returned no outputs")
        return np.asarray(outputs[0], dtype=float).reshape(-1)


def load_wespeaker_onnx(
    path: Path, *, session_factory: Callable[[Path], Any] | None = None
) -> WeSpeakerOnnxModel:
    """Validate and load a local WeSpeaker `.onnx` model without network access."""
    model_path = _resolve_onnx_path(path)
    if session_factory is not None:
        session = session_factory(model_path)
    else:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("WeSpeaker ONNX verification requires onnxruntime") from exc
        try:
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ValueError(f"invalid local WeSpeaker ONNX model: {exc}") from exc
    return WeSpeakerOnnxModel(session)


def _resolve_speechbrain_classifier_cls() -> Any:
    try:
        from speechbrain.inference.speaker import EncoderClassifier

        return EncoderClassifier
    except ImportError:
        try:
            from speechbrain.pretrained import EncoderClassifier

            return EncoderClassifier
        except ImportError as exc:
            raise RuntimeError(
                "speechbrain is required to load local ECAPA speaker models"
            ) from exc


class SpeechBrainEcapaModel:
    """Offline CPU-only wrapper around a SpeechBrain EncoderClassifier."""

    def __init__(self, classifier: Any) -> None:
        if not callable(getattr(classifier, "encode_batch", None)):
            raise ValueError("SpeechBrain classifier must implement encode_batch")
        self._classifier = classifier

    def embed(self, mono_samples: object, sample_rate: int) -> object:
        import numpy as np

        audio = np.asarray(mono_samples, dtype=np.float32).reshape(-1)
        try:
            import torch

            batch: Any = torch.as_tensor(audio, dtype=torch.float32).unsqueeze(0)
        except ImportError:
            batch = audio[None, :]
        embedding = self._classifier.encode_batch(batch)
        if hasattr(embedding, "detach"):
            embedding = embedding.detach().cpu().numpy()
        return np.asarray(embedding, dtype=float).reshape(-1)


class SpeechBrainCheckpointEcapaModel:
    """Offline CPU-only ECAPA-TDNN wrapper loading `embedding_model.ckpt` directly.

    Matches Maya3's corpus ECAPA recipe (`Fbank(n_mels=80)` -> sentence
    `InputNormalization` -> `ECAPA_TDNN`) without invoking `EncoderClassifier.from_hparams`
    or Hugging Face Hub fetches for auxiliary files not in the provisioned bundle.
    """

    def __init__(self, checkpoint_path: Path) -> None:
        import torch
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization

        self._fbank = Fbank(n_mels=80).eval()
        self._norm = InputNormalization(norm_type="sentence", std_norm=False).eval()
        emb = ECAPA_TDNN(
            input_size=80,
            channels=[1024, 1024, 1024, 1024, 3072],
            kernel_sizes=[5, 3, 3, 3, 1],
            dilations=[1, 2, 3, 4, 1],
            attention_channels=128,
            lin_neurons=192,
        ).eval()
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        emb.load_state_dict(state, strict=True)
        self._emb = emb

    def embed(self, mono_samples: object, sample_rate: int) -> object:
        import numpy as np
        import torch

        audio = np.asarray(mono_samples, dtype=np.float32).reshape(-1)
        with torch.inference_mode():
            w16 = torch.as_tensor(audio, dtype=torch.float32).unsqueeze(0)
            lengths = torch.ones(1, dtype=torch.float32)
            feats = self._norm(self._fbank(w16), lengths)
            vec = self._emb(feats, lengths).reshape(-1)
            vec = torch.nn.functional.normalize(vec, dim=0)
            return vec.cpu().numpy()


def load_speechbrain_ecapa(
    directory: Path, *, classifier_cls: Any | None = None
) -> SpeechBrainEcapaModel | SpeechBrainCheckpointEcapaModel:
    """Load a local SpeechBrain ECAPA checkpoint on CPU under HF_HUB_OFFLINE=1."""
    root = Path(directory).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("speaker model path must be a local directory")
    for name in ("hyperparams.yaml", "embedding_model.ckpt"):
        if not (root / name).is_file():
            raise ValueError(f"local speaker model is missing {name}")
    if classifier_cls is None:
        try:
            return SpeechBrainCheckpointEcapaModel(root / "embedding_model.ckpt")
        except ImportError:
            pass
    target_cls = (
        classifier_cls if classifier_cls is not None else _resolve_speechbrain_classifier_cls()
    )
    previous_offline = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        classifier = target_cls.from_hparams(
            source=str(root),
            savedir=str(root),
            run_opts={"device": "cpu"},
        )
    finally:
        if previous_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous_offline
    return SpeechBrainEcapaModel(classifier)


class LocalSpeakerVerifier:
    """Adapter around a caller-supplied local model; initialization is explicit.

    The injected loader must use only the supplied directory and must not fetch
    anything. The adapter does not enforce the loader's network behavior.
    """

    def __init__(self, model: LocalEmbeddingModel):
        self._model = model

    @classmethod
    def from_local_directory(cls, directory: Path, *, loader: LocalLoader) -> LocalSpeakerVerifier:
        root = Path(directory).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("speaker model path must be a local directory")
        for name in ("hyperparams.yaml", "embedding_model.ckpt"):
            if not (root / name).is_file():
                raise ValueError(f"local speaker model is missing {name}")
        if not callable(loader):
            raise ValueError("an offline local speaker model loader is required")
        return cls(loader(root))

    @classmethod
    def from_wespeaker_onnx(
        cls, path: Path, *, session_factory: Callable[[Path], Any] | None = None
    ) -> LocalSpeakerVerifier:
        return cls(load_wespeaker_onnx(path, session_factory=session_factory))

    @classmethod
    def from_speechbrain_ecapa(
        cls, directory: Path, *, classifier_cls: Any | None = None
    ) -> LocalSpeakerVerifier:
        return cls.from_local_directory(
            directory,
            loader=lambda root: load_speechbrain_ecapa(root, classifier_cls=classifier_cls),
        )

    def embedding(self, wav: Sequence[float], sample_rate: int):
        """Average stereo to mono, resample to 16 kHz, and return an embedding.

        Does not alter the source samples. Optional numpy/scipy imports occur only
        when invoked. Reject silence and malformed data rather than scoring them.
        """
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("sample rate must be a positive integer")
        try:
            import numpy as np
            from scipy.signal import resample_poly
        except ImportError as exc:
            raise RuntimeError("speaker verification requires numpy and scipy") from exc
        audio = np.asarray(wav, dtype=float)
        if audio.ndim == 2 and audio.shape[1] in (1, 2):
            audio = audio.mean(axis=1)
        elif audio.ndim != 1:
            raise ValueError("speaker audio must be mono or stereo samples")
        if audio.size == 0 or not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) <= 1e-8:
            raise ValueError("speaker audio must be finite and non-silent")
        divisor = math.gcd(sample_rate, 16000)
        if sample_rate != 16000:
            audio = resample_poly(audio, 16000 // divisor, sample_rate // divisor)
        vector = np.asarray(self._model.embed(audio, 16000), dtype=float).reshape(-1)
        if vector.size == 0 or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) <= 1e-12:
            raise ValueError("speaker model returned an invalid embedding")
        return vector

    def similarity(self, wav: Sequence[float], sample_rate: int, reference: object) -> float:
        """Return cosine similarity to a provided reference embedding."""
        import numpy as np

        candidate = self.embedding(wav, sample_rate)
        ref = np.asarray(reference, dtype=float).reshape(-1)
        if (
            ref.size != candidate.size
            or not np.all(np.isfinite(ref))
            or np.linalg.norm(ref) <= 1e-12
        ):
            raise ValueError("invalid reference speaker embedding")
        score = float(np.dot(candidate, ref) / (np.linalg.norm(candidate) * np.linalg.norm(ref)))
        return float(np.clip(score, -1.0, 1.0))


def load_speaker_verifier(
    path: Path,
    *,
    backend: Literal["auto", "wespeaker", "speechbrain"] = "auto",
    session_factory: Callable[[Path], Any] | None = None,
    classifier_cls: Any | None = None,
) -> LocalSpeakerVerifier:
    """Load an offline CPU speaker verifier from a local `.onnx` file or model directory."""
    resolved = Path(path).expanduser().resolve(strict=True)
    if backend == "wespeaker":
        return LocalSpeakerVerifier.from_wespeaker_onnx(resolved, session_factory=session_factory)
    if backend == "speechbrain":
        return LocalSpeakerVerifier.from_speechbrain_ecapa(resolved, classifier_cls=classifier_cls)
    if backend != "auto":
        raise ValueError(f"unsupported speaker verifier backend: {backend!r}")
    if (resolved.is_file() and resolved.suffix.lower() == ".onnx") or (
        resolved.is_dir()
        and any(p.is_file() and p.suffix.lower() == ".onnx" for p in resolved.iterdir())
    ):
        return LocalSpeakerVerifier.from_wespeaker_onnx(resolved, session_factory=session_factory)
    if resolved.is_dir():
        return LocalSpeakerVerifier.from_speechbrain_ecapa(resolved, classifier_cls=classifier_cls)
    raise ValueError("speaker model path must be a local .onnx file or model directory")
