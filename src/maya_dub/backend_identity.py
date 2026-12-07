"""Describe synthesis backends and validate backend-aware request and result contracts."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from maya_dub.config import AppConfig
from maya_dub.contracts import (
    Contract,
    FileAsset,
    Identifier,
    Language,
    ReviewInputs,
    ReviewRecord,
    Revision,
    SegmentResult,
    Sha256,
    Text,
    canonical_bytes,
    check_inventory,
    digest,
    unique_ids,
)
from maya_dub.languages import SYNTHESIS_LANGUAGES
from maya_dub.mlx_preflight import inspect_mlx_environment


class ComponentIdentity(Contract):
    """Exact implementation and asset identities, including conversion provenance."""

    revision: Revision
    asset_sha256: Sha256
    precision: Text
    quantization: Text


class BackendIdentity(Contract):
    backend: Literal["cuda", "mlx"]
    implementation_revision: Revision
    original_maya_revision: Revision
    backbone: ComponentIdentity
    tokenizer: ComponentIdentity
    codec: ComponentIdentity
    speaker: ComponentIdentity
    conversion_sha256: Sha256 | None
    environment_sha256: Sha256
    device: Text


class ConditioningIdentityV2(Contract):
    """Inputs whose changes invalidate reference conditioning reuse."""

    schema_version: Literal["2.0"]
    backend: BackendIdentity
    reference_sha256: Sha256
    reference_text: Text
    reference_language: Language
    preprocessing_sha256: Sha256
    conditioning_mode: Text
    normalization: Text
    settings_sha256: Sha256

    @property
    def cache_key(self) -> str:
        return digest(self)


class BackendCapabilities(Contract):
    backend: Literal["cuda", "mlx"]
    available: bool
    reference_cloning: bool
    languages: tuple[Language, ...] = Field(min_length=1)
    reason: str | None

    def require_reference_clone(self, language: str) -> None:
        if not self.available or not self.reference_cloning or language not in self.languages:
            raise ValueError(self.reason or "requested reference cloning capability is unavailable")


_SUPPORTED_SYNTHESIS_LANGUAGES: tuple[Language, ...] = tuple(sorted(SYNTHESIS_LANGUAGES))


def inspect_backend_capabilities(
    backend: Literal["cuda", "mlx"],
    *,
    config: AppConfig | None = None,
    mlx_report: Mapping[str, Any] | None = None,
    cuda_available: bool | None = None,
) -> BackendCapabilities:
    """Inspect backend availability and capabilities without loading models or GPU runtimes."""
    if backend == "mlx":
        if config is not None and not config.mlx.enabled:
            return BackendCapabilities(
                backend="mlx",
                available=False,
                reference_cloning=False,
                languages=_SUPPORTED_SYNTHESIS_LANGUAGES,
                reason="MLX backend is disabled in configuration (mlx.enabled is false)",
            )
        report = mlx_report if mlx_report is not None else inspect_mlx_environment()
        if not report.get("prerequisites_present", False):
            blockers = report.get("blockers") or []
            reason = (
                "; ".join(str(item) for item in blockers)
                if blockers
                else "MLX prerequisites are not met"
            )
            return BackendCapabilities(
                backend="mlx",
                available=False,
                reference_cloning=False,
                languages=_SUPPORTED_SYNTHESIS_LANGUAGES,
                reason=reason,
            )
        return BackendCapabilities(
            backend="mlx",
            available=True,
            reference_cloning=True,
            languages=_SUPPORTED_SYNTHESIS_LANGUAGES,
            reason=None,
        )
    if backend == "cuda":
        if cuda_available is None:
            cuda_available = (
                importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("maya3") is not None
            )
        if not cuda_available:
            return BackendCapabilities(
                backend="cuda",
                available=False,
                reference_cloning=False,
                languages=_SUPPORTED_SYNTHESIS_LANGUAGES,
                reason="CUDA synthesis requires torch and maya3 in a provisioned GPU environment",
            )
        return BackendCapabilities(
            backend="cuda",
            available=True,
            reference_cloning=True,
            languages=_SUPPORTED_SYNTHESIS_LANGUAGES,
            reason=None,
        )
    raise ValueError(f"unsupported backend: {backend!r}")


def all_backend_capabilities(
    *,
    config: AppConfig | None = None,
    mlx_report: Mapping[str, Any] | None = None,
    cuda_available: bool | None = None,
) -> dict[str, BackendCapabilities]:
    """Return capability reports for all supported synthesis backends."""
    return {
        "cuda": inspect_backend_capabilities("cuda", config=config, cuda_available=cuda_available),
        "mlx": inspect_backend_capabilities("mlx", config=config, mlx_report=mlx_report),
    }


# Backend-aware draft wire records, independent of the existing CUDA 1.0 readers


class RequestV2(Contract):
    schema_version: Literal["2.0"]
    job_id: Identifier
    attempt_id: Identifier
    inputs: ReviewInputs
    review: ReviewRecord
    backend: BackendIdentity
    conditioning: ConditioningIdentityV2
    code: FileAsset
    environment_spec: FileAsset
    inventory: list[FileAsset]

    @model_validator(mode="after")
    def approved_binding(self) -> Self:
        if self.job_id != self.inputs.job_id:
            raise ValueError("request job differs from reviewed inputs")
        if (self.review.job_id, self.review.source_sha256, self.review.status) != (
            self.job_id,
            self.inputs.source.source_sha256,
            "approved",
        ):
            raise ValueError("approved review does not match request source")
        for name in ("transcript", "segments", "translation", "reference"):
            if getattr(self.review, f"{name}_digest") != digest(getattr(self.inputs, name)):
                raise ValueError(f"review no longer matches {name}")
        ref = self.inputs.reference
        if (
            self.conditioning.backend != self.backend
            or self.conditioning.reference_sha256 != ref.audio.sha256
            or self.conditioning.reference_text != ref.transcript
            or self.conditioning.reference_language != ref.language
        ):
            raise ValueError("conditioning identity does not match backend or reference")
        if self.backend.environment_sha256 != self.environment_spec.sha256:
            raise ValueError("backend environment identity differs from specification")
        check_inventory(self.inventory, [ref.audio, self.code, self.environment_spec])
        return self


class ActualRuntimeV2(Contract):
    """Observed execution metadata. It must match the requested backend identity."""

    backend: BackendIdentity
    operating_system: Text
    runtime_version: Text
    code_sha256: Sha256
    environment_spec_sha256: Sha256


class WaveformSerializationV2(Contract):
    """Explicit initial PCM policy; conversion evidence is required if transformed."""

    format: Literal["pcm_s16le_wav"]
    mode: Literal["native_int16", "converted_from_float"]
    conversion_receipt: FileAsset | None

    @model_validator(mode="after")
    def conversion_evidence(self) -> Self:
        if (self.mode == "converted_from_float") != (self.conversion_receipt is not None):
            raise ValueError("float conversion requires a receipt; native PCM must not claim one")
        return self


class ResultV2(Contract):
    schema_version: Literal["2.0"]
    job_id: Identifier
    attempt_id: Identifier
    source_sha256: Sha256
    request_digest: Sha256
    status: Literal["complete", "partial", "failed"]
    segments: Annotated[list[SegmentResult], Field(min_length=1)]
    actual_runtime: ActualRuntimeV2
    serialization: WaveformSerializationV2
    dependency_freeze: FileAsset
    logs: FileAsset
    inventory: list[FileAsset]

    @model_validator(mode="after")
    def complete_and_inventoried(self) -> Self:
        unique_ids(self.segments, "result")
        statuses = [segment.status for segment in self.segments]
        if self.status == "complete" and any(status != "succeeded" for status in statuses):
            raise ValueError("complete result contains unfinished segments")
        if self.status == "partial" and all(status == "succeeded" for status in statuses):
            raise ValueError("all-success result must be marked complete")
        if self.status == "failed" and any(status != "failed" for status in statuses):
            raise ValueError("failed result must explain every failed segment")
        audio = [segment.audio for segment in self.segments if segment.audio is not None]
        if len({item.path for item in audio}) != len(audio):
            raise ValueError("each segment needs its own audio file")
        if any(item.sample_width_bytes != 2 for item in audio):
            raise ValueError("initial 2.0 policy requires 16-bit PCM WAV")
        required = [*audio, self.dependency_freeze, self.logs]
        if self.serialization.conversion_receipt is not None:
            required.append(self.serialization.conversion_receipt)
        check_inventory(self.inventory, required)
        return self


def validate_v2_result(
    request: RequestV2, result: ResultV2, *, require_complete: bool = True
) -> None:
    """Validate model identity and coverage; bundle bytes require separate validation."""
    request = RequestV2.model_validate_json(canonical_bytes(request))
    result = ResultV2.model_validate_json(canonical_bytes(result))
    if result.request_digest != digest(request):
        raise ValueError("result belongs to a different or changed request")
    if (result.job_id, result.attempt_id, result.source_sha256) != (
        request.job_id,
        request.attempt_id,
        request.inputs.source.source_sha256,
    ):
        raise ValueError("result job, attempt or source differs from request")
    if result.actual_runtime.backend != request.backend:
        raise ValueError("actual backend identity differs from request")
    if (
        result.actual_runtime.code_sha256 != request.code.sha256
        or result.actual_runtime.environment_spec_sha256 != request.environment_spec.sha256
    ):
        raise ValueError("actual runtime code or environment differs from request")
    if {segment.segment_id for segment in result.segments} != {
        segment.segment_id for segment in request.inputs.segments.segments
    }:
        raise ValueError("result segment coverage differs from request")
    if require_complete and result.status != "complete":
        raise ValueError("result is not complete")
