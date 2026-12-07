"""Seal a completed worker attempt as a new version 1.0 result bundle."""

import shutil
from pathlib import Path

from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import (
    FileAsset,
    RuntimeReceipt,
    SegmentResult,
    SynthesisResult,
    canonical_bytes,
    digest,
)
from maya_dub.worker import SegmentReceipt, conditioning_identity


def _copy(source: Path, root: Path, relative: str) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"missing or unsafe evidence file: {source}")
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def seal_complete_result(
    request_dir: Path,
    attempt_dir: Path,
    destination: Path,
    *,
    actual_runtime: RuntimeReceipt,
    dependency_freeze: Path,
    logs: Path,
    evidence_files: dict[str, Path] | None = None,
) -> SynthesisResult:
    """Copy and revalidate every output before publishing a complete result.

    Runtime evidence is supplied by the caller; matching metadata is not an
    attestation that the named software or model was actually loaded.
    """
    request = validate_request_bundle(request_dir)
    if canonical_bytes(actual_runtime) != canonical_bytes(
        RuntimeReceipt.from_spec(request.runtime)
    ):
        raise ValueError("actual runtime differs from request")
    expected_ids = [segment.segment_id for segment in request.segments.segments]
    expected_receipts = {f"{segment_id}.json" for segment_id in expected_ids}
    receipts_dir = attempt_dir / "receipts"
    if receipts_dir.is_symlink() or not receipts_dir.is_dir():
        raise ValueError("missing or unsafe receipt directory")
    if {path.name for path in receipts_dir.iterdir()} != expected_receipts:
        raise ValueError("receipt set differs from requested segments")
    destination.mkdir(parents=False, exist_ok=False)
    segments = []
    recovery = []
    inventory = []
    for segment_id in expected_ids:
        relative_receipt = f"receipts/{segment_id}.json"
        receipt_path = contained_file(attempt_dir, relative_receipt)
        receipt = read_record(receipt_path, SegmentReceipt)
        if (
            receipt.segment_id != segment_id
            or receipt.request_digest != digest(request)
            or receipt.conditioning_identity != conditioning_identity(request)
            or receipt.audio.path != f"generated/{segment_id}.wav"
        ):
            raise ValueError("segment receipt identity differs from request")
        if describe_audio(attempt_dir, receipt.audio.path) != receipt.audio:
            raise ValueError("segment audio differs from receipt")
        _copy(contained_file(attempt_dir, receipt.audio.path), destination, receipt.audio.path)
        if describe_audio(destination, receipt.audio.path) != receipt.audio:
            raise ValueError("copied audio differs from receipt")
        _copy(receipt_path, destination, relative_receipt)
        recovery.append(describe_file(destination, relative_receipt))
        inventory.extend(
            [
                FileAsset.model_validate(
                    receipt.audio.model_dump(include=FileAsset.model_fields.keys())
                ),
                recovery[-1],
            ]
        )
        segments.append(
            SegmentResult(segment_id=segment_id, status="succeeded", audio=receipt.audio)
        )
    _copy(dependency_freeze, destination, "dependencies.txt")
    _copy(logs, destination, "worker.log")
    for name, source in (evidence_files or {}).items():
        if not name.isidentifier() or not name.isascii():
            raise ValueError("evidence names must be ASCII identifiers")
        relative = f"evidence/{name}.json"
        _copy(source, destination, relative)
        asset = describe_file(destination, relative)
        recovery.append(asset)
        inventory.append(asset)
    freeze = describe_file(destination, "dependencies.txt")
    log_asset = describe_file(destination, "worker.log")
    result = SynthesisResult(
        schema_version="1.0",
        job_id=request.job_id,
        source_sha256=request.source.source_sha256,
        attempt_id=request.attempt_id,
        request_digest=digest(request),
        status="complete",
        segments=segments,
        actual_runtime=actual_runtime,
        dependency_freeze=freeze,
        logs=log_asset,
        patch_receipts=[],
        recovery_receipts=recovery,
        inventory=[*inventory, freeze, log_asset],
    )
    write_record_new(destination / "result.json", result)
    validate_result_bundle(request, destination)
    return result
