"""Offline file validation for draft backend-aware 2.0 bundles.

Validation proves bundle integrity and recorded identity consistency. It does not
load model assets or independently establish that the recorded runtime was used.
Version 1 readers remain unchanged.
"""

from pathlib import Path

from maya_dub.backend_identity import RequestV2, ResultV2, validate_v2_result
from maya_dub.bundles.io import (
    _validate_inventory,
    contained_file,
    describe_audio,
    read_record,
)


def _bundle_root(root: Path) -> Path:
    if root.is_symlink():
        raise ValueError("bundle root must not be a symlink")
    resolved = root.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError("bundle root must be a directory")
    return resolved


def validate_v2_request_bundle(root: Path) -> RequestV2:
    """Read a 2.0 request and verify every inventoried file and reference WAV."""
    root = _bundle_root(root)
    request = read_record(contained_file(root, "request.json"), RequestV2)
    _validate_inventory(root, request.inventory, "request.json")
    audio = request.inputs.reference.audio
    if describe_audio(root, audio.path) != audio:
        raise ValueError("reference WAV metadata differs from request")
    return request


def validate_v2_result_bundle(
    request_root: Path, root: Path, *, require_complete: bool = True
) -> ResultV2:
    """Validate both bundles, request binding, and generated PCM WAV bytes."""
    request = validate_v2_request_bundle(request_root)
    root = _bundle_root(root)
    result = read_record(contained_file(root, "result.json"), ResultV2)
    validate_v2_result(request, result, require_complete=require_complete)
    _validate_inventory(root, result.inventory, "result.json")
    for segment in result.segments:
        if segment.audio is not None and describe_audio(root, segment.audio.path) != segment.audio:
            raise ValueError(f"generated WAV metadata differs: {segment.segment_id}")
    return result
