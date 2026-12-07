"""Checksums and strict readers; inventories cover every payload file."""

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from maya_dub.contracts import (
    AudioAsset,
    FileAsset,
    SynthesisRequest,
    SynthesisResult,
    canonical_bytes,
    safe_relative_path,
    validate_result,
)

Record = TypeVar("Record", bound=BaseModel)
CHUNK_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_record(path: Path, model: type[Record]) -> Record:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"record must be a regular, non-symlink file: {path}")
    if path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds size limit")
    data = path.read_bytes()
    json.loads(data, object_pairs_hook=_unique_keys)
    return model.model_validate_json(data)


def write_record_new(path: Path, record: BaseModel) -> None:
    """Publish a complete record atomically; never replace an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(canonical_bytes(record) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def contained_file(root: Path, relative: str) -> Path:
    safe_relative_path(relative)
    root = root.resolve(strict=True)
    target = root
    for part in relative.split("/"):
        target = target / part
        if target.is_symlink():
            raise ValueError(f"symlink is forbidden in bundle: {relative}")
    if not target.is_file() or not target.resolve().is_relative_to(root):
        raise ValueError(f"missing/nonregular bundle file: {relative}")
    return target


def describe_file(root: Path, relative: str) -> FileAsset:
    path = contained_file(root, relative)
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            hasher.update(chunk)
            size += len(chunk)
    return FileAsset(path=relative, sha256=hasher.hexdigest(), size_bytes=size)


def describe_audio(root: Path, relative: str) -> AudioAsset:
    """Accept lossless integer PCM WAV only; reject empty, truncated or silent audio."""
    asset = describe_file(root, relative)
    path = contained_file(root, relative)
    rate, channels, width, frames = _read_pcm(path, asset.size_bytes)
    return AudioAsset(
        **asset.model_dump(),
        format="wav",
        sample_rate=rate,
        channels=channels,
        sample_width_bytes=width,
        sample_count=frames,
        duration_seconds=frames / rate,
    )


def _read_pcm(path: Path, size_bytes: int) -> tuple[int, int, int, int]:
    """Read ordinary/extensible integer PCM RIFF without Python 3.11 wave's fmt limitation."""
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("invalid PCM WAV RIFF header")
        riff_end = struct.unpack_from("<I", header, 4)[0] + 8
        if riff_end != size_bytes:
            raise ValueError("truncated WAV or data outside RIFF container")
        parameters, data_region = None, None
        while handle.tell() < riff_end:
            chunk = handle.read(8)
            if len(chunk) != 8:
                raise ValueError("truncated WAV chunk header")
            kind, length = struct.unpack("<4sI", chunk)
            offset = handle.tell()
            end = offset + length + length % 2
            if end > riff_end:
                raise ValueError("truncated WAV chunk/sample data")
            if kind == b"fmt ":
                if parameters is not None or not 16 <= length <= 4096:
                    raise ValueError("invalid or duplicate WAV format chunk")
                fmt = handle.read(length)
                tag, channels, rate, byte_rate, alignment, bits = struct.unpack_from("<HHIIHH", fmt)
                if tag == 65534:
                    pcm_guid = bytes.fromhex("0100000000001000800000aa00389b71")
                    if (
                        length < 40
                        or struct.unpack_from("<H", fmt, 16)[0] < 22
                        or fmt[24:40] != pcm_guid
                    ):
                        raise ValueError("unsupported extensible WAV subtype; integer PCM required")
                    valid_bits = struct.unpack_from("<H", fmt, 18)[0]
                    if valid_bits != bits:
                        raise ValueError("extensible WAV valid/container bit widths must match")
                elif tag != 1:
                    raise ValueError("audio must be 16/24/32-bit integer PCM WAV")
                if bits not in (16, 24, 32):
                    raise ValueError("unsupported PCM bit width")
                if not 0 < rate <= 384000 or not 1 <= channels <= 2:
                    raise ValueError("unsupported WAV sample rate or channel count")
                width = bits // 8
                if alignment != channels * width or byte_rate != rate * alignment:
                    raise ValueError("inconsistent PCM byte rate/frame alignment")
                parameters = rate, channels, width, alignment
            elif kind == b"data":
                if parameters is None or data_region is not None:
                    raise ValueError("missing WAV format or duplicate WAV data chunk")
                data_region = offset, length
            handle.seek(end)
        if parameters is None or data_region is None:
            raise ValueError("missing WAV format/sample data")
        rate, channels, width, alignment = parameters
        offset, length = data_region
        if length == 0 or length % alignment:
            raise ValueError("empty WAV or incomplete PCM frame")
        handle.seek(offset)
        remaining, nonzero = length, False
        while remaining:
            chunk = handle.read(min(remaining, CHUNK_BYTES))
            if not chunk:
                raise ValueError("truncated WAV sample data")
            nonzero = nonzero or any(chunk)
            remaining -= len(chunk)
        if not nonzero:
            raise ValueError("silent generation/reference audio")
        return rate, channels, width, length // alignment


def _validate_inventory(root: Path, inventory: list[FileAsset], manifest_name: str) -> None:
    expected = {asset.path for asset in inventory}
    if manifest_name in expected:
        raise ValueError("manifest cannot inventory itself")
    actual = set()
    for parent, directories, files in os.walk(root, followlinks=False):
        for name in [*directories, *files]:
            path = Path(parent) / name
            if path.is_symlink():
                raise ValueError("symlink is forbidden in bundle")
        actual.update((Path(parent) / name).relative_to(root).as_posix() for name in files)
    if actual != expected | {manifest_name}:
        raise ValueError("missing or unlisted bundle files")
    for asset in inventory:
        if describe_file(root, asset.path) != asset:
            raise ValueError(f"checksum/size mismatch: {asset.path}")


def validate_request_bundle(root: Path) -> SynthesisRequest:
    root = root.resolve(strict=True)
    request = read_record(contained_file(root, "request.json"), SynthesisRequest)
    _validate_inventory(root, request.inventory, "request.json")
    if describe_audio(root, request.reference.audio.path) != request.reference.audio:
        raise ValueError("reference WAV metadata differs from request")
    return request


def validate_result_bundle(
    request: SynthesisRequest, root: Path, *, require_complete: bool = True
) -> SynthesisResult:
    root = root.resolve(strict=True)
    result = read_record(contained_file(root, "result.json"), SynthesisResult)
    validate_result(request, result, require_complete=require_complete)
    _validate_inventory(root, result.inventory, "result.json")
    for segment in result.segments:
        if segment.audio is not None and describe_audio(root, segment.audio.path) != segment.audio:
            raise ValueError(f"generated WAV metadata differs: {segment.segment_id}")
    return result
