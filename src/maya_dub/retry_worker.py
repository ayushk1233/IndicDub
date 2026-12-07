"""Plan selective synthesis retries, validate mixed results, and seal retry evidence."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import model_serializer

from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import AudioAsset, Contract, FileAsset, Identifier, Sha256, digest
from maya_dub.qc_metrics import SpeakerVerifier
from maya_dub.readiness import REQUIRED_VERSIONS
from maya_dub.worker import Engine, QCPolicy, SegmentReceipt, conditioning_identity, run_segments


# Validate old audio before allowing passage reuse.
def plan_reuse(source_request_dir: Path, source_result_dir: Path, target_request_dir: Path) -> dict:
    """Classify verified existing segments against a separately approved request.

    Source result can be partial. A changed transcript, reference, runtime, source,
    language, or requested segment wording invalidates reuse. Timing changes may
    use the same audio, but still require a new placement and review.
    """
    source = validate_request_bundle(source_request_dir)
    target = validate_request_bundle(target_request_dir)
    result = validate_result_bundle(source, source_result_dir, require_complete=False)
    identity_matches = (
        source.job_id == target.job_id
        and source.source.source_sha256 == target.source.source_sha256
        and source.translation.target_language == target.translation.target_language
        and conditioning_identity(source) == conditioning_identity(target)
    )
    old_text = {item.segment_id: item for item in source.translation.translations}
    new_text = {item.segment_id: item for item in target.translation.translations}
    old_transcript = source.transcript.model_dump(mode="json")
    new_transcript = target.transcript.model_dump(mode="json")
    # Conservatively reject all reuse if source transcript changes: it may change
    # the interpretation of otherwise identical target text.
    identity_matches = identity_matches and old_transcript == new_transcript
    results = {item.segment_id: item for item in result.segments}
    entries = []
    for segment in target.segments.segments:
        existing = results.get(segment.segment_id)
        reason = None
        if not identity_matches:
            reason = "source, transcript, language, reference or runtime changed"
        elif old_text.get(segment.segment_id) != new_text[segment.segment_id]:
            reason = "translation changed or segment absent"
        elif existing is None or existing.status != "succeeded" or existing.audio is None:
            reason = "no verified successful source audio"
        entries.append(
            {
                "segment_id": segment.segment_id,
                "decision": "regenerate" if reason else "eligible_for_reviewed_reuse",
                "reason": reason,
                "source_audio": existing.audio.model_dump(mode="json") if reason is None else None,
            }
        )
    return {
        "record_type": "reuse_eligibility_plan",
        "source_request_digest": digest(source),
        "source_result_digest": digest(result),
        "target_request_digest": digest(target),
        "source_attempt_id": result.attempt_id,
        "segments": entries,
        "notes": [
            "Eligibility is not a new synthesis result; preserve the source provenance.",
            "Revalidate files at use and recheck timing, content and human review.",
            "Sampling state can differ across runs; reuse does not assert identical regeneration.",
        ],
    }


class RetrySelection(Contract):
    """Record which passages are regenerated and which may reuse audio."""

    record_type: Literal["maya_retry_selection"] = "maya_retry_selection"
    source_request_digest: Sha256
    source_result_digest: Sha256
    source_attempt_id: Identifier
    target_request_digest: Sha256
    selected_segments: list[Identifier]
    eligible_reuse_segments: list[Identifier]


def run_retry_segments(
    source_request_dir: Path,
    source_result_dir: Path,
    target_request_dir: Path,
    output_dir: Path,
    engine: Engine,
    *,
    qc_policy: QCPolicy | None = None,
    compact_texts: Mapping[str, str] | None = None,
    verifier: SpeakerVerifier | None = None,
) -> tuple[dict, list[SegmentReceipt]]:
    """Generate only segments that cannot reuse verified prior speech.

    The plan is recomputed against the actual request and result bytes before
    inference, rather than trusting an editable saved report. Output must be new.
    An interruption leaves completed receipts and audio in the attempt directory.
    A caller must explicitly construct a provenance-aware mixed result separately.
    """
    if any(
        output_dir.resolve().is_relative_to(root.resolve())
        for root in (source_request_dir, source_result_dir, target_request_dir)
    ):
        raise ValueError("retry output cannot modify an input bundle")
    plan = plan_reuse(source_request_dir, source_result_dir, target_request_dir)
    if plan["source_attempt_id"] == validate_request_bundle(target_request_dir).attempt_id:
        raise ValueError("selective retry requires a new target attempt ID")
    pending = {item["segment_id"] for item in plan["segments"] if item["decision"] == "regenerate"}
    if not pending:
        return plan, []
    selection = RetrySelection(
        source_request_digest=plan["source_request_digest"],
        source_result_digest=plan["source_result_digest"],
        source_attempt_id=plan["source_attempt_id"],
        target_request_digest=plan["target_request_digest"],
        selected_segments=sorted(pending),
        eligible_reuse_segments=sorted(
            item["segment_id"]
            for item in plan["segments"]
            if item["decision"] == "eligible_for_reviewed_reuse"
        ),
    )
    receipts = run_segments(
        target_request_dir,
        output_dir,
        engine,
        segment_ids=pending,
        expected_request_digest=plan["target_request_digest"],
        selection_evidence=selection,
        qc_policy=qc_policy,
        compact_texts=compact_texts,
        verifier=verifier,
    )
    return plan, receipts


# Seal and validate a provenance-preserving mixed-attempt audio package


class MixedSegment(Contract):
    segment_id: Identifier
    origin: Literal["source_result", "target_retry"]
    audio: AudioAsset


class MixedManifest(Contract):
    record_type: Literal["maya_mixed_attempt"] = "maya_mixed_attempt"
    schema_version: Literal["1.0"] = "1.0"
    source_request_digest: Sha256
    source_result_digest: Sha256
    target_request_digest: Sha256
    source_attempt_id: Identifier
    target_attempt_id: Identifier
    segments: list[MixedSegment]
    retry_qc_evidence: list[FileAsset] = []

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        result = handler(self)
        if not self.retry_qc_evidence:
            result.pop("retry_qc_evidence", None)
        return result


def _inspect(
    source_request: Path, source_result: Path, target_request: Path, retry: Path
) -> MixedManifest:
    plan = plan_reuse(source_request, source_result, target_request)
    old_request = validate_request_bundle(source_request)
    old_result = validate_result_bundle(old_request, source_result, require_complete=False)
    target = validate_request_bundle(target_request)
    if old_result.attempt_id == target.attempt_id:
        raise ValueError("mixed attempt requires a fresh target attempt")
    selected = sorted(x["segment_id"] for x in plan["segments"] if x["decision"] == "regenerate")
    reusable = sorted(
        x["segment_id"] for x in plan["segments"] if x["decision"] == "eligible_for_reviewed_reuse"
    )
    if not selected:
        raise ValueError("retry selection is empty")
    selection = read_record(contained_file(retry, "selection.json"), RetrySelection)
    expected = RetrySelection(
        source_request_digest=plan["source_request_digest"],
        source_result_digest=plan["source_result_digest"],
        source_attempt_id=plan["source_attempt_id"],
        target_request_digest=plan["target_request_digest"],
        selected_segments=selected,
        eligible_reuse_segments=reusable,
    )
    if selection != expected:
        raise ValueError("retry selection differs from verified eligibility")
    # An interrupted retry or unlisted extra file cannot be published as complete.
    expected_files = (
        {"selection.json"}
        | {f"receipts/{s}.json" for s in selected}
        | {f"generated/{s}.wav" for s in selected}
    )
    if any(not (retry / path).is_file() for path in expected_files):
        raise ValueError("retry files do not match complete selection")
    receipts = {
        sid: read_record(contained_file(retry, f"receipts/{sid}.json"), SegmentReceipt)
        for sid in selected
    }
    qc_present = [receipt.qc_report is not None for receipt in receipts.values()]
    if any(qc_present) and not all(qc_present):
        raise ValueError("retry must consistently include QC evidence for selected segments")
    qc_files: set[str] = set()
    if any(qc_present):
        qc_path = contained_file(retry, "qc_report.json")
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        if not isinstance(qc, dict) or qc.get("request_digest") != digest(target):
            raise ValueError("retry QC report targets a different request")
        rows = qc.get("segments")
        if not isinstance(rows, list) or len(rows) != len(selected):
            raise ValueError("retry QC report must cover selected segments")
        by_id = {row.get("segment_id"): row for row in rows if isinstance(row, dict)}
        if set(by_id) != set(selected) or len(by_id) != len(rows):
            raise ValueError("retry QC report segment identities differ")
        texts = {item.segment_id: item for item in target.translation.translations}
        for sid, receipt in receipts.items():
            row = by_id[sid]
            if row != receipt.qc_report:
                raise ValueError("retry QC report differs from segment receipt")
            for variant in ("primary", "compact"):
                attempts = row.get(f"{variant}_attempts")
                if not isinstance(attempts, list) or len(attempts) > 3:
                    raise ValueError("invalid retry QC attempts")
                for attempt in attempts:
                    number = attempt.get("attempt") if isinstance(attempt, dict) else None
                    if type(number) is not int or number not in (1, 2, 3):
                        raise ValueError("invalid retry QC attempt number")
                    qc_files.add(f"candidates/{sid}-{variant}-attempt{number}.wav")
            variant = row.get("selected_variant")
            text = texts[sid].text if variant == "primary" else texts[sid].compact_text
            if (
                variant not in ("primary", "compact")
                or text is None
                or row.get("selected_text") != text
                or row.get("selected_text_sha256")
                != hashlib.sha256(text.encode("utf-8")).hexdigest()
            ):
                raise ValueError("retry QC selected text differs from approved translation")
            chosen = row.get("selected_attempt")
            number = chosen.get("attempt") if isinstance(chosen, dict) else None
            chosen_path = f"candidates/{sid}-{variant}-attempt{number}.wav"
            if variant not in ("primary", "compact") or chosen_path not in qc_files:
                raise ValueError("retry QC selected candidate is missing")
            candidate = describe_audio(retry, chosen_path)
            if candidate.sha256 != receipt.audio.sha256:
                raise ValueError("retry QC selected candidate differs from generated audio")
        qc_files.add("qc_report.json")
        expected_files |= qc_files
    files = set()
    for path in retry.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink in retry")
        if path.is_file():
            files.add(path.relative_to(retry).as_posix())
    if files != expected_files:
        raise ValueError("retry files do not match complete selection")
    originals = {segment.segment_id: segment for segment in old_result.segments}
    segments = []
    for item in plan["segments"]:
        sid = item["segment_id"]
        if sid in reusable:
            audio = originals[sid].audio
            if audio is None:
                raise ValueError("reused audio missing")
            segments.append(MixedSegment(segment_id=sid, origin="source_result", audio=audio))
        else:
            receipt = receipts[sid]
            if (
                receipt.segment_id != sid
                or receipt.request_digest != digest(target)
                or receipt.conditioning_identity != conditioning_identity(target)
                or receipt.audio.path != f"generated/{sid}.wav"
                or describe_audio(retry, receipt.audio.path) != receipt.audio
            ):
                raise ValueError("retry receipt or audio identity mismatch")
            segments.append(
                MixedSegment(segment_id=sid, origin="target_retry", audio=receipt.audio)
            )
    return MixedManifest(
        source_request_digest=digest(old_request),
        source_result_digest=digest(old_result),
        target_request_digest=digest(target),
        source_attempt_id=old_result.attempt_id,
        target_attempt_id=target.attempt_id,
        segments=segments,
        retry_qc_evidence=[describe_file(retry, path) for path in sorted(qc_files)],
    )


def validate_mixed_result(root: Path) -> MixedManifest:
    root = root.resolve(strict=True)
    if {p.name for p in root.iterdir()} != {
        "manifest.json",
        "source_request",
        "source_result",
        "target_request",
        "retry",
    }:
        raise ValueError("unexpected mixed package contents")
    for name in ("source_request", "source_result", "target_request", "retry"):
        if (root / name).is_symlink() or not (root / name).is_dir():
            raise ValueError("mixed package inputs must be real directories")
    manifest = read_record(contained_file(root, "manifest.json"), MixedManifest)
    actual = _inspect(
        root / "source_request", root / "source_result", root / "target_request", root / "retry"
    )
    if manifest != actual:
        raise ValueError("mixed manifest does not match verified inputs")
    return manifest


def seal_mixed_result(
    source_request: Path, source_result: Path, target_request: Path, retry: Path, destination: Path
) -> MixedManifest:
    """Copy original provenance into a new package; do not manufacture v1 receipts."""
    roots = (source_request, source_result, target_request, retry)
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("destination cannot be inside an input")
    _inspect(*roots)
    destination.mkdir(parents=False, exist_ok=False)
    for root, name in zip(
        roots, ("source_request", "source_result", "target_request", "retry"), strict=True
    ):
        shutil.copytree(root, destination / name, symlinks=True)
    manifest = _inspect(
        *(
            destination / name
            for name in ("source_request", "source_result", "target_request", "retry")
        )
    )
    write_record_new(destination / "manifest.json", manifest)
    return validate_mixed_result(destination)


# Preserve retry runtime claims alongside a verified mixed-attempt package


class RetryEvidenceManifest(Contract):
    record_type: Literal["maya_retry_runtime_evidence"] = "maya_retry_runtime_evidence"
    schema_version: Literal["1.0"] = "1.0"
    mixed_manifest_digest: Sha256
    target_request_digest: Sha256
    files: list[FileAsset]
    independently_attested: Literal[False] = False


def _read_json(root: Path, name: str) -> dict:
    path = contained_file(root, name)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("runtime evidence exceeds size limit")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key in runtime evidence")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    value = json.loads(path.read_text(), object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError("runtime evidence must be a JSON object")
    return value


def _check(mixed_root: Path, evidence_root: Path) -> RetryEvidenceManifest:
    mixed = validate_mixed_result(mixed_root)
    request_root = mixed_root / "target_request"
    request = validate_request_bundle(request_root)
    candidate = _read_json(request_root, request.runtime.environment_spec.path)
    loaded = _read_json(evidence_root, "loaded_runtime.json")
    runtime = _read_json(evidence_root, "runtime_evidence.json")
    for record in (loaded, runtime):
        if record.get("request_digest") != digest(request):
            raise ValueError("runtime evidence request digest differs")
        if record.get("engine_revision") != request.runtime.engine_revision:
            raise ValueError("runtime engine revision differs")
        if record.get("components") != candidate.get("components"):
            raise ValueError("runtime components differ from request")
    if loaded.get("phase") != "loaded_not_generated":
        raise ValueError("unexpected loaded runtime phase")
    for key in ("versions", "engine_config", "preflight_seconds", "load_warmup_seconds"):
        if loaded.get(key) != runtime.get(key):
            raise ValueError(f"runtime evidence disagrees on {key}")
    if runtime.get("versions") != REQUIRED_VERSIONS:
        raise ValueError("runtime package versions differ")
    patch = _read_json(request_root, candidate["profile"]["patch_manifest"])
    if runtime.get("installed_engine_sha256") != patch.get("after_sha256"):
        raise ValueError("runtime engine hash differs from patch")
    for key, value in candidate["profile"]["engine_config"].items():
        if runtime.get("engine_config", {}).get(key) != value:
            raise ValueError("runtime engine configuration differs")
    precision = runtime.get("component_precision")
    expected_precision = {
        "backbone": "torch.float16",
        "depth": "torch.float16",
        "codec": "torch.float32",
        "speaker": "torch.float32",
    }
    if precision != expected_precision or loaded.get("component_precision") != {
        k: v for k, v in expected_precision.items() if k != "speaker"
    }:
        raise ValueError("runtime precision differs")
    device = runtime.get("device")
    if not isinstance(device, dict) or loaded.get("device_name") != device.get("name"):
        raise ValueError("runtime device records differ")
    if (
        device.get("capability") != candidate["profile"]["required_compute_capability"]
        or not isinstance(device.get("memory_bytes"), int)
        or device["memory_bytes"] < candidate["profile"]["minimum_memory_bytes"]
    ):
        raise ValueError("runtime device capability differs")
    expected_ids = {s.segment_id for s in mixed.segments if s.origin == "target_retry"}
    timings = runtime.get("segment_generation_seconds")
    if not isinstance(timings, dict) or set(timings) != expected_ids:
        raise ValueError("runtime timings do not cover retry selection")
    for sid, seconds in timings.items():
        receipt = read_record(
            contained_file(mixed_root / "retry", f"receipts/{sid}.json"), SegmentReceipt
        )
        if (
            not isinstance(seconds, (int, float))
            or isinstance(seconds, bool)
            or not math.isfinite(seconds)
            or seconds < 0
            or seconds != receipt.generation_seconds
        ):
            raise ValueError("runtime timing differs from segment receipt")
    files = [
        describe_file(evidence_root, name)
        for name in (
            "loaded_runtime.json",
            "runtime_evidence.json",
            "dependencies.txt",
            "worker.log",
        )
    ]
    return RetryEvidenceManifest(
        mixed_manifest_digest=digest(mixed), target_request_digest=digest(request), files=files
    )


def seal_retry_runtime_evidence(
    mixed_root: Path, evidence_root: Path, destination: Path
) -> RetryEvidenceManifest:
    """Copy and bind worker-produced runtime evidence, without claiming attestation."""
    if any(
        destination.resolve().is_relative_to(root.resolve()) for root in (mixed_root, evidence_root)
    ):
        raise ValueError("destination cannot be inside inputs")
    manifest = _check(mixed_root, evidence_root)
    destination.mkdir(parents=False, exist_ok=False)
    for asset in manifest.files:
        with (
            contained_file(evidence_root, asset.path).open("rb") as src,
            (destination / asset.path).open("xb") as dst,
        ):
            shutil.copyfileobj(src, dst)
    if _check(mixed_root, destination) != manifest:
        raise ValueError("runtime evidence changed during copying")
    write_record_new(destination / "manifest.json", manifest)
    return validate_retry_runtime_evidence(mixed_root, destination)


def validate_retry_runtime_evidence(mixed_root: Path, evidence_root: Path) -> RetryEvidenceManifest:
    if {p.name for p in evidence_root.iterdir()} != {
        "manifest.json",
        "loaded_runtime.json",
        "runtime_evidence.json",
        "dependencies.txt",
        "worker.log",
    }:
        raise ValueError("unexpected runtime evidence package contents")
    expected = read_record(contained_file(evidence_root, "manifest.json"), RetryEvidenceManifest)
    if _check(mixed_root, evidence_root) != expected:
        raise ValueError("runtime evidence package differs from manifest")
    return expected
