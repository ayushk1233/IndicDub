"""Explicitly gated single-seat T4 synthesis worker; run only after user approval.

Requires a separately provisioned runtime and verified model components. This does
not install dependencies, download assets, upload files, or start notebooks.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from maya_dub.bundles.io import contained_file
from maya_dub.contracts import RuntimeReceipt, digest, safe_relative_path
from maya_dub.ecapa_calibration import load_floor_table
from maya_dub.maya_adapter import MayaStreamAdapter
from maya_dub.readiness import REQUIRED_VERSIONS, verify_component
from maya_dub.retry_worker import plan_reuse, run_retry_segments
from maya_dub.runtime_check import validate_cuda_request
from maya_dub.speaker_verifier import LocalSpeakerVerifier
from maya_dub.worker import QCPolicy, run_segments, validate_compact_texts
from maya_dub.worker_result import seal_complete_result


def check_gate(request_digest: str, execute: bool, acknowledged: str | None) -> None:
    if not execute or acknowledged != request_digest:
        raise ValueError("execution blocked: --execute and matching --request-digest required")


def _load_calibrated_floors(path: Path | None, qc_retry: bool) -> dict[str, float] | None:
    """Load a direction floor table, but only as part of an explicit QC retry."""
    if path is None:
        return None
    if not qc_retry:
        raise ValueError("--ecapa-floor-table requires --qc-retry")
    return load_floor_table(path)


def verify_installed_wheel(bundle: Path, code_path: str) -> None:
    """Compare installed Python package sources with the request's exact wheel."""
    import maya_dub

    root = Path(maya_dub.__file__).resolve().parent
    with zipfile.ZipFile(contained_file(bundle, code_path)) as wheel:
        members = [x for x in wheel.namelist() if x.startswith("maya_dub/") and x.endswith(".py")]
        if not members or len(members) != len(set(members)):
            raise ValueError("invalid application wheel members")
        for member in members:
            relative = safe_relative_path(member.removeprefix("maya_dub/"))
            target = root / relative
            if (
                not target.is_file()
                or target.is_symlink()
                or target.read_bytes() != wheel.read(member)
            ):
                raise ValueError(f"installed application differs from sealed wheel: {relative}")


def verify_installed_maya(archive_path: Path, candidate: dict, manifest: dict) -> int:
    """Verify installed upstream source against the pinned archive plus exact patch."""
    if archive_path.is_symlink() or not archive_path.is_file():
        raise ValueError("missing or unsafe upstream source archive")
    source = archive_path.read_bytes()
    if (
        len(source) != candidate["engine"]["archive_size_bytes"]
        or hashlib.sha256(source).hexdigest() != candidate["engine"]["archive_sha256"]
    ):
        raise ValueError("upstream source archive differs from candidate")
    distribution = importlib.metadata.distribution("maya3")
    roots = {"maya3", "tts", "serve", "scripts", "configs"}
    prefix = "maya2-native-" + candidate["engine"]["revision"] + "/"
    checked = set()
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        for entry in distribution.files or []:
            relative = str(entry)
            parts = relative.split("/")
            if parts[0] not in roots or not relative.endswith((".py", ".json", ".yaml")):
                continue
            if any(part in ("", ".", "..") for part in parts):
                raise ValueError("unsafe installed upstream source path")
            if prefix + relative not in names:
                raise ValueError(f"installed upstream source missing from archive: {relative}")
            path = Path(distribution.locate_file(entry))
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"missing installed upstream source: {relative}")
            data = path.read_bytes()
            if relative == manifest["path"]:
                if hashlib.sha256(data).hexdigest() != manifest["after_sha256"]:
                    raise ValueError("installed patched engine differs")
            elif data != archive.read(prefix + relative):
                raise ValueError(f"installed upstream source differs: {relative}")
            checked.add(relative)
    required = {
        "maya3/engine.py",
        "maya3/api.py",
        "tts/model/load_s3.py",
        "serve/fast_backbone.py",
        "scripts/s2_serve_controls.py",
        "configs/s3_fresh_v1.yaml",
        "configs/text_frames_prior.json",
    }
    if not required.issubset(checked):
        raise ValueError("installed upstream distribution missing required source files")
    for root in roots:
        directory = Path(distribution.locate_file(root))
        if directory.exists():
            for path in directory.rglob("*.py"):
                relative = path.relative_to(directory.parent).as_posix()
                if path.is_symlink() or relative not in checked:
                    raise ValueError(f"untracked installed upstream Python file: {relative}")
    return len(checked)


def verify_provisioning(bundle: Path, runtime: Path, candidate: dict) -> dict:
    """Rehash all model files; a prior receipt alone is never a cache hit."""
    provisioned = json.loads((runtime / "provisioned.json").read_text())
    if provisioned.get("engine_revision") != candidate["engine"]["revision"]:
        raise ValueError("provisioned engine revision differs")
    manifest = json.loads(
        contained_file(bundle, candidate["profile"]["patch_manifest"]).read_text()
    )
    expected_patch = {
        key: manifest[key]
        for key in (
            "engine_revision",
            "path",
            "before_sha256",
            "after_sha256",
            "diff_sha256",
            "status",
        )
    }
    if provisioned.get("patch") != expected_patch:
        raise ValueError("provisioned patch identity differs")
    components = provisioned.get("components", [])
    by_repo = {item["repo_id"]: item for item in components}
    expected = {item["repo_id"] for item in candidate["components"]}
    if len(components) != len(expected) or set(by_repo) != expected:
        raise ValueError("provisioned component set differs")
    for component in candidate["components"]:
        item = by_repo[component["repo_id"]]
        if item["revision"] != component["revision"]:
            raise ValueError("component revision differs")
        if item.get("verified_assets") != component["files"]:
            raise ValueError("provisioned component inventory differs")
        verify_component(Path(item["path"]), component)
    return by_repo


def execute(
    bundle: Path,
    runtime: Path,
    output: Path,
    *,
    engine_archive: Path,
    acknowledgement: str | None,
    approved: bool,
    retry_source_request: Path | None = None,
    retry_source_result: Path | None = None,
    dump_raw_tts: bool = False,
    qc_retry: bool = False,
    compact_texts_path: Path | None = None,
    ref_text_trusted: bool = True,
    speaker_floor: float | None = None,
    calibrated_floors: Mapping[str, float] | None = None,
    speaker_similarity_mode: Literal["skip", "observe", "enforce"] = "skip",
) -> None:
    request = validate_cuda_request(bundle)
    check_gate(digest(request), approved, acknowledgement)
    if calibrated_floors is not None and not qc_retry:
        raise ValueError("calibrated speaker floors require --qc-retry")
    if speaker_similarity_mode not in ("skip", "observe", "enforce"):
        raise ValueError("invalid speaker similarity mode")
    if speaker_similarity_mode != "enforce" and (
        speaker_floor is not None or calibrated_floors is not None
    ):
        raise ValueError("speaker floors require --speaker-similarity-mode enforce")
    if speaker_similarity_mode != "skip" and not qc_retry:
        raise ValueError("speaker similarity mode requires --qc-retry")
    if dump_raw_tts and (retry_source_request is not None or retry_source_result is not None):
        raise ValueError("raw TTS diagnostics are not supported for selective retry")
    compact_texts: dict[str, str] | None = None
    if compact_texts_path is not None:
        raw_compact = json.loads(compact_texts_path.read_text())
        if not isinstance(raw_compact, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in raw_compact.items()
        ):
            raise ValueError(
                "compact_texts_path must contain a JSON object mapping segment_id->text"
            )
        compact_texts = raw_compact
        validate_compact_texts(request, compact_texts)
    protected_roots = [bundle]
    if retry_source_request is not None:
        protected_roots.append(retry_source_request)
    if retry_source_result is not None:
        protected_roots.append(retry_source_result)
    if any(output.resolve().is_relative_to(root.resolve()) for root in protected_roots):
        raise ValueError("worker output cannot modify an input bundle")
    if (retry_source_request is None) != (retry_source_result is None):
        raise ValueError("selective retry requires both source request and source result")
    if retry_source_request is not None and retry_source_result is not None:
        plan = plan_reuse(retry_source_request, retry_source_result, bundle)
        if plan["source_attempt_id"] == request.attempt_id:
            raise ValueError("selective retry requires a new attempt")
        if not any(row["decision"] == "regenerate" for row in plan["segments"]):
            raise ValueError("selective retry has no passages to generate")
    if (
        platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or sys.version_info[:2] != (3, 11)
    ):
        raise ValueError("CUDA worker requires dedicated Linux x86_64 Python 3.11")
    output.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    log = output / "worker.log"
    log.write_text("Starting verified single-seat CUDA attempt.\n")
    tts = None
    engine = None
    try:
        candidate = json.loads(contained_file(bundle, "runtime/candidate.json").read_text())
        verify_installed_wheel(bundle, request.runtime.code.path)
        versions = {name: importlib.metadata.version(name) for name in REQUIRED_VERSIONS}
        if versions != REQUIRED_VERSIONS:
            raise ValueError(f"dependency versions differ: {versions}")
        for command in (
            [sys.executable, "-m", "pip", "check"],
            [sys.executable, "-m", "pip", "freeze", "--all"],
        ):
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            if command[-2:] == ["freeze", "--all"]:
                (output / "dependencies.txt").write_text(result.stdout)
        by_repo = verify_provisioning(bundle, runtime, candidate)
        manifest = json.loads(
            contained_file(bundle, candidate["profile"]["patch_manifest"]).read_text()
        )
        source_files_checked = verify_installed_maya(engine_archive, candidate, manifest)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import maya3.engine
        import torch
        from maya3.api import Maya3TTS

        manifest = json.loads(
            contained_file(bundle, candidate["profile"]["patch_manifest"]).read_text()
        )
        engine_hash = hashlib.sha256(Path(maya3.engine.__file__).read_bytes()).hexdigest()
        if engine_hash != manifest["after_sha256"]:
            raise ValueError("installed Maya engine differs from pinned patch")
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; no fallback")
        props = torch.cuda.get_device_properties(0)
        capability = list(torch.cuda.get_device_capability(0))
        if (
            capability != candidate["profile"]["required_compute_capability"]
            or props.total_memory < candidate["profile"]["minimum_memory_bytes"]
            or torch.version.cuda != "12.8"
        ):
            raise ValueError("device or CUDA build differs from reviewed profile")
        release = Path(by_repo["maya-research/maya2-native"]["path"])
        config = maya3.engine.EngineConfig(**candidate["profile"]["engine_config"])
        torch.cuda.reset_peak_memory_stats()
        before_load = time.perf_counter()
        engine = maya3.engine.Engine(
            str(release),
            str(release / "backbone"),
            by_repo["kyutai/mimi"]["path"],
            config,
            device="cuda:0",
            model_config=str(release / "maya3_config.json"),
        )
        tts = Maya3TTS(engine, ecapa_dir=by_repo["speechbrain/spkrec-ecapa-voxceleb"]["path"])
        torch.cuda.synchronize()
        loaded = time.perf_counter()
        precisions = {
            "backbone": str(next(engine.model.backbone.parameters()).dtype),
            "depth": str(next(engine.depth.depth.parameters()).dtype),
            "codec": str(next(engine.mimi.parameters()).dtype),
        }
        if precisions != {
            "backbone": "torch.float16",
            "depth": "torch.float16",
            "codec": "torch.float32",
        }:
            raise ValueError(f"actual precision differs: {precisions}")

        class CheckedAdapter(MayaStreamAdapter):
            reference_seconds = 0.0

            def register_reference(self, audio, text, language):
                start = time.perf_counter()
                super().register_reference(audio, text, language)
                torch.cuda.synchronize()
                self.reference_seconds = time.perf_counter() - start
                if str(next(self.tts._ecapa.emb.parameters()).dtype) != "torch.float32":
                    raise ValueError("speaker precision differs")

            def register_voice(self, speaker_id, audio, text, language, **kwargs):
                start = time.perf_counter()
                handle = super().register_voice(speaker_id, audio, text, language, **kwargs)
                torch.cuda.synchronize()
                self.reference_seconds += time.perf_counter() - start
                if str(next(self.tts._ecapa.emb.parameters()).dtype) != "torch.float32":
                    raise ValueError("speaker precision differs")
                return handle

            def generate(self, text, language, destination):
                torch.cuda.synchronize()
                info = super().generate(text, language, destination)
                torch.cuda.synchronize()
                return info

            def generate_for_voice(self, speaker_id, text, language, destination, **kwargs):
                torch.cuda.synchronize()
                info = super().generate_for_voice(speaker_id, text, language, destination, **kwargs)
                torch.cuda.synchronize()
                return info

        (output / "loaded_runtime.json").write_text(
            json.dumps(
                {
                    "request_digest": digest(request),
                    "phase": "loaded_not_generated",
                    "engine_revision": candidate["engine"]["revision"],
                    "versions": versions,
                    "component_precision": precisions,
                    "device_name": props.name,
                    "engine_config": dataclasses.asdict(config),
                    "components": candidate["components"],
                    "preflight_seconds": before_load - started,
                    "load_warmup_seconds": loaded - before_load,
                },
                indent=2,
                allow_nan=False,
            )
        )
        adapter = CheckedAdapter(
            tts,
            RuntimeReceipt.from_spec(request.runtime),
            allow_spk_fallback=qc_retry,
            allow_sampling_override=qc_retry,
        )
        verifier = None
        if (dump_raw_tts or (qc_retry and speaker_similarity_mode != "skip")) and (
            "speechbrain/spkrec-ecapa-voxceleb" in by_repo
        ):
            ecapa_dir = Path(by_repo["speechbrain/spkrec-ecapa-voxceleb"]["path"])
            if (ecapa_dir / "hyperparams.yaml").is_file() and (
                ecapa_dir / "embedding_model.ckpt"
            ).is_file():
                verifier = LocalSpeakerVerifier.from_speechbrain_ecapa(ecapa_dir)
        qc_policy = (
            QCPolicy(
                enabled=True,
                speaker_similarity_mode=speaker_similarity_mode,
                ref_text_trusted=ref_text_trusted,
                speaker_floor=speaker_floor,
                calibrated_floors=calibrated_floors,
                allow_spk_fallback=True,
            )
            if qc_retry
            else None
        )
        if retry_source_request is not None and retry_source_result is not None:
            _, receipts = run_retry_segments(
                retry_source_request,
                retry_source_result,
                bundle,
                output / "segments",
                adapter,
                qc_policy=qc_policy,
                compact_texts=compact_texts,
                verifier=verifier,
            )
        else:
            receipts = run_segments(
                bundle,
                output / "segments",
                adapter,
                dump_raw_tts=dump_raw_tts,
                qc_policy=qc_policy,
                compact_texts=compact_texts,
                verifier=verifier,
            )
        torch.cuda.synchronize()
        finished = time.perf_counter()
        evidence = {
            "request_digest": digest(request),
            "engine_revision": candidate["engine"]["revision"],
            "installed_engine_sha256": engine_hash,
            "installed_upstream_files_checked": source_files_checked,
            "components": candidate["components"],
            "versions": versions,
            "device": {
                "name": props.name,
                "memory_bytes": props.total_memory,
                "capability": capability,
                "cuda": torch.version.cuda,
            },
            "component_precision": {**precisions, "speaker": "torch.float32"},
            "engine_config": dataclasses.asdict(config),
            "preflight_seconds": before_load - started,
            "load_warmup_seconds": loaded - before_load,
            "reference_seconds": adapter.reference_seconds,
            "segment_generation_seconds": {r.segment_id: r.generation_seconds for r in receipts},
            "attempt_seconds_before_sealing": finished - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        (output / "runtime_evidence.json").write_text(
            json.dumps(evidence, indent=2, allow_nan=False)
        )
        with log.open("a") as handle:
            handle.write("Selected synthesis segments completed.\n")
        closing = tts
        tts = None
        engine = None
        closing.close()
        if retry_source_request is not None:
            with log.open("a") as handle:
                handle.write("Selective retry complete; mixed-result sealing is local.\n")
            return
        evidence_files = {
            "runtime": output / "runtime_evidence.json",
            "loaded_runtime": output / "loaded_runtime.json",
        }
        raw_tts_report = output / "segments" / "raw_tts_report.json"
        if raw_tts_report.is_file():
            evidence_files["raw_tts_report"] = raw_tts_report
        qc_report = output / "segments" / "qc_report.json"
        if qc_report.is_file():
            evidence_files["qc_report"] = qc_report
        seal_complete_result(
            bundle,
            output / "segments",
            output / "result",
            actual_runtime=adapter.runtime_receipt(),
            dependency_freeze=output / "dependencies.txt",
            logs=log,
            evidence_files=evidence_files,
        )
    except BaseException:
        with log.open("a") as handle:
            traceback.print_exc(file=handle)
        raise
    finally:
        active_error = sys.exc_info()[0] is not None
        try:
            if tts is not None:
                tts.close()
            elif engine is not None:
                engine.close()
        except BaseException:
            with log.open("a") as handle:
                handle.write("Cleanup failure:\n")
                traceback.print_exc(file=handle)
            if not active_error:
                raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine-archive", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--request-digest")
    parser.add_argument("--retry-source-request", type=Path)
    parser.add_argument("--retry-source-result", type=Path)
    parser.add_argument("--dump-raw-tts", action="store_true")
    parser.add_argument("--qc-retry", action="store_true")
    parser.add_argument("--compact-texts", type=Path)
    parser.add_argument("--untrusted-ref-text", action="store_true")
    parser.add_argument("--speaker-floor", type=float)
    parser.add_argument(
        "--speaker-similarity-mode", choices=("skip", "observe", "enforce"), default="skip"
    )
    parser.add_argument("--ecapa-floor-table", type=Path)
    args = parser.parse_args()
    execute(
        args.bundle,
        args.runtime,
        args.output,
        engine_archive=args.engine_archive,
        acknowledgement=args.request_digest,
        approved=args.execute,
        retry_source_request=args.retry_source_request,
        retry_source_result=args.retry_source_result,
        dump_raw_tts=args.dump_raw_tts,
        qc_retry=args.qc_retry,
        compact_texts_path=args.compact_texts,
        ref_text_trusted=not args.untrusted_ref_text,
        speaker_floor=args.speaker_floor,
        speaker_similarity_mode=args.speaker_similarity_mode,
        calibrated_floors=_load_calibrated_floors(args.ecapa_floor_table, args.qc_retry),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
