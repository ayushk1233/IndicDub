"""CPU preparation and explicitly gated CUDA runtime smoke checks (T05 only).

No CUDA/model module is imported by help, bundle validation, or CPU preparation.
This is a single-sample runtime check, not the T06 full synthesis worker.
"""

import argparse
import ast
import dataclasses
import difflib
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import model_validator

from maya_dub.bundles.archive import extract_zip
from maya_dub.bundles.io import (
    _validate_inventory,
    describe_audio,
    describe_file,
    read_record,
    write_record_new,
)
from maya_dub.contracts import (
    FileAsset,
    Identifier,
    ReviewInputs,
    ReviewRecord,
    Versioned,
    digest,
    safe_relative_path,
)
from maya_dub.review import load_snapshot

REQUIRED_VERSIONS = {
    "torch": "2.8.0+cu128",
    "torchaudio": "2.8.0+cu128",
    "triton": "3.4.0",
    "transformers": "5.6.2",
    "speechbrain": "1.1.2",
}


class ReadinessRequest(Versioned):
    record_type: Literal["maya_cuda_readiness"]
    attempt_id: Identifier
    inputs: ReviewInputs
    approval: ReviewRecord
    selected_segment_id: Identifier
    candidate: FileAsset
    application_wheel: FileAsset
    engine_archive: FileAsset
    inventory: list[FileAsset]

    @model_validator(mode="after")
    def approved_smoke(self) -> Self:
        if self.approval.status != "approved" or (
            self.approval.job_id,
            self.approval.source_sha256,
        ) != (self.inputs.job_id, self.inputs.source.source_sha256):
            raise ValueError("readiness requires matching approved inputs")
        for name in ("transcript", "segments", "translation", "reference"):
            if getattr(self.approval, f"{name}_digest") != digest(getattr(self.inputs, name)):
                raise ValueError(f"approval no longer matches {name}")
        ids = {segment.segment_id for segment in self.inputs.segments.segments}
        if self.selected_segment_id not in ids:
            raise ValueError("smoke segment is not part of the approved input")
        from maya_dub.contracts import check_inventory

        check_inventory(
            self.inventory,
            [
                self.candidate,
                self.application_wheel,
                self.engine_archive,
                self.inputs.reference.audio,
            ],
        )
        return self


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_new(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def validate_candidate(candidate: dict) -> None:
    """Fail closed on changed execution scope or a profile we have not reviewed."""
    if candidate["schema_version"] != "1.0" or candidate["record_type"] != (
        "maya_cuda_readiness_candidate"
    ):
        raise ValueError("unsupported readiness candidate")
    engine = candidate["engine"]
    expected = "https://codeload.github.com/MayaResearch/maya2-native/zip/" + engine["revision"]
    if engine["archive_url"] != expected or not re.fullmatch("[a-f0-9]{40}", engine["revision"]):
        raise ValueError("engine source must be pinned to the reviewed upstream")
    profile = candidate["profile"]
    config = profile["engine_config"]
    if (
        profile["id"] != "kaggle-t4-fp16-candidate"
        or profile["device"] != "cuda:0"
        or profile["required_compute_capability"] != [7, 5]
        or config["max_seats"] != 1
        or config["backbone_dtype"] != "fp16"
        or config["depth_dtype"] != "fp16"
        or config["fuse_rope"] is not False
    ):
        raise ValueError("unsupported hardware/precision profile; prepare another reviewed request")
    if candidate["limits"]["smoke_generations"] != 1:
        raise ValueError("readiness is restricted to one approved sample plus engine warm-up")
    if not 0 < candidate["limits"]["wall_clock_seconds"] <= 1800:
        raise ValueError("readiness wall-clock limit must be at most 1800 seconds")
    if candidate["limits"]["paid_compute_budget"] != 0:
        raise ValueError("no paid compute budget was approved")
    expected_repos = {
        "maya-research/maya2-native",
        "kyutai/mimi",
        "speechbrain/spkrec-ecapa-voxceleb",
    }
    components = candidate["components"]
    if len(components) != 3 or {c["repo_id"] for c in components} != expected_repos:
        raise ValueError("unexpected model components")
    for component in components:
        if not re.fullmatch("[a-f0-9]{40}", component["revision"]) or not component["files"]:
            raise ValueError("model component must have a pinned revision and inventory")
        paths = [safe_relative_path(asset["path"]) for asset in component["files"]]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate component asset paths")
        for asset in component["files"]:
            length = {"sha256": 64, "git-blob-sha1": 40}.get(asset["algorithm"])
            if (
                not length
                or not re.fullmatch(f"[a-f0-9]{{{length}}}", asset["digest"])
                or asset["size_bytes"] <= 0
            ):
                raise ValueError("invalid pinned component asset identity")
    for path in (
        profile["patch_manifest"],
        profile["patch_diff"],
        candidate["environment"]["requirements_path"],
    ):
        safe_relative_path(path)


def validate_bundle(bundle: Path) -> tuple[ReadinessRequest, dict]:
    request = read_record(bundle / "readiness.json", ReadinessRequest)
    _validate_inventory(bundle, request.inventory, "readiness.json")
    if (
        describe_audio(bundle, request.inputs.reference.audio.path)
        != request.inputs.reference.audio
    ):
        raise ValueError("reference differs from approved audio")
    candidate = _json(bundle / request.candidate.path)
    validate_candidate(candidate)
    if (
        request.engine_archive.sha256 != candidate["engine"]["archive_sha256"]
        or request.engine_archive.size_bytes != candidate["engine"]["archive_size_bytes"]
    ):
        raise ValueError("source archive identity differs from candidate")
    return request, candidate


def prepare_bundle(
    job: Path,
    revision: Path,
    gpu: Path,
    engine_archive: Path,
    wheel: Path,
    destination: Path,
    *,
    selected_segment_id: str,
) -> ReadinessRequest:
    snapshot = load_snapshot(job, revision)
    approval = read_record(revision / "review.json", ReviewRecord)
    candidate = _json(gpu / "runtime-candidate.json")
    validate_candidate(candidate)
    if not wheel.name.endswith(".whl"):
        raise ValueError("provide a built application wheel")
    destination.mkdir(parents=True)  # Refuse reuse/overwrite of an earlier bundle.
    copies = {
        snapshot.inputs.reference.audio.path: job / snapshot.inputs.reference.audio.path,
        "runtime/candidate.json": gpu / "runtime-candidate.json",
        "runtime/requirements.in": gpu / "requirements.in",
        "runtime/t4-fp16.json": gpu / "patches/t4-fp16.json",
        "runtime/t4-fp16.patch": gpu / "patches/t4-fp16.patch",
        "runtime/engine.zip": engine_archive,
        "code/" + wheel.name: wheel,
        "launch_readiness.py": gpu / "launch_readiness.py",
    }
    for relative, source in copies.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
    inventory = [describe_file(destination, name) for name in sorted(copies)]
    by_path = {asset.path: asset for asset in inventory}
    request = ReadinessRequest(
        schema_version="1.0",
        record_type="maya_cuda_readiness",
        attempt_id="readiness-" + uuid4().hex,
        inputs=snapshot.inputs,
        approval=approval,
        selected_segment_id=selected_segment_id,
        candidate=by_path["runtime/candidate.json"],
        application_wheel=by_path["code/" + wheel.name],
        engine_archive=by_path["runtime/engine.zip"],
        inventory=inventory,
    )
    write_record_new(destination / "readiness.json", request)
    validate_bundle(destination)
    return request


def apply_engine_patch(engine: Path, manifest_path: Path, diff_path: Path) -> dict:
    manifest = _json(manifest_path)
    safe_relative_path(manifest["path"])
    path = engine / manifest["path"]
    before = path.read_bytes()
    if hashlib.sha256(before).hexdigest() != manifest["before_sha256"]:
        raise ValueError("patch preimage differs; refusing fuzzy/global replacement")
    after = before.decode("utf-8")
    for change in manifest["changes"]:
        if after.count(change["before"]) != 1:
            raise ValueError("patch anchor must occur exactly once")
        after = after.replace(change["before"], change["after"], 1)
    encoded = after.encode("utf-8")
    diff = "".join(
        difflib.unified_diff(
            before.decode().splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="a/" + manifest["path"],
            tofile="b/" + manifest["path"],
        )
    ).encode()
    if (
        hashlib.sha256(encoded).hexdigest() != manifest["after_sha256"]
        or diff != diff_path.read_bytes()
        or hashlib.sha256(diff).hexdigest() != manifest["diff_sha256"]
    ):
        raise ValueError("patch postimage/reviewed diff identity mismatch")
    ast.parse(after)  # Syntax check only; never import/execute the engine on the CPU host.
    path.write_bytes(encoded)
    return {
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


def verify_component(directory: Path, component: dict) -> list[dict]:
    verified = []
    for asset in component["files"]:
        relative = safe_relative_path(asset["path"])
        path = directory / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size != asset["size_bytes"]:
            raise ValueError(f"missing/nonregular/changed component file: {relative}")
        if asset["algorithm"] == "sha256":
            hasher = hashlib.sha256()
        elif asset["algorithm"] == "git-blob-sha1":
            hasher = hashlib.sha1()  # Git's pinned non-LFS object ID, not a new security primitive.
            hasher.update(f"blob {asset['size_bytes']}\0".encode())
        else:
            raise ValueError("unknown component digest algorithm")
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
        if hasher.hexdigest() != asset["digest"]:
            raise ValueError(f"component checksum differs: {relative}")
        verified.append(dict(asset))
    return verified


def execution_gate(request: ReadinessRequest, execute: bool, acknowledgement: str | None) -> None:
    if not execute or acknowledgement != digest(request):
        raise ValueError(
            "execution blocked: explicit --execute and matching --request-digest required"
        )


def provision(bundle: Path, destination: Path, request: ReadinessRequest, candidate: dict) -> None:
    """Only called after execution acknowledgement; no model/GPU imports here."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError(
            "candidate provisioner requires Linux x86_64; do not modify the local CPU env"
        )
    if list(sys.version_info[:2]) != candidate["environment"]["python_major_minor"]:
        raise ValueError("candidate requires a dedicated Python 3.11 environment")
    if shutil.disk_usage(destination.parent).free < candidate["limits"]["minimum_free_disk_bytes"]:
        raise ValueError("insufficient free disk for model assets and temporary downloads")
    destination.mkdir()
    _write_json_new(destination / "started.json", {"request_digest": digest(request)})
    engine_parent = destination / "engine-source"
    extract_zip(bundle / request.engine_archive.path, engine_parent)
    engine = engine_parent / ("maya2-native-" + candidate["engine"]["revision"])
    patch = apply_engine_patch(
        engine,
        bundle / candidate["profile"]["patch_manifest"],
        bundle / candidate["profile"]["patch_diff"],
    )
    installed = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", str(engine)],
        capture_output=True,
        text=True,
    )
    _write_json_new(
        destination / "engine-install.json",
        {
            "exit_code": installed.returncode,
            "stdout": installed.stdout,
            "stderr": installed.stderr,
        },
    )
    if installed.returncode:
        raise ValueError("engine package install failed; inspect engine-install.json")
    # This child runs from an unrelated directory, proving installed nested imports.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json; import maya3.api, tts.model.load_s3, serve.fast_backbone, "
                "scripts.s2_serve_controls; print(json.dumps({m.__name__:m.__file__ for m in "
                "[maya3.api, tts.model.load_s3, serve.fast_backbone, scripts.s2_serve_controls]}))"
            ),
        ],
        cwd="/tmp",
        capture_output=True,
        text=True,
    )
    _write_json_new(
        destination / "import-probe.json",
        {"exit_code": probe.returncode, "stdout": probe.stdout, "stderr": probe.stderr},
    )
    if probe.returncode:
        raise ValueError("installed engine/nested imports failed; inspect import-probe.json")
    from huggingface_hub import snapshot_download

    components = []
    for index, component in enumerate(candidate["components"]):
        target = destination / "models" / str(index)
        snapshot_download(
            repo_id=component["repo_id"],
            revision=component["revision"],
            local_dir=target,
            allow_patterns=[a["path"] for a in component["files"]],
            token=False,
        )
        verified = verify_component(target, component)
        components.append(
            {
                "repo_id": component["repo_id"],
                "revision": component["revision"],
                "path": str(target.resolve()),
                "verified_assets": verified,
            }
        )
    _write_json_new(
        destination / "provisioned.json",
        {
            "request_digest": digest(request),
            "patch": patch,
            "components": components,
            "engine_revision": candidate["engine"]["revision"],
            "status": "provisioned_not_inferred",
        },
    )


def _smoke_child(bundle: Path, runtime: Path, output: Path) -> None:
    """CUDA entry point; only reachable via the acknowledged parent subprocess."""
    request, candidate = validate_bundle(bundle)
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("CUDA smoke requires the dedicated Linux worker environment")
    provisioned = _json(runtime / "provisioned.json")
    if provisioned["request_digest"] != digest(request):
        raise ValueError("runtime was provisioned for a different request")
    versions = {name: importlib.metadata.version(name) for name in REQUIRED_VERSIONS}
    if versions != REQUIRED_VERSIONS:
        raise ValueError(f"runtime pins differ: {versions}")
    checked = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if checked.returncode:
        raise ValueError("runtime pip check failed: " + checked.stdout + checked.stderr)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import maya3.engine
    import torch
    from maya3.api import Maya3TTS

    installed_engine = Path(maya3.engine.__file__)
    manifest = _json(bundle / candidate["profile"]["patch_manifest"])
    if hashlib.sha256(installed_engine.read_bytes()).hexdigest() != manifest["after_sha256"]:
        raise ValueError("installed engine differs from the reviewed patch")
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; no CPU/model/backend fallback permitted")
    props = torch.cuda.get_device_properties(0)
    if (
        list(torch.cuda.get_device_capability(0))
        != candidate["profile"]["required_compute_capability"]
    ):
        raise ValueError("GPU capability differs from the reviewed T4 profile")
    if props.total_memory < candidate["profile"]["minimum_memory_bytes"]:
        raise ValueError("GPU memory below candidate preflight floor")
    if torch.version.cuda != "12.8":
        raise ValueError("PyTorch CUDA build differs from the candidate")
    by_repo = {component["repo_id"]: component for component in provisioned["components"]}
    for component in candidate["components"]:
        actual = by_repo[component["repo_id"]]
        if actual["revision"] != component["revision"]:
            raise ValueError("provisioned model revision differs")
        verify_component(Path(actual["path"]), component)
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, check=True
    )
    (output / "dependencies.txt").write_text(freeze.stdout)
    cuda_details = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    (output / "nvidia-smi.txt").write_text(cuda_details.stdout + cuda_details.stderr)
    release = Path(by_repo["maya-research/maya2-native"]["path"])
    config = maya3.engine.EngineConfig(**candidate["profile"]["engine_config"])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    engine = maya3.engine.Engine(
        str(release),
        str(release / "backbone"),
        by_repo["kyutai/mimi"]["path"],
        config,
        device="cuda:0",
        model_config=str(release / "maya3_config.json"),
    )
    tts = None
    try:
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
            raise ValueError(f"actual component precision differs: {precisions}")
        text = next(
            item.text
            for item in request.inputs.translation.translations
            if item.segment_id == request.selected_segment_id
        )
        info = {}
        wav_path = output / "smoke.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            for chunk in tts.stream(
                text,
                lang="en",
                ref_audio=str(bundle / request.inputs.reference.audio.path),
                ref_text=request.inputs.reference.transcript,
                ref_lang=request.inputs.reference.language,
                info=info,
                **candidate["generation"],
            ):
                if str(chunk.dtype) != "int16" or chunk.ndim != 1:
                    raise ValueError("unexpected engine PCM representation; no implicit conversion")
                wav.writeframes(chunk.tobytes())
        torch.cuda.synchronize()
        completed = time.perf_counter()
        precisions["speaker"] = str(next(tts._ecapa.emb.parameters()).dtype)
        if precisions["speaker"] != "torch.float32":
            raise ValueError("actual speaker precision differs")
        audio = describe_audio(output, "smoke.wav")
        if not info.get("stops") or any(
            not stop["reason"].startswith("aeos") for stop in info["stops"]
        ):
            raise ValueError("generation stopped at a guard/cap rather than natural audio EOS")
        _write_json_new(
            output / "receipt.json",
            {
                "schema_version": "1.0",
                "record_type": "maya_cuda_readiness_result",
                "status": "passed_technical_listening_pending",
                "request_digest": digest(request),
                "selected_segment_id": request.selected_segment_id,
                "text": text,
                "audio": audio.model_dump(mode="json"),
                "engine_info": info,
                "engine_revision": candidate["engine"]["revision"],
                "patch": provisioned["patch"],
                "components": candidate["components"],
                "reference_sha256": request.inputs.reference.audio.sha256,
                "generation_settings": candidate["generation"],
                "resolved_engine_config": dataclasses.asdict(config),
                "component_precision": precisions,
                "versions": versions,
                "device": {
                    "name": props.name,
                    "memory_bytes": props.total_memory,
                    "capability": list(torch.cuda.get_device_capability(0)),
                    "cuda": torch.version.cuda,
                    "platform": platform.platform(),
                },
                "load_and_warmup_seconds": loaded - started,
                "conditioning_and_generation_seconds": completed - loaded,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "inventory": [
                    describe_file(output, name).model_dump(mode="json")
                    for name in ("smoke.wav", "dependencies.txt", "nvidia-smi.txt")
                ],
            },
        )
    finally:
        if tts is not None:
            tts.close()
        else:
            engine.close()


def run_smoke(
    bundle: Path, runtime: Path, output: Path, request: ReadinessRequest, candidate: dict
) -> None:
    output.mkdir(parents=True)
    _write_json_new(
        output / "started.json", {"request_digest": digest(request), "status": "running"}
    )
    command = [
        sys.executable,
        "-m",
        "maya_dub.readiness",
        "_child",
        "--bundle",
        str(bundle.resolve()),
        "--runtime",
        str(runtime.resolve()),
        "--output",
        str(output.resolve()),
        "--execute",
        "--request-digest",
        digest(request),
    ]
    try:
        with (output / "process.log").open("x") as log:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=candidate["limits"]["wall_clock_seconds"],
                check=False,
            )
        if result.returncode:
            raise ValueError(f"GPU child failed (exit {result.returncode}); inspect process.log")
        if not (output / "receipt.json").is_file():
            raise ValueError("child exited without a readiness receipt")
        validate_smoke_result(output, request, candidate, require_completion=False)
        _write_json_new(
            output / "completed.json",
            {
                "request_digest": digest(request),
                "status": "passed_technical_listening_pending",
                "receipt": describe_file(output, "receipt.json").model_dump(mode="json"),
            },
        )
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        _write_json_new(
            output / "failure.json", {"request_digest": digest(request), "error": str(exc)}
        )
        raise ValueError(f"readiness failed; evidence preserved at {output}: {exc}") from exc


def validate_smoke_result(
    output: Path, request: ReadinessRequest, candidate: dict, *, require_completion: bool = True
) -> dict:
    if (output / "failure.json").exists():
        raise ValueError("readiness result has a recorded failure")
    if require_completion:
        completion = _json(output / "completed.json")
        if (
            completion["request_digest"] != digest(request)
            or completion["status"] != "passed_technical_listening_pending"
            or FileAsset.model_validate(completion["receipt"])
            != describe_file(output, "receipt.json")
        ):
            raise ValueError("readiness completion marker/receipt differs")
    receipt = _json(output / "receipt.json")
    if (
        receipt["schema_version"] != "1.0"
        or receipt["record_type"] != "maya_cuda_readiness_result"
        or receipt["status"] != "passed_technical_listening_pending"
        or receipt["request_digest"] != digest(request)
        or receipt["selected_segment_id"] != request.selected_segment_id
        or receipt["engine_revision"] != candidate["engine"]["revision"]
        or receipt["components"] != candidate["components"]
    ):
        raise ValueError("readiness result identity/status differs")
    from maya_dub.contracts import AudioAsset

    audio = AudioAsset.model_validate(receipt["audio"])
    if describe_audio(output, audio.path) != audio:
        raise ValueError("readiness audio checksum/metadata differs")
    if audio.sample_rate != 24000 or audio.channels != 1 or audio.sample_width_bytes != 2:
        raise ValueError("unexpected engine PCM format")
    expected_text = next(
        t.text
        for t in request.inputs.translation.translations
        if t.segment_id == request.selected_segment_id
    )
    if receipt["text"] != expected_text:
        raise ValueError("readiness used different text")
    if (
        receipt["reference_sha256"] != request.inputs.reference.audio.sha256
        or receipt["versions"] != REQUIRED_VERSIONS
        or json.dumps(receipt["generation_settings"], sort_keys=True)
        != json.dumps(candidate["generation"], sort_keys=True)
    ):
        raise ValueError("readiness reference/environment/settings differ")
    for name, value in candidate["profile"]["engine_config"].items():
        if json.dumps(receipt["resolved_engine_config"].get(name)) != json.dumps(value):
            raise ValueError("readiness engine configuration differs")
    if (
        receipt["device"]["capability"] != candidate["profile"]["required_compute_capability"]
        or receipt["device"]["memory_bytes"] < candidate["profile"]["minimum_memory_bytes"]
        or receipt["component_precision"]
        != {
            "backbone": "torch.float16",
            "depth": "torch.float16",
            "codec": "torch.float32",
            "speaker": "torch.float32",
        }
    ):
        raise ValueError("readiness actual hardware/precision differs")
    stops = receipt["engine_info"].get("stops", [])
    if not stops or any(not stop["reason"].startswith("aeos") for stop in stops):
        raise ValueError("readiness ended at a guard/cap")
    inventory = [FileAsset.model_validate(item) for item in receipt["inventory"]]
    if {item.path for item in inventory} != {"smoke.wav", "dependencies.txt", "nvidia-smi.txt"}:
        raise ValueError("readiness output inventory differs")
    for asset in inventory:
        if describe_file(output, asset.path) != asset:
            raise ValueError("readiness output checksum differs")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "provision", "smoke", "_child"])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--request-digest")
    args = parser.parse_args(argv)
    try:
        request, candidate = validate_bundle(args.bundle)
        if args.action == "plan":
            print(
                json.dumps(
                    {
                        "request_digest": digest(request),
                        "profile": candidate["profile"],
                        "model_download_bytes": candidate["estimated_model_download_bytes"],
                        "status": "not_executed",
                    },
                    indent=2,
                )
            )
            return 0
        execution_gate(request, args.execute, args.request_digest)
        if args.runtime is None:
            raise ValueError("--runtime is required for execution")
        if args.action == "provision":
            provision(args.bundle, args.runtime, request, candidate)
        elif args.output is None:
            raise ValueError("--output is required for inference")
        elif args.action == "smoke":
            run_smoke(args.bundle, args.runtime, args.output, request, candidate)
        else:
            _smoke_child(args.bundle, args.runtime, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
