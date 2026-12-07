"""Prepare an approved, local-only CUDA 1.0 synthesis request bundle."""

import json
import shutil
import zipfile
from pathlib import Path

from maya_dub.bundles.io import (
    describe_file,
    read_record,
    write_record_new,
)
from maya_dub.contracts import ReviewRecord, RuntimeSpec, SynthesisRequest, new_id
from maya_dub.duration_model import DurationPolicy, plan_durations
from maya_dub.languages import require_pair, supports_synthesis
from maya_dub.readiness import validate_candidate
from maya_dub.review import load_snapshot
from maya_dub.runtime_check import validate_cuda_request


def export_request(
    job: Path,
    revision: Path,
    gpu: Path,
    wheel: Path,
    destination: Path,
    *,
    allow_unevaluated: bool = False,
    require_duration_fit: bool = False,
    calibration: bool = False,
) -> SynthesisRequest:
    snapshot = load_snapshot(job, revision)
    if calibration:
        if not supports_synthesis(snapshot.inputs.translation.target_language):
            raise ValueError(
                "calibration target is not synthesizable by Maya: "
                f"{snapshot.inputs.translation.target_language!r}"
            )
    else:
        require_pair(
            snapshot.inputs.source.source_language,
            snapshot.inputs.translation.target_language,
            allow_unevaluated=allow_unevaluated,
        )
    plan = plan_durations(snapshot.inputs, DurationPolicy(min_speed=1.0, max_speed=1.18))
    approval = read_record(revision / "review.json", ReviewRecord)
    candidate_path = gpu / "runtime-candidate.json"
    candidate = json.loads(candidate_path.read_text())
    validate_candidate(candidate)
    if not wheel.name.endswith(".whl"):
        raise ValueError("application code must be a built wheel")
    with zipfile.ZipFile(wheel) as archive:
        required = {
            "maya_dub/worker.py",
            "maya_dub/maya_adapter.py",
            "maya_dub/worker_result.py",
            "maya_dub/cuda_worker.py",
            "maya_dub/runtime_check.py",
        }
        if not required.issubset(archive.namelist()):
            raise ValueError("wheel does not contain the synthesis worker modules")
    destination_resolved = destination.resolve()
    for protected in (job.resolve(), gpu.resolve()):
        if destination_resolved == protected or protected.is_relative_to(destination_resolved):
            raise ValueError("destination cannot contain a source directory")
    write_record_new(destination.parent / f"{destination.name}-duration.json", plan)
    failures = [passage for passage in plan.passages if passage.verdict == "too_long"]
    if require_duration_fit and failures:
        detail = "; ".join(
            f"{passage.segment_id}: predicted {passage.predicted_seconds:.2f} s for a "
            f"{passage.slot_seconds:.2f} s slot, target about {passage.target_words} words"
            for passage in failures
        )
        raise ValueError(
            "duration plan predicts the speech cannot fit even at maximum speed; "
            "reword with `maya-dub timing-condense` or omit --require-duration-fit: "
            f"{detail}"
        )
    copies = {
        snapshot.inputs.reference.audio.path: job / snapshot.inputs.reference.audio.path,
        "runtime/candidate.json": candidate_path,
        "runtime/requirements.in": gpu / "requirements.in",
        "runtime/constraints-t05.txt": gpu / "constraints-t05.txt",
        "runtime/constraints-t05.provenance.json": gpu / "constraints-t05.provenance.json",
        "runtime/t4-fp16.json": gpu / "patches/t4-fp16.json",
        "runtime/t4-fp16.patch": gpu / "patches/t4-fp16.patch",
        "code/" + wheel.name: wheel,
    }
    if len(copies) != 8:
        raise ValueError("reference conflicts with worker payload paths")
    destination.mkdir(parents=True, exist_ok=False)
    for relative, source in copies.items():
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"missing or unsafe payload file: {source}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
    inventory = [describe_file(destination, name) for name in sorted(copies)]
    assets = {asset.path: asset for asset in inventory}
    model = next(c for c in candidate["components"] if c["repo_id"] == "maya-research/maya2-native")
    settings = candidate["generation"]
    runtime = RuntimeSpec(
        engine_revision=candidate["engine"]["revision"],
        model_id=model["repo_id"],
        model_revision=model["revision"],
        precision=candidate["profile"]["backbone_precision"],
        seed=settings["seed"],
        inference_settings=settings,
        code=assets["code/" + wheel.name],
        environment_spec=assets["runtime/candidate.json"],
    )
    request = SynthesisRequest(
        **snapshot.inputs.model_dump(),
        attempt_id=new_id("attempt"),
        review=approval,
        runtime=runtime,
        inventory=inventory,
    )
    write_record_new(destination / "request.json", request)
    validate_cuda_request(destination)
    return request
