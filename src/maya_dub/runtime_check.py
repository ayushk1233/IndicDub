"""Hardware-free validation of a CUDA request's pinned runtime configuration."""

import hashlib
import json
from pathlib import Path

from maya_dub.bundles.io import contained_file, validate_request_bundle
from maya_dub.contracts import SynthesisRequest
from maya_dub.readiness import validate_candidate


def validate_cuda_request(bundle: Path) -> SynthesisRequest:
    request = validate_request_bundle(bundle)
    if request.runtime.environment_spec.path != "runtime/candidate.json":
        raise ValueError("unexpected CUDA candidate location")
    candidate = json.loads(contained_file(bundle, "runtime/candidate.json").read_text())
    validate_candidate(candidate)
    components = {item["repo_id"]: item for item in candidate["components"]}
    model = components["maya-research/maya2-native"]
    generation = candidate["generation"]
    runtime = request.runtime
    if (
        runtime.engine_revision != candidate["engine"]["revision"]
        or runtime.model_revision != model["revision"]
        or runtime.model_id != model["repo_id"]
        or runtime.precision != candidate["profile"]["backbone_precision"]
        or runtime.seed != generation["seed"]
        or runtime.inference_settings != generation
    ):
        raise ValueError("request runtime does not match CUDA candidate")
    manifest_path = candidate["profile"]["patch_manifest"]
    diff_path = candidate["profile"]["patch_diff"]
    manifest = json.loads(contained_file(bundle, manifest_path).read_text())
    diff = contained_file(bundle, diff_path).read_bytes()
    if (
        manifest["engine_revision"] != runtime.engine_revision
        or manifest["path"] != "maya3/engine.py"
        or hashlib.sha256(diff).hexdigest() != manifest["diff_sha256"]
    ):
        raise ValueError("CUDA patch manifest/diff identity mismatch")
    contained_file(bundle, candidate["environment"]["requirements_path"])
    contained_file(bundle, "runtime/constraints-t05.txt")
    return request
