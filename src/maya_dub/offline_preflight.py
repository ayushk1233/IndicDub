"""Read-only local preflight for the multilingual offline regression.

This inspects explicit local model directories and selected credential locations.
It does not load models, run inference, inspect credential contents, contact a
server, establish network isolation, or prove that a component is non-gated.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from maya_dub.asr_worker import model_tree_digest
from maya_dub.contracts import safe_relative_path

_TOKEN_VARIABLES = (
    "HF_TOKEN",
    "HF_HUB_TOKEN",
    "HF_API_TOKEN",
    "HUGGINGFACE_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "INDICTRANS_HF_TOKEN",
    "HF_TOKEN_PATH",
)


def inspect_offline_preflight(
    components: list[dict[str, object]], *, environ: Mapping[str, str], home: Path
) -> dict[str, object]:
    """Fingerprint supplied local assets and report limited offline prerequisites.

    The caller provides directories, upstream revision IDs and required relative
    paths. A caller-declared revision is not validated against upstream. The
    digest binds local bytes, not model origin, licensing or access conditions.
    """
    if not components:
        raise ValueError("at least one component must be supplied")
    seen: set[str] = set()
    assets: list[dict[str, object]] = []
    for component in components:
        if set(component) != {"name", "model_id", "revision", "directory", "required_files"}:
            raise ValueError("component fields must match the preflight specification")
        name, model_id, revision = (component[key] for key in ("name", "model_id", "revision"))
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
            raise ValueError("component name must be a lowercase identifier")
        if name in seen:
            raise ValueError("component names must be unique")
        seen.add(name)
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a nonempty string")
        if not isinstance(revision, str) or not re.fullmatch(
            r"(?:[a-f0-9]{40}|[a-f0-9]{64})", revision
        ):
            raise ValueError("revision must be a lowercase 40- or 64-character hexadecimal ID")
        directory = component["directory"]
        required = component["required_files"]
        if not isinstance(directory, str) or not directory or not isinstance(required, list):
            raise ValueError("directory must be a path and required_files must be a list")
        if not required:
            raise ValueError("each component needs at least one required file")
        model_root = Path(directory).expanduser()
        # This rejects symbolic links and non-regular files throughout the tree.
        tree_sha256 = model_tree_digest(model_root)
        for relative in required:
            if not isinstance(relative, str):
                raise ValueError("required file names must be strings")
            safe_relative_path(relative)
            path = model_root / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"required model file is missing or empty for {name}")
        assets.append(
            {
                "name": name,
                "model_id": model_id,
                "declared_revision": revision,
                "local_tree_sha256": tree_sha256,
                "required_file_count": len(required),
            }
        )

    hf_home = Path(environ.get("HF_HOME") or home / ".cache" / "huggingface").expanduser()
    credential_locations = {
        "hf_home_token": hf_home / "token",
        "hf_home_stored_tokens": hf_home / "stored_tokens",
        "legacy_token": home / ".huggingface" / "token",
    }
    token_variables_present = [name for name in _TOKEN_VARIABLES if environ.get(name)]
    token_files_present = [
        name for name, path in credential_locations.items() if path.exists() or path.is_symlink()
    ]
    hf_offline = environ.get("HF_HUB_OFFLINE") == "1"
    return {
        "record_type": "maya_multilingual_offline_preflight",
        "schema_version": "1.0",
        "components": assets,
        "hf_hub_offline_set": hf_offline,
        "token_environment_names_present": token_variables_present,
        "credential_locations_present": token_files_present,
        "limited_prerequisites_met": hf_offline
        and not token_variables_present
        and not token_files_present,
        "offline_execution_verified": False,
        "non_gated_access_verified": False,
        "note": (
            "Preflight only: no model loading, inference, credential-content inspection or network "
            "isolation. Other credentials, explicit token arguments and non-HF network access "
            "are not detected. Component revisions are caller-declared."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON object with a components list")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {"components"}:
        raise ValueError("manifest must contain only components")
    components = manifest["components"]
    if not isinstance(components, list) or any(not isinstance(item, dict) for item in components):
        raise ValueError("components must be a list of objects")
    print(
        json.dumps(
            inspect_offline_preflight(components, environ=os.environ, home=Path.home()), indent=2
        )
    )


if __name__ == "__main__":
    main()
