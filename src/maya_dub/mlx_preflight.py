"""Report MLX prerequisites without importing MLX or executing model code.

This is an environment inventory, not a GPU/Metal readiness or inference test.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import platform
import sys
from typing import Any


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_present(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def inspect_mlx_environment() -> dict[str, Any]:
    """Inspect interpreter and installed package metadata without loading MLX."""
    system = platform.system()
    machine = platform.machine()
    packages = {
        module: {"present": _module_present(module), "version": _package_version(distribution)}
        for module, distribution in (
            ("maya2_mlx", "maya2-mlx"),
            ("mlx", "mlx"),
            ("numpy", "numpy"),
            ("soundfile", "soundfile"),
        )
    }
    blockers = []
    if system != "Darwin" or machine != "arm64":
        blockers.append("An arm64 macOS Python environment is required for the planned MLX path.")
    if sys.version_info[:2] != (3, 11):
        blockers.append("The project requires Python 3.11.")
    for module, info in packages.items():
        if not info["present"]:
            blockers.append(f"Python module {module} is not installed in this interpreter.")
    return {
        "kind": "cpu_only_mlx_prerequisite_inventory",
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "system": system,
        "machine": machine,
        "packages": packages,
        "prerequisites_present": not blockers,
        "blockers": blockers,
        "model_loaded": False,
        "metal_tested": False,
        "reference_conditioning_tested": False,
        "pipeline_integration_verified": False,
        "note": (
            "Package presence is not evidence of model access, runtime compatibility, "
            "working Metal, conditioned synthesis, or an integrated pipeline."
        ),
    }


def main() -> None:
    print(json.dumps(inspect_mlx_environment(), indent=2))


if __name__ == "__main__":
    main()
