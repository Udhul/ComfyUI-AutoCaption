"""Load the package with the real ComfyUI API and CPU-only model management."""

import importlib.util
import os
from pathlib import Path
import sys

import pytest


PROJECT = Path(__file__).resolve().parents[1]
COMFYUI = Path(os.environ.get("COMFYUI_PATH", PROJECT.parent / "runtime" / "ComfyUI"))
if not (COMFYUI / "comfy_api").is_dir():
    raise RuntimeError("Run scripts/setup-dev.sh or set COMFYUI_PATH to a ComfyUI checkout.")
sys.path.insert(0, str(COMFYUI))

# ComfyUI disables argument parsing for imports, so pytest's arguments stay intact.
from comfy.cli_args import args  # noqa: E402

args.cpu = True
# Pin the real framework module before pytest prepends this repository's nodes/.
comfy_nodes = __import__("nodes")
if Path(comfy_nodes.__file__).resolve() != (COMFYUI / "nodes.py").resolve():
    raise RuntimeError("Tests must import ComfyUI's real nodes.py, not the custom-node package directory.")
spec = importlib.util.spec_from_file_location(
    "autocaption", PROJECT / "__init__.py", submodule_search_locations=[str(PROJECT)]
)
autocaption = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = autocaption
spec.loader.exec_module(autocaption)
# Pytest collects a hyphenated custom-node directory's root as ``__init__``.
sys.modules["__init__"] = autocaption


@pytest.fixture
def package():
    """Return the extension loaded as a package, without a server or provider calls."""
    return autocaption


@pytest.fixture
def symlink():
    def create(link, target):
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                pytest.skip("This Windows account lacks symlink privileges")
            raise
    return create
