"""Exercise the setup script's real Git behavior using a local upstream fixture."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(os.name == "nt" or not shutil.which("bash") or not shutil.which("git"), reason="POSIX Bash and Git are required")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup-dev.sh"


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


@pytest.fixture
def setup_environment(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "-q")
    (upstream / "custom_nodes").mkdir()
    (upstream / "custom_nodes" / ".gitkeep").touch()
    (upstream / ".gitignore").write_text("custom_nodes/*\n!custom_nodes/.gitkeep\n")
    (upstream / "requirements.txt").write_text("# fixture only\n")
    git(upstream, "add", ".")
    git(upstream, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "first")
    first = git(upstream, "rev-parse", "HEAD")
    git(upstream, "tag", "v-fixture")
    (upstream / "new-revision").touch()
    git(upstream, "add", ".")
    git(upstream, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "second")
    second = git(upstream, "rev-parse", "HEAD")

    # Dependency installation and the Python readiness probe are outside this
    # Git integration check; never clone the real framework or install packages.
    commands = tmp_path / "commands"
    commands.mkdir()
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    for command in (commands / "uv", venv / "bin" / "python"):
        command.write_text("#!/bin/sh\nexit 0\n")
        command.chmod(0o755)
    runtime = tmp_path / "runtime"
    checkout = runtime / "ComfyUI"
    env = dict(os.environ, PATH=str(commands) + os.pathsep + os.environ["PATH"],
               AUTOCAPTION_RUNTIME_DIR=str(runtime), AUTOCAPTION_VENV=str(venv),
               COMFYUI_PATH=str(checkout), UV_CACHE_DIR=str(tmp_path / "cache"),
               GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"url.{upstream.as_uri()}.insteadOf",
               GIT_CONFIG_VALUE_0="https://github.com/Comfy-Org/ComfyUI.git")
    def run(reference):
        return subprocess.run(["bash", str(SCRIPT)], env=dict(env, COMFYUI_REF=reference),
                              capture_output=True, text=True)

    return upstream, checkout, first, second, run


@pytest.mark.parametrize("reference", ["commit", "tag"])
def test_fresh_setup_accepts_pinned_revisions_and_reruns_offline(setup_environment, reference):
    upstream, checkout, first, _, run = setup_environment
    selected = first if reference == "commit" else "v-fixture"
    result = run(selected)
    assert result.returncode == 0, result.stderr
    assert git(checkout, "rev-parse", "HEAD") == first
    assert not (checkout / "new-revision").exists()
    assert (checkout / "custom_nodes" / "ComfyUI-AutoCaption").resolve() == SCRIPT.parents[1]
    upstream.rename(upstream.with_name("offline-upstream"))
    result = run(selected)
    assert result.returncode == 0, result.stderr
    assert git(checkout, "rev-parse", "HEAD") == first


def test_revision_change_preserves_edits_and_updates_clean_checkout(setup_environment):
    _, checkout, first, second, run = setup_environment
    result = run(first)
    assert result.returncode == 0, result.stderr
    requirements = checkout / "requirements.txt"
    requirements.write_text("# user edit\n")
    result = run(second)
    assert result.returncode != 0
    assert "local edits" in result.stderr
    assert git(checkout, "rev-parse", "HEAD") == first
    assert requirements.read_text() == "# user edit\n"
    git(checkout, "restore", "requirements.txt")
    result = run(second)
    assert result.returncode == 0, result.stderr
    assert git(checkout, "rev-parse", "HEAD") == second
    assert (checkout / "custom_nodes" / "ComfyUI-AutoCaption").is_symlink()


def test_setup_never_replaces_an_occupied_framework_path(setup_environment):
    _, checkout, first, _, run = setup_environment
    checkout.mkdir(parents=True)
    marker = checkout / "keep.txt"
    marker.write_text("user file")
    result = run(first)
    assert result.returncode != 0
    assert "Refusing to replace" in result.stderr
    assert marker.read_text() == "user file"


@pytest.mark.parametrize("matching", [True, False])
def test_runner_checks_python_and_propagates_test_failure(tmp_path, matching):
    # Use the real interpreter and a failing CLI probe instead of recursively
    # running this suite. An incompatible interpreter must stop before the probe.
    probe = tmp_path / "pytest"
    probe.mkdir()
    (probe / "__init__.py").touch()
    (probe / "__main__.py").write_text(
        'import os\nfrom pathlib import Path\n'
        'Path(os.environ["RUNNER_MARKER"]).touch()\nraise SystemExit(23)\n'
    )
    marker = tmp_path / "invoked"
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    env = dict(os.environ, AUTOCAPTION_PYTHON=actual if matching else "0.0",
               AUTOCAPTION_PYTHON_BIN=sys.executable, PYTHONPATH=str(tmp_path),
               RUNNER_MARKER=str(marker))
    result = subprocess.run(["bash", str(SCRIPT.with_name("test.sh"))], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == (23 if matching else 1), result.stdout + result.stderr
    assert marker.exists() is matching
    if not matching:
        assert f"Requested Python 0.0, but the test environment uses {actual}" in result.stderr
