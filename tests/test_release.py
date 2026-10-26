"""Release identity and artifact checks using tiny generated distributions."""

import hashlib
import importlib.util
import io
from pathlib import Path
import subprocess
import tarfile
import zipfile

import pytest


spec = importlib.util.spec_from_file_location("check_release", Path(__file__).resolve().parents[1] / "scripts/check_release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)

# An independent fixture manifest: do not ask the checker which files to put in
# the archives it will verify. Missing-file cases below exercise that contract.
RUNTIME_FILES = (
    "__init__.py", "lms_config.ini", "core/__init__.py", "core/nested/helper.py",
    "nodes/__init__.py", "js/frontend.js",
)
SOURCE_FILES = RUNTIME_FILES + (
    "AGENTS.md", "README.md", "requirements.txt", "MANIFEST.in", "test-with-comfy.sh",
    "pyproject.toml", "examples/extra_model_paths.yaml.example", "docs/releases.md",
    "scripts/check.py", "tests/test_fixture.py",
)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    for path in SOURCE_FILES:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fixture\n")
    (root / "pyproject.toml").write_text('[project]\nname = "comfyui-autocaption"\nversion = "2.2.0rc1"\n')
    return root


def archives(project, dist, *, wheel_version="2.2.0rc1", source_extra=None,
             stale_wheel=False, omit=None, stale_source=False):
    dist.mkdir()
    stem = "comfyui_autocaption-2.2.0rc1"
    with zipfile.ZipFile(dist / f"{stem}-py3-none-any.whl", "w") as archive:
        for path in RUNTIME_FILES:
            if path != omit:
                archive.writestr("comfyui_autocaption/" + path,
                                 b"stale" if stale_wheel and path == "js/frontend.js" else (project / path).read_bytes())
        archive.writestr(f"{stem}.dist-info/METADATA", f"Name: comfyui-autocaption\nVersion: {wheel_version}\n")
    with tarfile.open(dist / f"{stem}.tar.gz", "w:gz") as archive:
        directory = tarfile.TarInfo(stem + "/")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        for path in SOURCE_FILES:
            if path == omit:
                continue
            data = b"stale" if stale_source and path == "docs/releases.md" else (project / path).read_bytes()
            member = tarfile.TarInfo(f"{stem}/{path}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        metadata = b"Name: comfyui-autocaption\nVersion: 2.2.0rc1\n"
        member = tarfile.TarInfo(f"{stem}/PKG-INFO")
        member.size = len(metadata)
        archive.addfile(member, io.BytesIO(metadata))
        if source_extra:
            member = tarfile.TarInfo(f"{stem}/{source_extra}")
            member.size = 7
            archive.addfile(member, io.BytesIO(b"private"))


@pytest.mark.parametrize("version,preview", [("2.1.2", False), ("2.2.0a1", True), ("2.2.0b2", True),
                                            ("2.2.0rc1", True), ("2.2.0.dev1", True)])
def test_canonical_versions_separate_stable_and_experimental(project, version, preview):
    (project / "pyproject.toml").write_text(f'[project]\nname = "comfyui-autocaption"\nversion = "{version}"\n')
    assert release.release_info(project, "v" + version)["prerelease"] is preview


@pytest.mark.parametrize("tag", ["v2.2.0", "v2.2.0-rc.1", "2.2.0rc1", "v2.2.0rc2"])
def test_tag_must_match_version_exactly(project, tag):
    with pytest.raises(ValueError, match="does not match"):
        release.release_info(project, tag)


@pytest.mark.parametrize("version", ["2.2", "02.2.0", "2.2.0rc01", "2.2.0+local", "2.2.0.post1"])
def test_unsupported_or_ambiguous_version_forms_rejected(project, version):
    (project / "pyproject.toml").write_text(f'[project]\nname = "comfyui-autocaption"\nversion = "{version}"\n')
    with pytest.raises(ValueError, match="Use X.Y.Z"):
        release.release_info(project)


def test_matching_artifacts_generate_verifiable_checksums(project, tmp_path):
    dist = tmp_path / "dist"
    archives(project, dist)
    (dist / ".gitignore").write_text("*\n")
    release.verify_archives(project, dist, release.release_info(project))
    lines = (dist / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 2
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((dist / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("options,match", [
    ({"wheel_version": "2.2.0"}, "metadata"),
    ({"stale_wheel": True}, "stale content"),
    ({"stale_source": True}, "stale content"),
    ({"omit": "core/nested/helper.py"}, "runtime files"),
    ({"omit": "js/frontend.js"}, "runtime files"),
    ({"omit": "docs/releases.md"}, "missing"),
    ({"omit": "examples/extra_model_paths.yaml.example"}, "missing"),
    ({"omit": "scripts/check.py"}, "missing"),
    ({"omit": "tests/test_fixture.py"}, "missing"),
    ({"source_extra": ".env.production"}, "private files"),
    ({"source_extra": "../escaped"}, "unsafe path"),
    ({"source_extra": "./README.md"}, "unsafe path"),
    ({"source_extra": "docs//releases.md"}, "unsafe path"),
    ({"source_extra": "docs//"}, "unsafe path"),
    ({"source_extra": "C:/private.txt"}, "unsafe path"),
    ({"source_extra": "CORE/__init__.py"}, "collide"),
    ({"source_extra": "core/__init__.py."}, "unsafe path"),
    ({"source_extra": "docs /releases.md"}, "unsafe path"),
])
def test_invalid_artifacts_never_receive_checksums(project, tmp_path, options, match):
    dist = tmp_path / "dist"
    archives(project, dist, **options)
    with pytest.raises(ValueError, match=match):
        release.verify_archives(project, dist, release.release_info(project))
    assert not (dist / "SHA256SUMS").exists()


def test_old_versions_cannot_be_uploaded_from_mixed_dist_directory(project, tmp_path):
    dist = tmp_path / "dist"
    archives(project, dist)
    (dist / "old.whl").write_bytes(b"old")
    with pytest.raises(ValueError, match="dedicated release directory"):
        release.verify_archives(project, dist, release.release_info(project))


@pytest.fixture
def git_project(project):
    def git(*args):
        return subprocess.run(["git", "-C", str(project), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("config", "user.name", "Release fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("add", ".")
    git("commit", "-qm", "Fixture release")
    commit = git("rev-parse", "HEAD")
    git("tag", "-a", "v2.2.0rc1", "-m", "Fixture prerelease")
    return project, git, commit


def test_annotated_tag_keeps_its_own_identity_and_matches_checkout(git_project):
    project, git, commit = git_project
    tag_object = release.git_identity(project, "v2.2.0rc1", commit)
    assert tag_object == git("rev-parse", "refs/tags/v2.2.0rc1")
    assert tag_object != commit


def test_lightweight_tag_is_not_silently_accepted_as_release(git_project):
    project, git, commit = git_project
    git("tag", "v2.2.0rc2")
    with pytest.raises(ValueError, match="must be annotated"):
        release.git_identity(project, "v2.2.0rc2", commit)


def test_moved_annotated_tag_does_not_match_triggering_commit(git_project):
    project, git, commit = git_project
    git("commit", "--allow-empty", "-qm", "Different commit")
    git("tag", "-fa", "v2.2.0rc1", "-m", "Moved fixture tag")
    with pytest.raises(ValueError, match="tag does not point"):
        release.git_identity(project, "v2.2.0rc1", commit)


def test_checkout_of_another_commit_is_not_a_release(git_project):
    project, git, commit = git_project
    git("commit", "--allow-empty", "-qm", "Different checkout")
    with pytest.raises(ValueError, match="HEAD does not match"):
        release.git_identity(project, "v2.2.0rc1", commit)


def test_modified_tracked_source_is_not_a_release_snapshot(git_project):
    project, _, commit = git_project
    (project / "README.md").write_text("uncommitted modification")
    with pytest.raises(ValueError, match="tracked changes"):
        release.git_identity(project, "v2.2.0rc1", commit)
