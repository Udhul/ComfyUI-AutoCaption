"""Verify release identity against a local Git repository."""

import importlib.util
from pathlib import Path
import subprocess

import pytest


spec = importlib.util.spec_from_file_location("check_release", Path(__file__).resolve().parents[1] / "scripts/check_release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)

@pytest.fixture
def git_project(tmp_path):
    project = tmp_path
    (project / "README.md").write_text("fixture")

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


def test_modified_tracked_source_is_not_a_release_snapshot(git_project):
    project, _, commit = git_project
    (project / "README.md").write_text("uncommitted modification")
    with pytest.raises(ValueError, match="tracked changes"):
        release.git_identity(project, "v2.2.0rc1", commit)
