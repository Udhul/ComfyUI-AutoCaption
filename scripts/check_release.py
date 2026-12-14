"""Verify release versions and built archives without importing ComfyUI or models."""

import argparse
from email.parser import Parser
import hashlib
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 development environments.
    import tomli as tomllib


VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:(a|b|rc)(0|[1-9][0-9]*)|\.dev(0|[1-9][0-9]*))?")


def release_info(project, tag=None):
    """Use one exact canonical version for Python metadata and Git tags."""
    with (project / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream)["project"]
    version = metadata["version"]
    match = VERSION.fullmatch(version) if isinstance(version, str) else None
    if not match:
        raise ValueError("Use X.Y.Z, X.Y.ZaN, X.Y.ZbN, X.Y.ZrcN, or X.Y.Z.devN as the version.")
    expected = "v" + version
    if tag is not None and tag != expected:
        raise ValueError(f"Tag {tag!r} does not match pyproject.toml version; expected {expected}.")
    return {"name": metadata["name"], "version": version, "tag": expected,
            "prerelease": bool(match.group(4) or match.group(6))}


def git_identity(project, tag, commit):
    """Bind an annotated tag and clean checkout to the triggering commit."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", commit):
        raise ValueError("Expected a full release commit SHA.")

    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(project), *args], check=True,
                                  capture_output=True, text=True).stdout.strip()
        except subprocess.CalledProcessError:
            raise ValueError("Cannot resolve the release tag and commit in this checkout.") from None

    ref = "refs/tags/" + tag
    if git("cat-file", "-t", ref) != "tag":
        raise ValueError("Release tags must be annotated; a lightweight tag is not a release snapshot.")
    expected = commit.lower()
    if git("rev-parse", "--verify", ref + "^{commit}") != expected:
        raise ValueError("The annotated release tag does not point to the triggering commit.")
    if git("rev-parse", "--verify", "HEAD") != expected:
        raise ValueError("The release checkout HEAD does not match the triggering commit.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("The release checkout contains tracked changes.")
    return git("rev-parse", "--verify", ref)


def source_files(project):
    """Runtime and source assets that must survive packaging unchanged."""
    runtime = {Path("__init__.py"), Path("lms_config.ini")}
    for directory, pattern in (("core", "*.py"), ("nodes", "*.py"), ("js", "*.js")):
        runtime.update(path.relative_to(project) for path in (project / directory).rglob(pattern))
    source = runtime | {Path(name) for name in (
        "AGENTS.md", "README.md", "pyproject.toml", "requirements.txt", "MANIFEST.in", "test-with-comfy.sh",
    )}
    for directory in ("docs", "examples", "scripts", "tests"):
        source.update(path.relative_to(project) for path in (project / directory).rglob("*")
                      if path.is_file() and path.suffix in {".md", ".png", ".json", ".py", ".sh", ".mjs", ".example"})
    return runtime, source


def _names(names):
    names = list(names)
    if len(names) != len(set(names)):
        raise ValueError("Archive contains duplicate paths.")
    portable = set()
    for name in names:
        path = PurePosixPath(name)
        parts = path.parts
        # Extractors normalize ./ and repeated slashes, so raw-name uniqueness
        # alone cannot prevent a second member from replacing a verified file.
        canonical = name[:-1] if name.endswith("/") else name
        if (not parts or name.startswith("/") or ".." in parts or "\\" in name or ":" in name
                or canonical != path.as_posix() or any(part.endswith((".", " ")) for part in parts)):
            raise ValueError("Archive contains an unsafe path.")
        key = canonical.casefold()
        if key in portable:
            raise ValueError("Archive contains paths that collide on case-insensitive filesystems.")
        portable.add(key)
        if any(part in {".git", "work", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".aws", ".codex", ".agents", ".env"}
               or part.startswith(".env.") for part in parts):
            raise ValueError("Archive contains development artifacts or private files.")
    return set(names)


def _metadata(data, info):
    metadata = Parser().parsestr(data.decode("utf-8"))
    def normalize(value):
        return re.sub(r"[-_.]+", "-", value).lower()
    if normalize(metadata.get("Name", "")) != normalize(info["name"]) or metadata.get("Version") != info["version"]:
        raise ValueError("Built distribution metadata does not match pyproject.toml.")


def verify_archives(project, dist, info):
    """Compare packaged bytes with the checkout, then write artifact checksums."""
    name = re.sub(r"[-_.]+", "_", info["name"])
    stem = f"{name}-{info['version']}"
    wheel, source = dist / f"{stem}-py3-none-any.whl", dist / f"{stem}.tar.gz"
    expected = {wheel.name, source.name}
    # uv writes an output-directory .gitignore; it is not a release artifact.
    if {path.name for path in dist.iterdir()} - {"SHA256SUMS", ".gitignore"} != expected:
        raise ValueError("Use a dedicated release directory containing exactly this version's wheel and source archive.")
    runtime, sources = source_files(project)
    with zipfile.ZipFile(wheel) as archive:
        names = _names(archive.namelist())
        _metadata(archive.read(f"{stem}.dist-info/METADATA"), info)
        expected_runtime = {"comfyui_autocaption/" + path.as_posix() for path in runtime}
        actual_runtime = {path for path in names if path.startswith("comfyui_autocaption/") and not path.endswith("/")}
        if actual_runtime != expected_runtime:
            raise ValueError("Wheel runtime files do not match the source modules and frontend assets.")
        for path in runtime:
            if archive.read("comfyui_autocaption/" + path.as_posix()) != (project / path).read_bytes():
                raise ValueError(f"Wheel contains stale content: {path}.")
    with tarfile.open(source) as archive:
        names = _names(archive.getnames())
        if any(not (item.isfile() or item.isdir()) for item in archive.getmembers()):
            raise ValueError("Source archive contains unsupported links or special files.")
        _metadata(archive.extractfile(f"{stem}/PKG-INFO").read(), info)
        for path in sources:
            member = f"{stem}/{path.as_posix()}"
            if member not in names or archive.extractfile(member).read() != (project / path).read_bytes():
                raise ValueError(f"Source archive is missing or has stale content: {path}.")
    checksums = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in (wheel, source))
    (dist / "SHA256SUMS").write_text(checksums, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Require this exact release tag/version.")
    parser.add_argument("--commit", help="Verify annotated tag, HEAD, and clean tracked files against this full commit SHA.")
    parser.add_argument("--dist", type=Path, help="Verify wheel/sdist in this dedicated directory and write SHA256SUMS.")
    parser.add_argument("--github-output", type=Path, help="Append validated version/tag/prerelease outputs for GitHub Actions.")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    try:
        info = release_info(project, args.tag)
        if args.commit:
            info["tag_object"] = git_identity(project, info["tag"], args.commit)
        if args.dist:
            verify_archives(project, args.dist, info)
        if args.github_output:
            with args.github_output.open("a", encoding="utf-8") as output:
                output.write(f"version={info['version']}\ntag={info['tag']}\nprerelease={str(info['prerelease']).lower()}\n")
                if "tag_object" in info:
                    output.write(f"tag_object={info['tag_object']}\n")
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Release check failed: {exc}\n")
    print(f"Verified {info['tag']} ({'prerelease' if info['prerelease'] else 'stable'}).")


if __name__ == "__main__":
    main()
