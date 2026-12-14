# Releases and experiments

`pyproject.toml` owns the version. Git tags use that exact version with a `v`
prefix. Tags are annotated, immutable snapshots; never move an existing release
tag or replace its published files.

| Channel | Version / tag example | GitHub behavior |
| --- | --- | --- |
| Stable | `2.2.0` / `v2.2.0` | Must already be merged into the default branch; normal release |
| Alpha / beta | `2.2.0a1` / `v2.2.0a1`, `2.2.0b1` / `v2.2.0b1` | Prerelease, never Latest |
| Release candidate | `2.2.0rc1` / `v2.2.0rc1` | Prerelease, never Latest |
| Development preview | `2.2.0.dev1` / `v2.2.0.dev1` | Prerelease, never Latest |

Use short-lived `experiments/<topic>` branches for unproven behavior. Keep
experimental nodes out of stable registration until their API, workflow use,
and failure handling are supported. Promote through ordinary review and tests;
a successful experiment does not bypass release checks. Branch CI artifacts are
identified by commit SHA and are not GitHub Releases.

## Prepare a release

1. Update the version and owning documentation. Record concrete changes and
   validation limits in the tag annotation; do not claim model/GPU testing that
   was not performed.
2. Run the [development checks](development.md), then build into a fresh directory:

   ```sh
   uv build --out-dir work/release
   python scripts/check_release.py --tag v2.2.0 --dist work/release
   ```

   Use the development environment's Python. The checker validates version/tag
   identity, archive metadata and source contents, and
   writes `SHA256SUMS`. Use the intended version instead of the example above.
3. Commit the reviewed tree. Merge stable work into the remote default branch
   before tagging. Create an annotated tag on that exact commit, for example
   `git tag -a v2.2.0 -F work/release-notes.txt`, then push only that tag with
   `git push origin refs/tags/v2.2.0`.

Pushing a version tag runs the Release workflow: validate annotation/version,
the tag's peeled commit, checkout HEAD, and stable ancestry; run CPU tests and
real ComfyUI fixtures; build/verify artifacts; then publish the wheel, source
archive, and checksums. Checkout uses the full tag ref to preserve its annotation;
`check_release.py --commit` binds that tag and the clean checkout to the triggering
commit. Only the final publishing
job has repository-write permission. Tag notes become release notes. Prereleases
are explicitly excluded from Latest; GitHub selects Latest among normal releases.
Existing releases are never silently overwritten. A failed publication may leave
a draft; inspect it before retrying instead of force-moving its tag.
If validation fails, keep the tag unchanged and fix the next candidate, such as
`2.2.0rc2` after `2.2.0rc1`. Rerun the same tag only for transient infrastructure
failures that need no source changes.
Both branch and release CI test Python 3.10 and 3.12; release publication waits
for both. One job builds the platform-independent distribution.

## Distribution boundaries

For normal ComfyUI installation, use a source checkout or extract the source
archive under `ComfyUI/custom_nodes/ComfyUI-AutoCaption`, with `__init__.py`
directly inside that directory. Install `requirements.txt` using ComfyUI's Python
and restart ComfyUI; see the [installation guide](../README.md#install). A wheel
installed into Python's site-packages alone does not register custom nodes.

GitHub releases do not publish to PyPI or Comfy Registry. Registry publication
needs a project license chosen by its owner, a registered PublisherId, and a
registry publishing credential. Those are not currently configured and must not
be invented from a GitHub username. Private repository access still governs
access to its releases and Actions artifacts.

References: [Python version rules](https://packaging.python.org/en/latest/specifications/version-specifiers/),
[GitHub release CLI](https://cli.github.com/manual/gh_release_create),
[workflow token permissions](https://docs.github.com/en/actions/tutorials/authenticate-with-github_token),
[Comfy Registry publication](https://docs.comfy.org/registry/publishing).
