---
name: atomiverse-release
description: Cuts an Atomiverse release of the pure atomiverse wheel and sdist to PyPI by bumping the version on dev, merging into master and tagging. Use when the operator asks to bump the version, rehearse or publish a release.
---

# atomiverse-release

PyPI gets the pure `atomiverse` wheel and sdist; the native extension builds
from the matching tag. AGENTS.md `## Workflow` owns the procedure,
`docs/developer/release.md` the detail.

## Steps

1. **Bump the version on `dev`.** Edit `__version__` in
   `python/src/atomiverse/__init__.py`, the single version source, and keep
   `project(Atomiverse VERSION ...)` in `CMakeLists.txt` consistent.
2. **Verify fully.** Build and test with the `cpu-unit-all` preset and the
   GPU job (`.agents/skills/atomiverse-cluster/gpu_job.sh`); `python -m build python --outdir dist && twine check --strict dist/*` builds
   and checks the wheel and sdist.
3. **Merge into `master`.** Merge `dev` into `master`; never commit to
   `master` directly.
4. **Tag `master` and push the tag.** After the operator confirms the
   MolCrafts remote:

   ```bash
   git tag -a vX.Y.Z -m "atomiverse X.Y.Z" master
   git push <molcrafts-remote> vX.Y.Z
   ```

5. **Publish.** There is no release workflow: build from the tag with
   `python -m build python --outdir dist && twine check --strict dist/*`, upload the files in `dist/` to PyPI and
   create the GitHub release for the tag.

## Done when

- the tag equals `v` + `__version__` and sits on `master`
- PyPI shows the version
- `dev` and `master` agree on the released version
