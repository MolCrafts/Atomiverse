---
name: atomiverse-release
description: Cuts an Atomiverse release of the pure atomiverse wheel and sdist to PyPI by bumping the version on dev, merging dev into master through a pull request and tagging. Use when the operator asks to bump the version, rehearse or publish a release.
---

# atomiverse-release

What ships, and why the native extension does not, is in `docs/developer/release.md`.

## Steps

1. **Bump the version on `dev`.** Edit `__version__` in
   `python/src/atomiverse/__init__.py`, the single version source, and
   `project(Atomiverse VERSION ...)` in `CMakeLists.txt`; `.github/check.py versions`
   compares them.
2. **Verify CUDA** with `.github/check.py cuda` on a GPU host, or the job of the
   `atomiverse-cluster` skill. GitHub has no GPU.
3. **Open a pull request from `dev` to `master`.** It runs every check on every platform.
   Merge it when all are green.
4. **Tag `master` and push the tag**, after the operator confirms the remote of
   MolCrafts/Atomiverse:

   ```bash
   git tag -a vX.Y.Z -m "atomiverse X.Y.Z" master
   git push <remote> vX.Y.Z
   ```

5. **Publish.** There is no release workflow. Build from the tag with
   `python -m build python --outdir dist && twine check --strict dist/*`, upload the files
   in `dist/` to PyPI and create the GitHub release of the tag with the same files. The
   project `atomiverse` on PyPI needs an upload token of the maintainer who publishes.

## Done when

- the tag equals `v` + `__version__` and sits on `master`
- PyPI shows the version
