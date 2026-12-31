---
name: atomiverse-release
description: >-
  Prepare an Atomiverse version bump, rehearse the pure Python wheel and sdist, or publish a
  verified tag to PyPI and GitHub. Use for release checks, packaging failures and explicit releases.
compatibility: >-
  Use an Atomiverse Git checkout, Python 3.12+, build and Twine. The example and CI checks use uv.
  CUDA checks need a GPU host. Publishing needs authorized upstream and registry access.
---

# Release Atomiverse

Run from the repository root. The branch rules are in `AGENTS.md`, "Development Workflow",
the contents of the packages in `docs/developer/release.md`. PyPI ships a pure
`py3-none-any` wheel and an sdist. The native extension builds locally from the
tag matching the installed version.

## Select the requested stopping point

| Request | Stop after |
| --- | --- |
| Check version consistency | Read the versions and run the version check |
| Bump to a specified version | Update the release version and its tests, then check consistency |
| Rehearse a release or diagnose packaging | Check local artifacts and report gates, leaving remotes and tags untouched |
| Publish a release | Verify each authorized remote step and report its result |

Do not infer a version increment or publication authority from a packaging
request. If the target version or remote is ambiguous, resolve it before
changing that target.

## Prepare and check a candidate

1. Check `git status --short --branch` and the intended commit. Prepare the bump
   on `dev` or open a PR against `dev` if you lack write access. Edit `__version__` in
   `python/src/atomiverse/__init__.py`, match the project
   version in `CMakeLists.txt`, and check the exact version
   asserted by `python/tests/test_pure_import.py`.
   Leave unrelated fixture versions and dynamic version discovery intact.
2. Run `python3 .github/check.py versions`. To check a proposed tag without
   creating it, substitute the intended version in
   `GITHUB_REF_TYPE=tag GITHUB_REF_NAME=vX.Y.Z python3 .github/check.py versions`.
   Expect exit status zero. A mismatch blocks tagging.
3. For a local rehearsal, build into a fresh directory. Run the same commands
   again from the verified tag for publication.

   ```bash
   out=$(mktemp -d) &&
     python -m build --installer uv python --outdir "$out" &&
     python -m twine check --strict "$out"/* &&
     ls -1 "$out"
   ```

   Using uv for build isolation works without `ensurepip`. If uv is unavailable
   and Python can create a pip environment, omit `--installer uv`.
   Expect exactly `atomiverse-X.Y.Z-py3-none-any.whl` and
   `atomiverse-X.Y.Z.tar.gz` with the target version. Reject native binaries,
   stale files and failed strict checks. Report the directory, filenames and
   build warnings separately. Twine checks the distributions and cannot detect
   build backend deprecations or CMake version detection warnings.
   For CI packaging checks use `python3 .github/check.py package`, which also
   exercises pure imports and the CLI. End a rehearsal here.

## Publish only when requested

1. Run `cmake --workflow --preset cpu-unit-all` for the CPU checks. Verify CUDA
   with `python3 .github/check.py cuda` on a GPU host or use the GPU job of
   skill `atomiverse-cluster`.
   Record the revision, compiler and version,
   configuration and results. Verify both fetch and push
   destinations of the chosen remote point to `MolCrafts/Atomiverse`. Check
   the local and remote tags and the PyPI version. If any already exists or
   a lookup fails, reconcile the state before writing. Never move a release tag.
2. Open a pull request from `dev` to `master`. Verify all required checks pass
   before merging. Obtain the approved merge commit from the merged PR.
   Check the full platform matrix on `master` and compare
   its full SHA with `git ls-remote --exit-code "$remote" refs/heads/master`.
   A local branch or cached remote-tracking ref may be stale.
3. In a clean checkout of that exact commit, set `remote`, `release_commit`
   and `version` to the verified remote name, approved SHA and version without
   the leading `v`. Run the preflight before creating any tag.

   ```bash
   test -n "${remote:?}" && test -n "${release_commit:?}" && test -n "${version:?}" &&
     status=$(git status --porcelain) && test -z "$status" &&
     head=$(git rev-parse HEAD) && test "$head" = "$release_commit" &&
     tip=$(git ls-remote --exit-code "$remote" refs/heads/master) &&
     test "${tip%%[[:space:]]*}" = "$release_commit" &&
     GITHUB_REF_TYPE=tag GITHUB_REF_NAME="v$version" python3 .github/check.py versions
   ```

   Stop on any failure. Create the annotated tag at the verified SHA with
   `git tag -a "v$version" -m "atomiverse $version" "$release_commit"`.
   Verify `git rev-parse "refs/tags/v$version^{commit}"` equals that SHA.
   Push only `git push "$remote" "refs/tags/v$version"`. Check that the
   `refs/tags/vX.Y.Z^{}` line of `git ls-remote --tags "$remote" "refs/tags/v$version*"`
   resolves to the same commit before continuing.
4. From a clean checkout of the tag, repeat the version and artifact checks
   above. Upload only those two checked files to PyPI and attach the same pair
   to the GitHub release for the tag. Publishing is manual. Use the publishing
   maintainer's authorized PyPI upload token for `atomiverse`. Keep credentials
   out of commands, logs and reports.
5. Verify the version on PyPI, both files on GitHub and the released version
   on both branches. Report the tag, commit, checks and verified URLs.
   On a partial or uncertain upload, check the registry before any further
   write and report what is still missing.

## Gotchas

- Never move or reuse a release tag, and PyPI never accepts the same version twice. A mistake
  after the upload needs a new version.
- The CLI refuses a checkout whose `__version__` differs from the installed package, so the
  tag, `CMakeLists.txt` and `__version__` must agree before anything is built.
