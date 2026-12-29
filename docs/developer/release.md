# Releasing the Python package

What ships, how a release is cut, and why the native extension is not on
PyPI.

## What ships

PyPI carries one distribution, `atomiverse`, as an **sdist plus a pure
`py3-none-any` wheel** built from `python/`. It holds the Python API, the
`python -m atomiverse` CLI and no compiled code (`wheel.cmake = false` in
`python/pyproject.toml`).

The C++ extension `_atomiverse` is built on the user's machine from the
**git tag matching the installed version**:

| Stage | Runs | Result |
|---|---|---|
| `config` | resolves modules → `ATV_*` defines, records `<build>/atomiverse_cli_state.json` | nothing compiled |
| `compile` | `pip wheel <src>/python --no-build-isolation -C wheel.cmake=true -C build-dir=<build>/cmake -C cmake.define.…`, then `pip wheel <ATV_MOLPY_PATH>/molpy --no-build-isolation` with `CARGO_TARGET_DIR=<build>/molpy-target` | the native wheel and a molpy wheel in `<build>/dist/` |
| `install` | `pip install --force-reinstall --no-deps <wheel> <molpy-wheel>` | the native wheel replaces the pure one; the local molpy wheel replaces the installed one |

Build the molpy wheel and the `molcxx` bridge from the same local molpy
checkout selected by `ATV_MOLPY_PATH` (default `../molpy`). Capsule
validation remains required. CI builds against `MOLPY_COMMIT` from
`.github/ci.toml`.

Because pip installs the native wheel, `_atomiverse*.so`, the type stub
`_atomiverse.pyi` that nanobind's `stubgen` writes from it, and the
`_build_info.json` CMake writes beside it are RECORD-tracked files of the
distribution: `pip uninstall` removes them and a `pip install -U` replaces
them. Nothing is copied into site-packages behind pip's back. The only
file the CLI writes outside the build tree is the per-environment pointer
`<sys.prefix>/share/atomiverse/active_build.json`.

Every product module is passed explicitly ON or OFF, so a native wheel
contains exactly the modules the user listed plus their DAG closure;
`python/pyproject.toml` fixes only the non-product switches
(`ATV_BUILD_PYTHON=ON`, tests/benchmarks/examples OFF).

### Why not prebuilt native wheels

The extension links BLAS/LAPACK, FFTW, optionally MPI and CUDA, the Rust
molpy static library, and is compiled with `-march=native` for the SCF ERI
kernels. A single manylinux binary would have to drop `-march=native` and
freeze one module set; building from the tag keeps the user's module choice
and full CPU speed. Revisit if a CPU-only, fixed-module, portable-ISA wheel
is wanted for quick starts.

## Version

The single source is `__version__` in `python/src/atomiverse/__init__.py`;
`pyproject.toml` reads it through scikit-build-core's regex provider. The
CLI's version lock (`config` refuses a checkout whose `__version__` differs
from the installed package) depends on this being the only copy.

## Cutting a release

The steps are in the
[`atomiverse-release` skill](https://github.com/MolCrafts/Atomiverse/blob/dev/.agents/skills/atomiverse-release/SKILL.md):
bump the version on `dev`, bring `dev` into `master` with a pull request, tag `master`,
build from the tag and upload by hand.

## Checking a release locally

Run from the repository root with Python 3.12+, build, Twine and uv.
Use a fresh directory for each build so files from older versions cannot
enter the release. Local checks do not require a tag or an upload.

```bash
python3 .github/check.py versions &&
  out=$(mktemp -d) &&
  python -m build --installer uv python --outdir "$out" &&
  python -m twine check --strict "$out"/* &&
  ls -1 "$out"
```

Expect only `atomiverse-X.Y.Z-py3-none-any.whl` and `atomiverse-X.Y.Z.tar.gz`
for the checked version. Investigate build warnings separately from Twine's
metadata check.
