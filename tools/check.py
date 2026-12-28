#!/usr/bin/env python3
"""The checks of Atomiverse. ``.github/ci.toml`` says when each one runs.

    python3 tools/check.py cpp python    # several; they share one build

``cpp`` and ``python`` build incrementally in ``build/check``, with the molpy
commit that ``.github/ci.toml`` names (kept in ``~/.cache/atomiverse-check``). They
need uv, git, cargo and CMake, and the packages of ``tools/ci-setup.sh``.
"""

from __future__ import annotations

import ast
import contextlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build/check"
VENV = WORK / "venv"
PYTHON = VENV / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
TIMEOUT = "10"  # seconds of one unit test (AGENTS.md, Testing)


def run(*command: object, **options) -> None:
    print("+", *command, flush=True)
    subprocess.run([str(c) for c in command], cwd=ROOT, check=True, **options)


def toml(path: str) -> dict:
    return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))


def jobs() -> int:
    return int(os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or cores())


def cores() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 2


def molpy_commit() -> str:
    return toml(".github/ci.toml")["env"]["MOLPY_COMMIT"]


def rust() -> str:
    return toml("rust-toolchain.toml")["toolchain"]["channel"]


def molpy_cache() -> Path:
    """One place per host, molpy commit and Rust: molpy's source and wheel, for every worktree."""
    root = os.environ.get("ATV_CHECK_CACHE") or Path.home() / ".cache/atomiverse-check"
    return Path(root) / f"{molpy_commit()[:12]}-rust-{rust()}"


@contextlib.contextmanager
def only_one(directory: Path):
    """Two worktrees that need the same molpy build it once: the second one waits."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("w") as handle:
        if platform.system() != "Windows":
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def environment() -> None:
    """The Python environment of the checks: every dependency, not the two projects."""
    os.environ["UV_PYTHON"] = (ROOT / "python/.python-version").read_text(encoding="utf-8").strip()
    if not PYTHON.exists():
        run("uv", "venv", "--quiet", VENV)
    project = "python/pyproject.toml"
    extras = [f"--extra={name}" for name in ("dev", "native", "docs")]
    # molpy itself comes from the checkout; this only brings its dependencies.
    run("uv", "pip", "install", "--quiet", "--python", PYTHON, "-r", project, *extras,
        "--group", f"{project}:ci", "--no-sources-package", "molcrafts-molpy")


def install(*wheels: Path) -> None:
    run("uv", "pip", "install", "--quiet", "--python", PYTHON, "--no-deps", "--reinstall", *wheels)


def only(directory: Path, pattern: str) -> Path:
    (found,) = directory.glob(pattern)
    return found


def molpy_wheel() -> Path:
    """Install molpy at MOLPY_COMMIT, built once with the command Atomiverse gives its users."""
    environment()
    sys.path.insert(0, str(ROOT / "python/src"))
    from atomiverse.cli.build import build_env, build_molpy_wheel_command

    cache = molpy_cache()
    source, out, target = cache / "molpy", cache / "wheel", cache / "target"
    with only_one(cache):
        if not list(out.glob("dist/molcrafts_molpy-*.whl")):
            shutil.rmtree(source, ignore_errors=True)
            run("git", "init", "--quiet", source)
            run("git", "-C", source, "fetch", "--quiet", "--depth", "1",
                "https://github.com/MolCrafts/molpy", molpy_commit())
            run("git", "-C", source, "checkout", "--quiet", "FETCH_HEAD")
            command = build_molpy_wheel_command(ROOT, out, molpy_root=source, python=str(PYTHON))
            run(*command, env=tool_path(build_env(jobs())) | {"CARGO_TARGET_DIR": str(target)})
            shutil.rmtree(target, ignore_errors=True)
    wheel = only(out / "dist", "molcrafts_molpy-*.whl")
    install(wheel)
    return wheel


def tool_path(env: dict[str, str]) -> dict[str, str]:
    env["PATH"] = os.pathsep.join([str(PYTHON.parent), env.get("PATH", "")])
    return env


built: set[str] = set()


def native(kind: str = "cpu") -> Path:
    """Build and install the native wheel; its CMake tree also holds the unit tests."""
    build = WORK / kind
    if kind in built:
        return build / "cmake"
    os.environ["ATV_MOLPY_PATH"] = str(molpy_cache() / "molpy")
    if platform.system() == "Darwin":
        prefixes = [
            subprocess.check_output(["brew", "--prefix", name], text=True).strip()
            for name in ("libomp", "openblas", "fftw")
        ]
        os.environ["CMAKE_PREFIX_PATH"] = os.pathsep.join(prefixes)
    molpy_wheel()
    from atomiverse.cli.build import build_env, build_wheel_command, run_config
    from atomiverse.cli.build import BuildState, state_file_in_build
    from atomiverse.cli.config import PRODUCT_MODULES, InstallConfig
    from atomiverse.cli.source import resolve_source

    products = "OFF" if kind == "hf" else "ON"
    modules = {name: name not in ("cuda", "hip") or name == kind for name in PRODUCT_MODULES}
    config = InstallConfig(
        modules={"hf": True, "evaluate": True} if kind == "hf" else modules,
        options={"mpi": False, "real_storage": "double", "real_work": "double", "id_size": "bigbig"},
        unbound={
            "ATV_BUILD_ANALYSIS": products,
            "ATV_BUILD_IO": "ON",
            "ATV_BUILD_KOKKOS": "OFF",
            "ATV_BUILD_LAUNCHER": "OFF",
            "ATV_BUILD_XC_ORACLE": "OFF",
            "ATV_BUILD_TESTS": products,
            "ATV_BUILD_EXAMPLES": products,
            "ATV_BUILD_BENCHMARKS": products,
            "ATV_TEST_TIMEOUT_SECONDS": TIMEOUT,
            "ATV_TEST_OMP_THREADS": "1",
            "CMAKE_BUILD_WITH_INSTALL_RPATH": "ON",
            "BLA_VENDOR": "OpenBLAS",
            "CMAKE_CXX_COMPILER_LAUNCHER": shutil.which("ccache") or "",
            "Rust_TOOLCHAIN": rust(),
            "CORROSION_TOOLS_RUST_TOOLCHAIN": rust(),
        },
    )
    run_config(config, resolve_source(str(ROOT)), build_dir=build)
    defines = BuildState.load(state_file_in_build(build)).defines
    shutil.rmtree(build / "dist", ignore_errors=True)
    command = build_wheel_command(ROOT / "python", build, defines, python=str(PYTHON))
    if kind == "hf":
        # The benchmark receipt attests the exact bytes of the built binary.
        command += ["-C", "install.strip=false"]
    run(*command, env=tool_path(build_env(jobs())))
    install(only(build / "dist", "atomiverse-*.whl"))
    built.add(kind)
    return build / "cmake"


def ctest(tree: Path, *selection: str) -> None:
    # Every test runs one thread. Leave cores free, so that a loaded machine does
    # not turn the time limit of a test into a failure.
    run("ctest", "--test-dir", tree, "--no-tests=error", "--output-on-failure",
        "--timeout", TIMEOUT, "-j", max(1, jobs() // 2 if jobs() > 8 else jobs()), *selection)


def check_versions() -> None:
    """The Python package and CMake carry one version."""
    tree = ast.parse((ROOT / "python/src/atomiverse/__init__.py").read_text(encoding="utf-8"))
    version = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "__version__"
    )
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    if set(re.findall(r"project\(Atomiverse\s+VERSION\s+([^\s)]+)", cmake)) != {version}:
        sys.exit(f"CMakeLists.txt and python/src/atomiverse/__init__.py must both say {version}")
    if os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ["GITHUB_REF_NAME"] != f"v{version}":
        sys.exit(f"the release tag must be v{version}")


def check_cpp() -> None:
    ctest(native(), "-LE", "mpi|regression|cuda")


def check_python() -> None:
    native()
    run(PYTHON, "-I", "-c", "from atomiverse._binding import require_cpp; require_cpp()")
    run(PYTHON, "-m", "pytest", "python/tests", "-q")


def check_regressions() -> None:
    """The laws of physics, end to end (regressions/README.md)."""
    native()
    run(PYTHON, "-m", "pytest", "regressions", "-q")


def check_docs() -> None:
    molpy_wheel()
    run(PYTHON, "-m", "zensical", "build", "--clean", "--strict")


def check_package() -> None:
    """The pure wheel and the sdist that users get, and the benchmark framework on it."""
    molpy_wheel()
    out = WORK / "package"
    shutil.rmtree(out, ignore_errors=True)
    run(PYTHON, "-m", "build", "python", "--no-isolation", "--outdir", out)
    run(PYTHON, "-m", "twine", "check", "--strict", *out.iterdir())
    install(only(out, "atomiverse-*.whl"))
    run(PYTHON, "-m", "pytest", "python/tests/test_pure_import.py",
        "python/tests/test_install_cli.py", "-q")
    if platform.system() != "Windows":
        run(PYTHON, "-m", "pytest", "tests/benchmarks", "-q")


def check_cuda() -> None:
    """Needs a CUDA toolkit and a GPU; GitHub has neither."""
    ctest(native("cuda"), "-L", "cuda")


def check_benchmark_hf() -> None:
    """The Hartree-Fock campaign against PySCF (benchmarks/README.md)."""
    tree = native("hf")
    run("uv", "pip", "install", "--quiet", "--python", PYTHON, "-r", "python/pyproject.toml",
        "--extra=benchmark", "--no-sources-package", "molcrafts-molpy")
    install(only(molpy_cache() / "wheel/dist", "*.whl"), only(WORK / "hf/dist", "*.whl"))
    receipt, results = "build/hf-build-receipt.json", "build/hf-benchmark-results"
    run(PYTHON, "-m", "benchmarks", "attest-build", "--build-dir", tree, "--jobs", jobs(),
        "--out", receipt)
    run(PYTHON, "-m", "pytest", "tests/benchmarks", "python/tests/test_hf_bindings.py", "-q")
    methods = [
        argument
        for name in ("rhf", "uhf", "rohf", "ghf", "rks", "uks", "rmp2", "rmp3")
        for argument in ("--method", name)
    ]
    run(PYTHON, "-m", "benchmarks", "run", "--tier", os.environ.get("BENCHMARK_TIER", "smoke"),
        "--threads", 1, *methods, "--repeats", 1, "--warmup", 0, "--timeout", 600,
        "--build-receipt", receipt, "--out", results)
    run(PYTHON, "-m", "benchmarks", "report", "--input", f"{results}/results.json", "--out", results)
    run(PYTHON.parent / "molci", "validate-snapshot", f"{results}/snapshots/benchmark.json")


CHECKS = {
    name.removeprefix("check_").replace("_", "-"): value
    for name, value in list(globals().items())
    if name.startswith("check_")
}


def main(names: list[str]) -> None:
    if not names or set(names) - set(CHECKS):
        sys.exit(f"usage: tools/check.py {{{','.join(CHECKS)}}}...")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    # molpy's wheel and the C++ bridge exchange frames only when one Rust built both;
    # molpy's own rust-toolchain.toml would choose another for the wheel.
    os.environ["RUSTUP_TOOLCHAIN"] = rust()
    # molpy's release profile (LTO, one codegen unit) is for the published wheel.
    os.environ.update(CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16")
    os.environ.setdefault("CCACHE_BASEDIR", str(ROOT))
    for name in names:
        CHECKS[name]()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
