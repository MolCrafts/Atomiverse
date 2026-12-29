#!/usr/bin/env python3
"""The checks of Atomiverse. ``.github/ci.toml`` says when each one runs.

    python3 .github/check.py cpp python    # several; they share one build

``cpp`` and ``python`` build incrementally in ``build/check``, with the molpy
commit that ``.github/ci.toml`` names (kept in ``~/.cache/atomiverse-check``). They
need uv, git, cargo and CMake, and the packages that ``.github/ci.toml`` installs.
"""

from __future__ import annotations

import ast
import contextlib
import itertools
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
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
    run(
        "uv",
        "pip",
        "install",
        "--quiet",
        "--python",
        PYTHON,
        "-r",
        project,
        *extras,
        "--group",
        f"{project}:ci",
        "--no-sources-package",
        "molcrafts-molpy",
    )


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
            run(
                "git",
                "-C",
                source,
                "fetch",
                "--quiet",
                "--depth",
                "1",
                "https://github.com/MolCrafts/molpy",
                molpy_commit(),
            )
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


def configuration(kind: str) -> dict[str, str]:
    """The CMake definitions of a build in ``build/check/<kind>``."""
    os.environ["ATV_MOLPY_PATH"] = str(molpy_cache() / "molpy")
    if platform.system() == "Darwin":
        prefixes = [
            subprocess.check_output(["brew", "--prefix", name], text=True).strip()
            for name in ("libomp", "openblas", "fftw")
        ]
        os.environ["CMAKE_PREFIX_PATH"] = os.pathsep.join(prefixes)
    molpy_wheel()
    from atomiverse.cli.build import BuildState, run_config, state_file_in_build
    from atomiverse.cli.config import PRODUCT_MODULES, InstallConfig
    from atomiverse.cli.source import resolve_source

    modules = {name: name not in ("cuda", "hip") or name == kind for name in PRODUCT_MODULES}
    config = InstallConfig(
        modules=modules,
        options={"mpi": False, "real_storage": "double", "real_work": "double", "id_size": "bigbig"},
        unbound={
            "ATV_BUILD_ANALYSIS": "ON",
            "ATV_BUILD_IO": "ON",
            "ATV_BUILD_KOKKOS": "OFF",
            "ATV_BUILD_LAUNCHER": "OFF",
            "ATV_BUILD_XC_ORACLE": "OFF",
            "ATV_BUILD_TESTS": "ON",
            "ATV_BUILD_EXAMPLES": "ON",
            "ATV_BUILD_BENCHMARKS": "ON",
            "ATV_TEST_TIMEOUT_SECONDS": TIMEOUT,
            "ATV_TEST_OMP_THREADS": "1",
            "ATV_WARNINGS_AS_ERRORS": "ON",
            "CMAKE_BUILD_WITH_INSTALL_RPATH": "ON",
            "CMAKE_EXPORT_COMPILE_COMMANDS": "ON",
            "BLA_VENDOR": "OpenBLAS",
            "CMAKE_CXX_COMPILER_LAUNCHER": shutil.which("ccache") or "",
            "Rust_TOOLCHAIN": rust(),
            "CORROSION_TOOLS_RUST_TOOLCHAIN": rust(),
        },
    )
    build = WORK / kind
    run_config(config, resolve_source(str(ROOT)), build_dir=build)
    return BuildState.load(state_file_in_build(build)).defines


def ships(wheel: Path, *names: str) -> None:
    """Stop unless the wheel holds these files of the package."""
    with zipfile.ZipFile(wheel) as archive:
        missing = {f"atomiverse/{name}" for name in names} - set(archive.namelist())
    if missing:
        sys.exit(f"{wheel.name} lacks {', '.join(sorted(missing))}")


def native(kind: str = "cpu") -> Path:
    """Build and install the native wheel; its CMake tree also holds the unit tests."""
    build = WORK / kind
    if kind in built:
        return build / "cmake"
    defines = configuration(kind)
    from atomiverse.cli.build import build_env, build_wheel_command

    shutil.rmtree(build / "dist", ignore_errors=True)
    command = build_wheel_command(ROOT / "python", build, defines, python=str(PYTHON))
    run(*command, env=tool_path(build_env(jobs())))
    wheel = only(build / "dist", "atomiverse-*.whl")
    ships(wheel, "py.typed", "_atomiverse.pyi")
    install(wheel)
    built.add(kind)
    return build / "cmake"


def ctest(tree: Path, *selection: str, timeout: str = TIMEOUT) -> None:
    # Every test runs one thread. Leave cores free, so that a loaded machine does
    # not turn the time limit of a test into a failure.
    run(
        "ctest",
        "--test-dir",
        tree,
        "--no-tests=error",
        "--output-on-failure",
        "--timeout",
        timeout,
        "-j",
        max(1, jobs() // 2 if jobs() > 8 else jobs()),
        *selection,
    )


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
    same_tool_versions()
    if os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ["GITHUB_REF_NAME"] != f"v{version}":
        sys.exit(f"the release tag must be v{version}")


def same_tool_versions() -> None:
    """One version of each linter: the commit hooks, the checks and the development image."""
    hooks = dict(
        re.findall(r"repo: \S*/(\S+)\n\s+rev: \w+\s+# v?(\S+)", (ROOT / ".pre-commit-config.yaml").read_text())
    )
    names = {"mirrors-clang-format": "clang-format", "ruff-pre-commit": "ruff", "gersemi-pre-commit": "gersemi"}
    wanted = {names.get(name, name): version for name, version in hooks.items() if name != "pre-commit-hooks"}
    wanted["clang-tidy"] = wanted["clang-format"]
    image = dict(re.findall(r"([\w-]+)==([\w.]+)", (ROOT / "benchmarks/framework/devbox/Dockerfile").read_text()))
    group = dict(item.split("==") for item in toml("python/pyproject.toml")["dependency-groups"]["ci"] if "==" in item)
    for place, versions in (("devbox/Dockerfile", image), ("python/pyproject.toml", group)):
        for name in wanted.keys() & versions.keys():
            if versions[name] != wanted[name]:
                sys.exit(f"{place} has {name} {versions[name]}, .pre-commit-config.yaml has {wanted[name]}")


def tidy(tree: Path, files: list[str], lines: dict[str, list[list[int]]] | None = None) -> None:
    """clang-tidy with .clang-tidy; every finding is an error. ``lines`` limits it to changed lines."""
    command = [PYTHON.with_name("clang-tidy"), "-p", tree, "--quiet", "--warnings-as-errors=*"]
    # clang-tidy brings the headers of its own clang, which has no omp.h: use the one of the compiler.
    header = Path(subprocess.check_output(["c++", "-print-file-name=include/omp.h"], text=True).strip())
    if header.is_file():
        openmp = WORK / "openmp"
        openmp.mkdir(exist_ok=True)
        (openmp / "omp.h").unlink(missing_ok=True)
        (openmp / "omp.h").symlink_to(header)
        command.append(f"--extra-arg=-isystem{openmp}")
    if lines is not None:
        command.append("--line-filter=" + json.dumps([{"name": name, "lines": at} for name, at in lines.items()]))

    def one(file: str) -> tuple[int, str]:
        done = subprocess.run([*map(str, command), file], check=False, cwd=ROOT, capture_output=True, text=True)
        return done.returncode, done.stdout or done.stderr

    print(f"+ clang-tidy on {len(files)} files", flush=True)
    failed = 0
    with ThreadPoolExecutor(jobs()) as pool:
        for code, output in pool.map(one, files):
            if code:
                failed += 1
                print(output, flush=True)
    if failed:
        sys.exit(f"clang-tidy: findings in {failed} files")


def sources(tree: Path) -> list[str]:
    """The C++ files of this repository that the tree compiles."""
    commands = json.loads((tree / "compile_commands.json").read_text(encoding="utf-8"))
    files = {Path(entry["file"]).resolve() for entry in commands}
    return sorted(str(f) for f in files if f.suffix == ".cpp" and f.is_relative_to(ROOT) and WORK not in f.parents)


def check_tidy() -> None:
    """clang-tidy on every C++ file."""
    tree = native()
    tidy(tree, sources(tree))


def host_side(tree: Path) -> Path:
    """The compile database of the CUDA sources for clang, which reads their host side.

    CMake writes the command line of nvcc. Clang takes its definitions and include paths.
    """
    toolkit = Path(shutil.which("nvcc") or sys.exit("tidy-cuda needs nvcc on PATH")).resolve().parents[1]
    fixed = ["-std=c++20", "-fPIC", "-fopenmp", "-x", "cuda", "--cuda-host-only", f"--cuda-path={toolkit}"]
    fixed += ["-isystem", f"{toolkit}/include", "-isystem", f"{toolkit}/include/cccl", "-Wno-unknown-cuda-version"]
    entries = []
    for entry in json.loads((tree / "compile_commands.json").read_text(encoding="utf-8")):
        file = Path(entry["file"]).resolve()
        if file.suffix != ".cu" or not file.is_relative_to(ROOT) or WORK in file.parents:
            continue
        words = shlex.split(entry["command"])
        kept = [word for word in words if word.startswith(("-D", "-I"))]
        for flag, path in itertools.pairwise(words):
            if flag == "-isystem" and not Path(path).resolve().is_relative_to(toolkit):
                kept += [flag, path]
        entries.append({"directory": entry["directory"], "file": str(file), "arguments": ["clang++", *kept, *fixed]})
        entries[-1]["arguments"] += ["-c", str(file)]
    database = WORK / "tidy-cuda"
    database.mkdir(exist_ok=True)
    (database / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")
    return database


def check_tidy_cuda() -> None:
    """clang-tidy on every CUDA file. Needs the CUDA toolkit, but no GPU."""
    database = host_side(native("cuda"))
    entries = json.loads((database / "compile_commands.json").read_text(encoding="utf-8"))
    tidy(database, sorted({entry["file"] for entry in entries}))


def changed_lines() -> dict[str, list[list[int]]]:
    """File → line ranges that the push (or this branch, outside a push) changes."""
    base = (
        os.environ.get("PRE_COMMIT_FROM_REF")
        or subprocess.check_output(["git", "merge-base", "HEAD", "origin/dev"], cwd=ROOT, text=True).strip()
    )
    head = os.environ.get("PRE_COMMIT_TO_REF") or "HEAD"
    command = ["git", "diff", "-U0", "--no-color", "--no-ext-diff", base, head, "--", "*.cpp", "*.h"]
    changed: dict[str, list[list[int]]] = {}
    name = ""
    for line in subprocess.check_output(command, cwd=ROOT, text=True).splitlines():
        if line.startswith("+++ "):
            name = line.removeprefix("+++ b/")
        elif hunk := re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line):
            first, count = int(hunk[1]), int(hunk[2] or 1)
            if count:
                changed.setdefault(name, []).append([first, first + count - 1])
    return changed


def check_tidy_diff() -> None:
    """clang-tidy on the changed lines, before a push. A header is read through one file that includes it."""
    changed = changed_lines()
    if not changed:
        return
    tree = native()
    known = sources(tree)
    files = {str(ROOT / name) for name in changed} & set(known)
    dependencies = subprocess.check_output(["ninja", "-C", tree, "-t", "deps"], text=True)
    users = {block.split(":", 1)[0]: block for block in dependencies.split("\n\n")}
    for header in (name for name in changed if name.endswith(".h")):
        including = [f for f in known if any(f"{Path(f).name}.o" in user and header in users[user] for user in users)]
        same_name = [f for f in including if Path(header).stem in Path(f).stem]
        files.update((same_name or including)[:1])
    tidy(tree, sorted(files), changed)


def cpp_build(kind: str, **extra: str) -> Path:
    """Compile the C++ library and its unit tests, without the Python package."""
    tree = WORK / kind / "cmake"
    off = dict.fromkeys(("ATV_BUILD_PYTHON", "ATV_BUILD_EXAMPLES", "ATV_BUILD_BENCHMARKS"), "OFF")
    defines = configuration(kind) | off | extra
    options = [f"-D{name}={value}" for name, value in defines.items()]
    run("cmake", "-S", ROOT, "-B", tree, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", *options)
    run("cmake", "--build", tree, "--parallel", jobs())
    return tree


def check_sanitize() -> None:
    """The unit tests with AddressSanitizer and UndefinedBehaviorSanitizer."""
    tree = cpp_build("sanitize", ATV_SANITIZE="address,undefined", ATV_TEST_TIMEOUT_SECONDS="120")
    # A test asks for more memory than there is; like malloc, AddressSanitizer must answer with a null pointer.
    os.environ["ASAN_OPTIONS"] = "allocator_may_return_null=1"
    ctest(tree, "-LE", "mpi|regression|cuda", timeout="120")


def check_mpi() -> None:
    """The multi-rank unit tests."""
    # A test has up to 8 ranks, more than a hosted runner has cores.
    os.environ["OMPI_MCA_rmaps_base_oversubscribe"] = "1"  # noqa: SIM112 -- its name
    ctest(cpp_build("mpi", ATV_USE_MPI="ON", ATV_TEST_TIMEOUT_SECONDS="120"), "-L", "mpi", timeout="120")


def build_extensions(tree: Path) -> None:
    """Build the projects of examples/extensions as a user does: against an installed Atomiverse."""
    builds = WORK / "extensions"
    prefix = builds / "prefix"
    shutil.rmtree(prefix, ignore_errors=True)  # a header that is no longer installed must be missing here
    run("cmake", "--install", tree, "--prefix", prefix)
    for project in sorted(path.parent for path in (ROOT / "examples/extensions").glob("*/CMakeLists.txt")):
        build = builds / project.name
        options = [f"-DCMAKE_PREFIX_PATH={prefix}", "-DCMAKE_BUILD_TYPE=Release", "-DBLA_VENDOR=OpenBLAS"]
        options.append("-DCMAKE_COMPILE_WARNING_AS_ERROR=ON")
        run("cmake", "-S", project, "-B", build, "-G", "Ninja", *options)
        run("cmake", "--build", build, "--parallel", jobs())


def check_cpp() -> None:
    """The unit tests, and every C++ example compiles."""
    tree = native()
    examples = {str(path) for path in (ROOT / "examples/cpp").glob("*.cpp")}
    if skipped := examples - set(sources(tree)):
        sys.exit(f"the build leaves out {', '.join(sorted(skipped))}")
    build_extensions(tree)
    ctest(tree, "-LE", "mpi|regression|cuda")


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
    wheel = only(out, "atomiverse-*.whl")
    ships(wheel, "py.typed")
    install(wheel)
    run(PYTHON, "-m", "pytest", "python/tests/test_pure_import.py", "python/tests/test_install_cli.py", "-q")
    if platform.system() != "Windows":
        run(PYTHON, "-m", "pytest", "tests/benchmarks", "-q")


def check_cuda() -> None:
    """Needs a CUDA toolkit and a GPU; GitHub has neither."""
    ctest(native("cuda"), "-L", "cuda")


CHECKS = {
    name.removeprefix("check_").replace("_", "-"): value
    for name, value in list(globals().items())
    if name.startswith("check_")
}


def main(names: list[str]) -> None:
    if not names or set(names) - set(CHECKS):
        sys.exit(f"usage: .github/check.py {{{','.join(CHECKS)}}}...")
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
