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
from functools import cache, lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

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
    """Install the dependencies used by the build and test checks."""
    os.environ["UV_PYTHON"] = (ROOT / "python/.python-version").read_text(encoding="utf-8").strip()
    if not PYTHON.exists():
        run("uv", "venv", "--quiet", VENV)
    project = "python/pyproject.toml"
    extras = [f"--extra={name}" for name in ("dev", "native")]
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


@cache
def molpy_wheel() -> Path:
    """Install molpy at MOLPY_COMMIT, built once with the command Atomiverse gives its users."""
    # Use the same Rust for the molpy wheel and the C++ bridge.
    os.environ["RUSTUP_TOOLCHAIN"] = rust()
    os.environ.update(CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16")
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


def share_rust(tree: Path) -> Path:
    """Compile the Rust side of molpy once for all build trees: its sources are the same (molpy_cache)."""
    tree.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and not (tree / "cargo").exists():
        shared = molpy_cache() / "cargo"
        shared.mkdir(parents=True, exist_ok=True)
        (tree / "cargo").symlink_to(shared)
    return tree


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
    from atomiverse.cli.config import PRODUCT_MODULES, InstallConfig, resolve_defines
    from atomiverse.cli.source import molpy_source_root, resolve_source

    real = "float" if kind == "float" else "double"
    modules = {name: name not in ("cuda", "hip") or name == kind for name in PRODUCT_MODULES}
    config = InstallConfig(
        modules=modules,
        options={"mpi": False, "real_storage": real, "real_work": real, "id_size": "bigbig"},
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
            # Every commit links the module and the benchmarks again: the revision is in them.
            "CMAKE_LINKER_TYPE": "LLD" if platform.system() == "Linux" and shutil.which("ld.lld") else "DEFAULT",
            "Rust_TOOLCHAIN": rust(),
            "CORROSION_TOOLS_RUST_TOOLCHAIN": rust(),
        },
    )
    # Validate both checkouts without changing the user's active CLI build.
    source = resolve_source(str(ROOT))
    return resolve_defines(config) | {"ATV_MOLPY_PATH": str(molpy_source_root(source.root))}


def ships(wheel: Path, *names: str) -> None:
    """Stop unless the wheel holds these files of the package."""
    with zipfile.ZipFile(wheel) as archive:
        missing = {f"atomiverse/{name}" for name in names} - set(archive.namelist())
    if missing:
        sys.exit(f"{wheel.name} lacks {', '.join(sorted(missing))}")


@cache
def native_wheel(kind: str) -> Path:
    """Build each backend once, even when checks switch between wheels."""
    build = WORK / kind
    defines = configuration(kind)
    from atomiverse.cli.build import build_env, build_wheel_command

    share_rust(build / "cmake")
    shutil.rmtree(build / "dist", ignore_errors=True)
    command = build_wheel_command(ROOT / "python", build, defines, python=str(PYTHON))
    run(*command, env=tool_path(build_env(jobs())))
    wheel = only(build / "dist", "atomiverse-*.whl")
    ships(wheel, "py.typed", "_atomiverse.pyi")
    return wheel


@lru_cache(maxsize=1)
def native(kind: str = "cpu") -> Path:
    """Only one wheel can be active in the check environment at a time."""
    tree = WORK / kind / "cmake"
    # The pre-push parent just installed this wheel for clang-tidy. Consume
    # its hint once, scoped to this checkout. Never infer freshness from disk.
    pushed = os.environ.pop("ATV_PUSH_BUILD", None)
    if pushed != str(tree) or not (tree / "compile_commands.json").is_file():
        install(native_wheel(kind))
    return tree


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
    """One version of each linter: the commit hooks and the checks."""
    hooks = dict(
        re.findall(r"repo: \S*/(\S+)\n\s+rev: \w+\s+# v?(\S+)", (ROOT / ".pre-commit-config.yaml").read_text())
    )
    names = {"mirrors-clang-format": "clang-format", "ruff-pre-commit": "ruff", "gersemi-pre-commit": "gersemi"}
    wanted = {names.get(name, name): version for name, version in hooks.items() if name != "pre-commit-hooks"}
    if "clang-format" not in wanted:
        sys.exit("Record the clang-format version in .pre-commit-config.yaml")
    wanted["clang-tidy"] = wanted["clang-format"]
    # Compare every platform's pins. An equality in an environment marker is not a pin.
    pinned = set()
    for item in toml("python/pyproject.toml")["dependency-groups"]["ci"]:
        if not isinstance(item, str):  # include-group
            continue
        requirement = item.partition(";")[0].strip()
        match = re.fullmatch(r"([\w.-]+)\s*(?:\[[^]]+\])?\s*(.*)", requirement)
        if not match:
            continue
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name not in wanted:
            continue
        spec = match[2].removeprefix("(").removesuffix(")").strip()
        pin = re.fullmatch(r"==\s*([^,\s]+)\s*,?", spec)
        if not pin:
            if name == "clang-tidy":
                sys.exit("Pin clang-tidy in python/pyproject.toml")
            continue
        if pin[1] != wanted[name]:
            sys.exit(f"python/pyproject.toml has {name} {pin[1]}, .pre-commit-config.yaml has {wanted[name]}")
        pinned.add(name)
    if "clang-tidy" not in pinned:
        sys.exit("Pin clang-tidy in python/pyproject.toml")


def openmp_header(tree: Path) -> Path | None:
    """Find omp.h for the configured host compiler, even when CXX or PATH has changed."""
    cache_file = tree / "CMakeCache.txt"
    entries = cache_file.read_text(encoding="utf-8") if cache_file.is_file() else ""
    values = dict(re.findall(r"^(CMAKE_CXX_COMPILER|OpenMP_CXX_INCLUDE_DIR):\w+=(.+)$", entries, re.MULTILINE))
    if directory := values.get("OpenMP_CXX_INCLUDE_DIR"):
        header = Path(directory) / "omp.h"
        if header.is_absolute() and header.is_file():
            return header
    compiler = values.get("CMAKE_CXX_COMPILER")
    if not compiler:
        # A toolchain file can set the compiler without a cache entry. Avoid
        # guessing between different CMake versions in a reused build tree.
        files = list(tree.glob("CMakeFiles/*/CMakeCXXCompiler.cmake"))
        if len(files) != 1:
            return None
        match = re.search(r'^set\(CMAKE_CXX_COMPILER "([^"]+)"\)', files[0].read_text(encoding="utf-8"), re.MULTILINE)
        if not match:
            return None
        compiler = match[1]
    # A driver may not support this query. Let clang-tidy use the build's include paths then.
    try:
        output = subprocess.check_output(
            [compiler, "-print-file-name=include/omp.h"], text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    header = Path(output.strip())
    return header if header.is_absolute() and header.is_file() else None


def tidy(tree: Path, script: str, *arguments: object, **options) -> None:
    """Run one of the two drivers that LLVM ships with clang-tidy; every finding is an error."""
    command = [PYTHON, PYTHON.with_name(script), "-clang-tidy-binary", PYTHON.with_name("clang-tidy"), "-j", jobs()]
    command += ["-quiet", "-hide-progress", "-warnings-as-errors=*"]
    # Expose only omp.h. Adding GCC's entire include directory shadows Clang's own headers.
    with TemporaryDirectory(dir=WORK) as openmp:
        if header := openmp_header(tree):
            (Path(openmp) / "omp.h").symlink_to(header)
            command.append(f"-extra-arg=-isystem{openmp}")
            # Keep clang-tidy's C++ library selection aligned with a GCC toolchain.
            gcc_install = header.parents[1]
            if "gcc" in gcc_install.parts:
                command.append(f"-extra-arg=--gcc-install-dir={gcc_install}")
        run(*command, *arguments, **options)


def check_tidy() -> None:
    """clang-tidy on every C++ file."""
    own = f"^{re.escape(str(ROOT))}/(?!build/).*\\.cpp$"
    tree = native()
    tidy(tree, "run-clang-tidy.py", "-p", tree, own)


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
    tree = native("cuda")
    tidy(tree, "run-clang-tidy.py", "-p", host_side(tree))


def compiled(tree: Path) -> set[str]:
    """The files that the build in ``tree`` compiles."""
    commands = json.loads((tree / "compile_commands.json").read_text(encoding="utf-8"))
    return {entry["file"] for entry in commands}


def check_tidy_diff() -> Path | None:
    """clang-tidy on the lines that the push (or this branch, outside a push) changes."""
    base = (
        os.environ.get("PRE_COMMIT_FROM_REF")
        or subprocess.check_output(["git", "merge-base", "HEAD", "origin/dev"], cwd=ROOT, text=True).strip()
    )
    head = os.environ.get("PRE_COMMIT_TO_REF") or "HEAD"
    changed = ["git", "diff", "-U0", "--no-color", "--no-ext-diff", "--diff-filter=d", base, head]
    # What the CPU build compiles, and the headers that stand on their own.
    skipped = [":!benchmarks/*.h"]  # each needs what its includer defines
    # Other builds compile them.
    skipped += [":!*cuda/*", ":!*portable/*", ":!examples/extensions/*", ":!tests/cpu/xc/oracle/*", ":!tests/mpi/*"]
    # Published tables, and generated kernels that their includer configures with macros.
    skipped += [":!*basis_data/*", ":!*lebedev_data.h", ":!src/cpu/xc/wb97m/*"]
    names = subprocess.check_output([*changed, "--name-only", "--", "*.cpp", "*.h", *skipped], cwd=ROOT, text=True)
    if not names:
        return None
    tree = native()
    built = compiled(tree)
    files = [name for name in names.splitlines() if name.endswith(".h") or str(ROOT / name) in built]
    if files:
        diff = subprocess.check_output([*changed, "--", *files], cwd=ROOT, text=True)
        # The driver takes the last "+N" of a hunk header, so cut the code that git appends to it.
        diff = re.sub(r"(?m)^(@@ [^@]* @@).*", r"\1", diff)
        tidy(tree, "clang-tidy-diff.py", "-p1", "-path", tree, input=diff, text=True)
    return tree


def check_push() -> None:
    """Keep clang-tidy mandatory, outside the time budget of molci push."""
    tree = check_tidy_diff()
    env = os.environ.copy()
    if tree is not None:
        env["ATV_PUSH_BUILD"] = str(tree)
    run("molci", "push", env=env)


def cpp_build(kind: str, **extra: str) -> Path:
    """Compile the C++ library and its unit tests, without the Python package."""
    tree = share_rust(WORK / kind / "cmake")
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
    ctest(tree, "-LE", "mpi|cuda", timeout="120")


def check_mpi() -> None:
    """The multi-rank unit tests."""
    # A test has up to 8 ranks, more than a hosted runner has cores.
    # Open MPI 4 reads the first name, Open MPI 5 only the second.
    os.environ["OMPI_MCA_rmaps_base_oversubscribe"] = "1"  # noqa: SIM112 -- its name
    os.environ["PRTE_MCA_rmaps_default_mapping_policy"] = ":oversubscribe"  # noqa: SIM112 -- its name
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
    if skipped := examples - compiled(tree):
        sys.exit(f"the build leaves out {', '.join(sorted(skipped))}")
    build_extensions(tree)
    ctest(tree, "-LE", "mpi|cuda")


def native_pytest(directory: str) -> None:
    native()
    run(PYTHON, "-I", "-c", "from atomiverse._binding import require_cpp; require_cpp()")
    run(PYTHON, "-m", "pytest", directory, "-q")


def check_python() -> None:
    native_pytest("python/tests")


def check_regressions() -> None:
    """The laws of physics, end to end (regressions/README.md)."""
    native_pytest("regressions")


def check_float() -> None:
    """Everything compiles with single-precision atom columns; the tests have tolerances for double."""
    native("float")


def check_docs() -> None:
    deps = toml("python/pyproject.toml")["project"]["optional-dependencies"]["docs"]
    run(
        "uv",
        "run",
        "--no-project",
        "--isolated",
        *(f"--with={dep}" for dep in deps),
        "zensical",
        "build",
        "--clean",
        "--strict",
    )


def check_package() -> None:
    """The pure wheel and the sdist that users get."""
    molpy_wheel()
    out = WORK / "package"
    shutil.rmtree(out, ignore_errors=True)
    run(PYTHON, "-m", "build", "python", "--no-isolation", "--outdir", out)
    run(PYTHON, "-m", "twine", "check", "--strict", *out.iterdir())
    wheel = only(out, "atomiverse-*.whl")
    ships(wheel, "py.typed")
    install(wheel)
    native.cache_clear()
    run(PYTHON, "-m", "pytest", "python/tests/test_pure_import.py", "python/tests/test_install_cli.py", "-q")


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
    os.environ.setdefault("CCACHE_BASEDIR", str(ROOT))
    for name in names:
        CHECKS[name]()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
