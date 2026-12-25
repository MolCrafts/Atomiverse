"""Build and check the Wilson CUDA mutation pair. Requires Python 3.12."""

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

HEADER = "src/cuda/minimize/internal_coordinates.cuh"
SOURCE = "src/cuda/minimize/internal_coordinates.cu"
TEST = "tests/cuda/minimize/test_internal_coordinates.cu"
EDITS = {
    HEADER: [
        ("d.atomi, d.atomj, d.atomk, d.atoml", "d.atoml, d.atomk, d.atomj, d.atomi"),
        ("if (error > 1e-12)", "if (false)"),
        ("!accepted && attempt", "attempt"),
    ],
    SOURCE: [
        ("a.invalid || b.invalid", "a.invalid && b.invalid"),
        ("if (Restore && !blockIdx.x", "if (false && !blockIdx.x"),
    ],
    TEST: [("{{2, {0, 2}}, {2, {0, 2}}}", "{{2, {0, 2}}}")],
}

# Failure locations and expressions in test_internal_coordinates.cu. A device
# error or an unrelated expectation in the same test must never count.
PIN = {
    "WilsonLayout.TopologyReadsOrderedLegsAfterTagResolution": {232: "rows[i].atom[j]"},
    "WilsonStep.DirectionSplitsDuplicateRowsAndRetainsIsolatedDescent": {
        192: "data.cartesian[21]",
        193: "data.cartesian[26]",
        194: "data.cartesian[27]",
    },
    "WilsonStep.TransformCorrectsTangentMotionBackToUnitSphere": {
        257: "data.cartesian[7]",
        258: "data.cartesian[21]",
        259: "data.cartesian[22]",
    },
    "WilsonSearch.JudgePreservesFirstAcceptanceAndEnforcesTrialLimit": {
        291: "int(results[i])"
    },
    "WilsonTrials.ProposeWithholdsEveryFragmentUntilSingularBondRecovers": {
        382: "t.evaluate",
        383: "t.search.attempt",
        385: "kAtom_x)[2]",
        389: "kAtom_x)[1]",
        390: "kAtom_x)[2]",
    },
    "WilsonTrials.RestoreRecoversImagesForcesSharesAndVirialAfterRejection": {
        441: "kEnergy)",
        442: "kEnergyBond)",
        443: "kStress)[3]",
    },
}
FILTER = "--gtest_filter=" + ":".join(PIN)
LIB = "libatomiverse.a"
EXE = "tests/atv_tests_cuda"
PROD = "CMakeFiles/atomiverse.dir/"
SUITE = "tests/CMakeFiles/atv_tests_cuda.dir/"
DEVICE = "CMakeFiles/atv_tests_cuda.dir/cmake_device_link.o"
RESOLVE = PROD + "cmake_device_link.o"
FLAGS = [
    "-DATV_BUILD_MINIMIZER=ON",
    "-DATV_BUILD_MD=ON",
    "-DATV_BUILD_MC=OFF",
    "-DATV_BUILD_VIB=OFF",
    "-DATV_BUILD_PATH=OFF",
    "-DATV_BUILD_SEMIEMPIRICAL=OFF",
    "-DATV_CUDA_PREC_MODE=double",
    "-DCMAKE_CUDA_ARCHITECTURES=120",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    "-DCMAKE_VERBOSE_MAKEFILE=ON",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mutate(root):
    changes = {}
    for name, edits in EDITS.items():
        path = root / name
        require(path.resolve() == path, f"redirected input {path}")
        data = path.read_text()
        for old, new in edits:
            require(data.count(old) == 1, f"{name}: expected one {old!r}")
            data = data.replace(old, new)
        changes[path] = data
    for path, data in changes.items():
        path.write_text(data)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def failure_stage(log):
    failed = re.search(r"^FAILED: (.*)", log, re.MULTILINE)
    if not failed:
        return "configure/build"
    edge = failed[1].strip()
    if "cmake_device_link.o" in edge:
        return "device-link"
    if edge.endswith(".a"):
        return "archive"
    return "compile" if edge.endswith(".o") else "host-link"


def inspect(build, source):
    def ninja(*args):
        return subprocess.check_output(["ninja", "-t", *args], cwd=build, text=True)

    db = build / "compile_commands.json"
    entries = json.loads(db.read_text())
    objects = []
    for file, owner in ((SOURCE, PROD), (TEST, SUITE)):
        matches = [
            e
            for e in entries
            if (Path(e["directory"]) / e["file"]).resolve() == source / file
        ]
        require(
            len(matches) == 1 and matches[0]["output"].startswith(owner),
            f"wrong owner or ambiguous compile: {file}",
        )
        objects.append(matches[0]["output"])
    production, test = objects
    consumers = []
    for block in ninja("deps").split("\n\n"):
        if any(
            line.strip().endswith(HEADER)
            and (build / line.strip()).resolve() == source / HEADER
            for line in block.splitlines()[1:]
        ):
            consumers.append(block.split(": #deps")[0])
    require(sorted(consumers) == sorted(objects), f"header consumers: {consumers}")

    # Ninja expands response files from its graph even after removing them.
    commands = {e["output"]: e["command"] for e in json.loads(ninja("compdb", "-x"))}
    inputs = {
        RESOLVE: [production, "-dlink"],
        LIB: [production, RESOLVE],
        DEVICE: [test, "-dlink"],
        EXE: [test, DEVICE, LIB],
    }
    for output, expected in inputs.items():
        tokens = shlex.split(commands[output])
        for token in expected:
            require(tokens.count(token) == 1, f"{output}: expected one {token}")
        forbidden = test if output in (LIB, RESOLVE) else production
        require(forbidden not in tokens, f"duplicate link input {forbidden}")
    cache = dict(
        re.findall(
            r"^(\w+):\w+=(.*)$", (build / "CMakeCache.txt").read_text(), re.MULTILINE
        )
    )
    ar = cache["CMAKE_AR"]
    members = subprocess.check_output([ar, "t", build / LIB], text=True).splitlines()
    member = Path(production).name
    require(
        members.count(member) == 1 and Path(test).name not in members,
        "archive membership",
    )
    content = subprocess.check_output([ar, "p", build / LIB, member])
    require(
        hashlib.sha256(content).hexdigest() == digest(build / production),
        "stale archive member",
    )
    edges = objects + list(inputs)
    require(
        cache["CMAKE_BUILD_TYPE"] == "Release"
        and cache["ATV_CUDA_PREC_MODE"] == "double"
        and cache["CMAKE_CUDA_ARCHITECTURES"] == "120",
        "unexpected configuration",
    )
    graph = [
        digest(db),
        members,
        ninja("commands", "atv_tests_cuda"),
        ninja("query", *edges),
        [commands[edge] for edge in edges],
    ]
    return {
        "graph": hashlib.sha256(json.dumps(graph).encode()).hexdigest(),
        "compile": [commands[obj] for obj in objects],
        "sha256": {edge: digest(build / edge) for edge in edges},
        "compiler": subprocess.check_output(
            [cache["CMAKE_CUDA_COMPILER"], "--version"], text=True
        ).strip(),
        "generator": cache["CMAKE_GENERATOR"],
    }


def verify_rebuild(before, after, log):
    require(
        before["graph"] == after["graph"], "command graph or archive membership changed"
    )
    edges = before["sha256"]
    executed = [line.split("\t")[3] for line in log.splitlines()]
    relevant = [edge for edge in executed if edge in edges or edge.endswith(".o")]
    require(
        Counter(relevant) == Counter(edges.keys()), f"unexpected rebuild: {relevant}"
    )
    for edge, old in edges.items():
        if not edge.endswith("cmake_device_link.o"):
            require(old != after["sha256"][edge], f"unchanged {edge}")

    return relevant


def build_pair(args, record):
    root = args.scratch.resolve()
    source, build = root / "source", root / "cuda"
    git = ["git", "-C", args.checkout]
    require(
        not subprocess.check_output([*git, "status", "--porcelain"]), "dirty source"
    )
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    record.update(revision=revision, flags=FLAGS)
    require(
        not root.is_relative_to(args.checkout.resolve()),
        "scratch inside source checkout",
    )
    source.mkdir(parents=True)
    require(not build.exists() and not build.is_symlink(), "need fresh build directory")
    with subprocess.Popen([*git, "archive", revision], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            archive.extractall(source, filter="data")
        require(proc.wait() == 0, "archive failed")

    package = root / "pair.tar"
    for mode in ("baseline", "mutant"):
        if mode == "mutant":
            record["stage"] = "mutation"
            mutate(source)
        record["stage"] = mode + " build"
        with (root / "build.log").open("w+") as log:
            result = subprocess.run(
                [args.builder, source, build, package, "atv_tests_cuda", *FLAGS],
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            record[mode + "_exit"] = result.returncode
            if result.returncode:
                log.seek(0)
                output = log.read()
                record["stage"] = failure_stage(output)
                raise ValueError(output[-1600:])
        record["stage"] = "provenance"
        require((build / ".src").resolve() == source, "wrong source link")
        record[mode] = inspect(build, source)
        record["stage"] = "listing"
        listing = subprocess.check_output(
            [build / EXE, FILTER, "--gtest_list_tests"], text=True
        )
        names = []
        suite = ""
        for line in listing.splitlines():
            if line.endswith("."):
                suite = line
            elif line.startswith("  "):
                names.append(suite + line.strip())
        require(sorted(names) == sorted(PIN), listing)
        if mode == "baseline":
            shutil.copy2(build / EXE, build / "baseline")
            offset = (build / ".ninja_log").stat().st_size

    record["stage"] = "provenance"
    with (build / ".ninja_log").open() as stream:
        stream.seek(offset)
        record["rebuilt"] = verify_rebuild(
            record["baseline"], record["mutant"], stream.read()
        )
    record["stage"] = "packaging"
    # The second builder invocation packaged both files at their absolute paths.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(package, args.output)
    record["stage"] = "built"


def validate(report, mutant):
    expected = len(PIN) if mutant else 0
    require(
        report["tests"] == len(PIN)
        and report["failures"] == expected
        and not report["disabled"]
        and not report["errors"],
        "wrong counts",
    )
    results = {}
    for suite in report["testsuites"]:
        for case in suite["testsuite"]:
            name = suite["name"] + "." + case["name"]
            require(
                name in PIN
                and name not in results
                and suite["name"] == case["classname"],
                name,
            )
            require(
                case["status"] == "RUN"
                and case["result"] == "COMPLETED"
                and not case.get("skipped"),
                name,
            )
            lines = []
            for failure in case.get("failures", []):
                message = failure["failure"]
                match = re.search(
                    r"(?:^|/)test_internal_coordinates\.cu:(\d+)\n", message
                )
                require(match and mutant, message)
                line = int(match[1])
                require(line in PIN[name] and PIN[name][line] in message, message)
                lines.append(line)
            require(set(lines) == (set(PIN[name]) if mutant else set()), name)
            results[name] = lines
    require(results.keys() == PIN.keys(), "missing tests")
    return results


def run_pair(args, record):
    proof = json.loads(args.proof.read_text())
    record.update(
        revision=proof["revision"],
        filter=FILTER,
        gpu=subprocess.check_output(["nvidia-smi", "-L"], text=True).strip(),
    )
    require(proof["stage"] == "built" and "error" not in proof, "incomplete build")
    for mode, path in (("baseline", "baseline"), ("mutant", EXE)):
        record["stage"] = "startup"
        program = args.build / path
        require(digest(program) == proof[mode]["sha256"][EXE], f"wrong {mode} binary")
        libs = subprocess.check_output(["ldd", program], text=True)
        require("not found" not in libs, libs)
        with tempfile.TemporaryDirectory(dir=args.build) as temp:
            output = Path(temp) / "result.json"
            result = subprocess.run(
                [program, FILTER, f"--gtest_output=json:{output}"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            record[mode + "_exit"] = result.returncode
            require(
                output.is_file() and result.returncode in (0, 1), result.stdout[-1200:]
            )
            record["stage"] = "baseline" if mode == "baseline" else "assertions"
            require(result.returncode == int(mode == "mutant"), result.stdout[-1200:])
            record[mode] = validate(json.loads(output.read_text()), mode == "mutant")
    record["stage"] = "verified"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("build")
    build.add_argument("checkout", type=Path)
    build.add_argument("builder", type=Path)
    build.add_argument("scratch", type=Path)
    build.add_argument("output", type=Path)
    build.set_defaults(action=build_pair)
    run = commands.add_parser("run")
    run.add_argument("build", type=Path)
    run.add_argument("proof", type=Path)
    run.set_defaults(action=run_pair)
    options = parser.parse_args()
    evidence = {"stage": "snapshot" if options.action == build_pair else "startup"}
    try:
        options.action(options, evidence)
    except Exception as error:
        evidence["error"] = str(error)
        raise
    finally:
        print(json.dumps(evidence))
