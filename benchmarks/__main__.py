"""One CLI for scientific benchmarks and native performance cases.

Scientific methods: list, catalog, run, report, validate, roadmap, source,
attest-build. Native cases (benchmarks/perf, the atv_perf executable):
perf list|run|compare|ab and profile nsys|ncu|chrome. No aliases for the
removed regression runner.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

from .framework import nsight, remote
from .framework.execution import run_campaign, worker, write_json
from .framework.provenance import source_info
from .framework.reporting import report, roadmap_markdown
from .framework.specification import Bundle, Method

ROOT = Path(__file__).resolve().parents[1]


def methods() -> list[Method]:
    specs = []
    for path in sorted((ROOT / "benchmarks").glob("*/bench_*.py")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        spec = getattr(importlib.import_module(module), "SPEC", None)
        if not isinstance(spec, Method):
            raise TypeError(f"{path}: expected a Method SPEC")
        specs.append(spec)
    if len({s.id for s in specs}) != len(specs):
        raise ValueError("duplicate method IDs")
    return specs


def capabilities() -> list[dict]:
    """One file per capability, named after its ID: benchmarks/roadmap/<id>.toml."""
    required = {"chapter", "label", "scope", "rows", "cpu", "cuda", "reason"}
    found = []
    for path in sorted((ROOT / "benchmarks/roadmap").glob("*.toml")):
        try:
            entry = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"{path.name}: {error}") from error
        wrong = (entry.keys() - {"cpu_rows", "cuda_rows"}) ^ required
        if wrong:
            raise ValueError(f"{path.name}: missing or unknown keys: {sorted(wrong)}")
        found.append({"id": path.stem, **entry})
    return found


def catalog_check(specs: list[Method]) -> dict:
    data = {"schema": "atomiverse.benchmark-catalog/1", "capabilities": capabilities()}
    lookup = {c["id"]: c for c in data["capabilities"]}
    rows = {r.id: r for m in specs for r in m.rows}
    for row in rows.values():
        if row.capability not in lookup or row.id not in lookup[row.capability]["rows"]:
            raise ValueError(f"{row.id}: missing roadmap mapping")
    for capability in data["capabilities"]:
        if not (ROOT / "docs/roadmap" / capability["chapter"]).is_file():
            raise ValueError(f"{capability['id']}: missing roadmap chapter: {capability['chapter']}")
        for row_id in capability["rows"]:
            if row_id not in rows or rows[row_id].capability != capability["id"]:
                raise ValueError(f"{capability['id']}: {row_id}: orphan or conflicting catalog row")
    return data


def run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-snapshot", action="store_true",
                        help="Write local scientific results without the molci CI snapshot envelope")
    parser.add_argument("--method", action="append", help="method ID; repeat to select several")
    parser.add_argument("--tier", choices=("smoke", "acceptance", "performance"), default="smoke")
    parser.add_argument("--system", action="append", help="explicit system IDs (partial coverage)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, help="warm samples; performance defaults to five")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--require-cuda", action="store_true", help="require every declared implemented ATV CUDA workload")
    parser.add_argument("--source-manifest", type=Path, help="verified source identity for a transported immutable snapshot")
    parser.add_argument("--build-receipt", type=Path, help="attested CMake/source/native-binary identity")
    parser.add_argument("--out", type=Path, required=True)


def execute(args: argparse.Namespace, specs: list[Method]) -> int:
    if args.threads < 1 or args.warmup < 0 or args.timeout <= 0 or (args.repeats is not None and args.repeats < 1):
        raise ValueError("invalid thread, sample, warmup or timeout budget")
    selected = [s for s in specs if not args.method or s.id in args.method]
    unknown = set(args.method or []) - {s.id for s in specs}
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    if args.system:
        known = {s.id for m in selected for r in m.rows for s in r.systems}
        if set(args.system) - known:
            raise ValueError("unknown system selection")
    catalog = catalog_check(methods())
    bundle = run_campaign(selected, tier=args.tier, repeats=args.repeats or (5 if args.tier == "performance" else 1),
                          warmup=args.warmup, threads=args.threads, timeout=args.timeout,
                          out=args.out, root=ROOT, require_cuda=args.require_cuda,
                          system_ids=args.system, catalog=catalog, source_manifest=args.source_manifest,
                          build_receipt=args.build_receipt)
    if args.no_snapshot:
        bundle.protocol["ci_snapshot"] = "disabled explicitly by --no-snapshot"
    report(bundle, args.out.resolve(), snapshot=not args.no_snapshot)
    print(json.dumps(bundle.summary, sort_keys=True))
    print(f"Table: {args.out.resolve() / 'matrix.html'}")
    return 0 if bundle.summary["complete"] else 1


def harness_options(parser: argparse.ArgumentParser) -> None:
    """Case selection and sampling options shared by perf and profile."""
    parser.add_argument("--case", required=True, help="atv_perf case id or glob")
    parser.add_argument("--variant", help="variant (default: the case's first; 'all' for perf run/ab)")
    parser.add_argument("--size", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--threads", type=int, default=1, help="pins OMP/OPENBLAS threads (default 1)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                        help="case option passed to atv_perf (repeatable; see benchmarks/perf/README.md)")


def source_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-manifest", type=Path,
                        help="verified source identity of a transported snapshot (--cluster passes "
                             "the one atv_devbox.py sync wrote)")


def remote_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cluster", help="run on this devbox (atv_devbox.py name or molq cluster)")
    parser.add_argument("--remote-python", default=None,
                        help="interpreter on the devbox (default $ATV_REMOTE_PYTHON or /opt/atv-venv/bin/python)")
    parser.add_argument("--remote-timeout", type=int, default=7200, help="seconds")


def perf_parsers(sub) -> None:
    perf = sub.add_parser("perf", help="native atv_perf cases: list, run, compare, ab").add_subparsers(
        dest="perf_command", required=True)
    item = perf.add_parser("list", help="cases linked into atv_perf")
    item.add_argument("--build-dir", type=Path)
    item.add_argument("--binary", type=Path)
    remote_options(item)
    run = perf.add_parser("run", help="run cases; one result JSON per case and variant")
    run.add_argument("--build-dir", type=Path)
    run.add_argument("--binary", type=Path)
    harness_options(run)
    run.add_argument("--repeats", type=int, default=5)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--timing", choices=("off", "components", "scopes", "trace"), default="off")
    run.add_argument("--out", type=Path, required=True)
    source_options(run)
    remote_options(run)
    cmp = perf.add_parser("compare", help="verdicts for two perf run outputs (files or directories)")
    cmp.add_argument("a", type=Path)
    cmp.add_argument("b", type=Path)
    cmp.add_argument("--threshold", type=float, help="override the cases' declared threshold")
    cmp.add_argument("--floor-seconds", type=float, help="override the cases' noise floor")
    cmp.add_argument("--out", type=Path, help="write the atomiverse.perf-comparison/1 JSON (and .md)")
    ab = perf.add_parser("ab", help="interleave two binaries on one device and compare")
    ab.add_argument("--binary-a", type=Path, required=True)
    ab.add_argument("--binary-b", type=Path, required=True)
    harness_options(ab)
    ab.add_argument("--repeats", type=int, default=5, help="samples per round")
    ab.add_argument("--warmup", type=int, default=1)
    ab.add_argument("--rounds", type=int, default=5)
    ab.add_argument("--threshold", type=float)
    ab.add_argument("--floor-seconds", type=float)
    ab.add_argument("--out", type=Path, required=True)
    source_options(ab)
    remote_options(ab)


def profile_parsers(sub) -> None:
    prof = sub.add_parser("profile", help="Nsight captures and profile views").add_subparsers(
        dest="profile_command", required=True)
    nsys = prof.add_parser("nsys", help="Nsight Systems capture of one case's sample window")
    nsys.add_argument("--build-dir", type=Path)
    nsys.add_argument("--binary", type=Path)
    harness_options(nsys)
    nsys.add_argument("--audit", action="append", choices=nsight.AUDITS, default=[])
    nsys.add_argument("--full-process", action="store_true",
                      help="capture the whole process with GPU memory events (needed by --audit window)")
    nsys.add_argument("--out", type=Path, required=True)
    remote_options(nsys)
    ncu = prof.add_parser("ncu", help="Nsight Compute kernel metrics of one case's sample")
    ncu.add_argument("--build-dir", type=Path)
    ncu.add_argument("--binary", type=Path)
    harness_options(ncu)
    ncu.add_argument("--range", dest="nvtx_range", help="NVTX key in the atomiverse domain")
    ncu.add_argument("--set", dest="section_set", default="basic")
    ncu.add_argument("--launch-count", type=int, default=50)
    ncu.add_argument("--out", type=Path, required=True)
    remote_options(ncu)
    chrome = prof.add_parser("chrome", help="Chrome/Perfetto trace of a --timing trace profile")
    chrome.add_argument("--input", type=Path, required=True, help="perf result or atomiverse.profile/1 JSON")
    chrome.add_argument("--out", type=Path, required=True)


def perf_command(args: argparse.Namespace) -> int:
    if getattr(args, "cluster", None):
        return remote.dispatch(args.cluster, sys.argv[1:], getattr(args, "out", None),
                               timeout=args.remote_timeout, python=args.remote_python or remote.REMOTE_PYTHON)
    from .framework import perf

    if args.perf_command == "compare":
        comparison = perf.compare_paths(args.a, args.b, threshold=args.threshold,
                                        floor_seconds=args.floor_seconds)
        print(perf.comparison_table(comparison), end="")
        if args.out:
            perf.write_comparison(args.out, comparison)
        return 0
    options = {}
    if args.perf_command in ("run", "ab"):
        if args.threads < 1 or args.repeats < 1 or args.warmup < 0:
            raise ValueError("threads and repeats must be positive, warmup non-negative")
        options = {"size": args.size, "steps": args.steps, "repeats": args.repeats, "warmup": args.warmup,
                       "threads": args.threads, "device": args.device, "params": tuple(args.param)}
    if args.perf_command == "list":
        binary = perf.harness_binary(args.build_dir, args.binary)
        for case in perf.list_cases(binary):
            print(f"{case['id']}  [{case['backend']}, {case['scope']}]  {case['summary']}")
            if case["variants"]:
                print("    variants: " + " ".join(case["variants"]))
        return 0
    if args.perf_command == "run":
        binary = perf.harness_binary(args.build_dir, args.binary)
        code, results = perf.perf_run(binary, args.case, args.variant, args.out, root=ROOT,
                                      timing=args.timing, source_manifest=args.source_manifest,
                                      **options)
        print(perf.results_table(results), end="")
        print(f"Results: {args.out.resolve()}")
        return code
    comparison = perf.perf_ab(perf.harness_binary(None, args.binary_a),
                              perf.harness_binary(None, args.binary_b), args.case, args.variant,
                              args.out, rounds=args.rounds, root=ROOT, threshold=args.threshold,
                              floor_seconds=args.floor_seconds,
                              source_manifest=args.source_manifest, **options)
    print(perf.comparison_table(comparison), end="")
    return 0


def profile_command(args: argparse.Namespace) -> int:
    if args.profile_command == "chrome":
        from .framework.profile import write_chrome_trace

        print(f"{write_chrome_trace(args.input, args.out)} trace events: {args.out}")
        return 0
    if args.cluster:
        return remote.dispatch(args.cluster, sys.argv[1:], args.out, timeout=args.remote_timeout,
                               python=args.remote_python or remote.REMOTE_PYTHON)
    from .framework.perf import harness_binary, harness_env

    binary = harness_binary(args.build_dir, args.binary)
    common = {"size": args.size, "steps": args.steps, "threads": args.threads, "device": args.device,
                  "env": harness_env(args.threads), "params": tuple(args.param)}
    if args.profile_command == "nsys":
        summary = nsight.profile_nsys(binary, args.case, args.variant, args.out,
                                      audits=tuple(args.audit), full_process=args.full_process, **common)
        print(nsight.summary_markdown(summary), end="")
        print(f"Summary: {args.out.resolve() / 'summary.json'}")
        return 0 if summary["passed"] else 1
    table = nsight.profile_ncu(binary, args.case, args.variant, args.out, nvtx_range=args.nvtx_range,
                               section_set=args.section_set, launch_count=args.launch_count, **common)
    print(nsight.ncu_markdown(table), end="")
    return 0


def method_main(spec: Method) -> int:
    parser = argparse.ArgumentParser(description=f"Scientific benchmark: {spec.id}")
    run_arguments(parser)
    args = parser.parse_args()
    args.method = [spec.id]
    return execute(args, [spec])


def main() -> int:
    parser = argparse.ArgumentParser(description="ATV scientific benchmarks: accuracy, speed and resources")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    sub.add_parser("catalog")
    source = sub.add_parser("source", help="capture source hashes before transporting a snapshot")
    source.add_argument("--out", type=Path, required=True)
    attest = sub.add_parser("attest-build", help="build with CMake and record matching source/native fingerprints")
    attest.add_argument("--build-dir", type=Path, required=True)
    attest.add_argument("--out", type=Path, required=True)
    attest.add_argument("--jobs", type=int, default=2)
    attest.add_argument("--source-manifest", type=Path)
    run_arguments(sub.add_parser("run"))
    for action in ("report", "validate"):
        item = sub.add_parser(action)
        item.add_argument("--input", type=Path, required=True)
        if action == "report":
            item.add_argument("--out", type=Path, required=True)
            item.add_argument("--no-snapshot", action="store_true",
                              help="Write local results without the molci CI snapshot envelope")
    roadmap = sub.add_parser("roadmap", help="check or update the generated evidence block")
    roadmap.add_argument("--input", type=Path, required=True)
    roadmap.add_argument("--chapter", default="hartree-fock.md")
    mode = roadmap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    perf_parsers(sub)
    profile_parsers(sub)
    internal = sub.add_parser("worker", help=argparse.SUPPRESS)
    internal.add_argument("--request", type=Path, required=True)
    internal.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "perf":
        return perf_command(args)
    if args.command == "profile":
        return profile_command(args)
    if args.command == "worker":
        return worker(args.request, args.result)
    if args.command == "source":
        write_json(args.out, source_info(ROOT))
        return 0
    if args.command == "attest-build":
        from .framework.build import attest_build

        if args.jobs < 1:
            raise ValueError("build jobs must be positive")
        attest_build(ROOT, args.build_dir, args.out, jobs=args.jobs, source_manifest=args.source_manifest)
        return 0
    if args.command == "roadmap":
        from .framework.comparison import evaluate

        bundle = evaluate(Bundle.model_validate_json(args.input.read_text()))
        path = (ROOT / "docs/roadmap" / args.chapter).resolve()
        if path.parent != (ROOT / "docs/roadmap").resolve():
            raise ValueError("roadmap chapter must be directly under docs/roadmap")
        text = path.read_text()
        start, end = "<!-- benchmark-evidence:start -->", "<!-- benchmark-evidence:end -->"
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError("roadmap chapter needs exactly one benchmark evidence block")
        before, _, tail = text.partition(start)
        _, _, after = tail.partition(end)
        updated = before + start + "\n\n" + roadmap_markdown(bundle, args.chapter) + "\n" + end + after
        if args.check:
            if updated != text:
                raise ValueError("roadmap evidence differs from the supplied benchmark bundle")
        else:
            path.write_text(updated)
        return 0
    if args.command in ("report", "validate"):
        bundle = Bundle.model_validate_json(args.input.read_text())
        if args.command == "report":
            if args.no_snapshot:
                bundle.protocol["ci_snapshot"] = "disabled explicitly by --no-snapshot"
            report(bundle, args.out, snapshot=not args.no_snapshot)
        else:
            print(f"Valid {bundle.schema_version}: {len(bundle.cells)} declared cells")
        return 0
    specs = methods()
    if args.command == "catalog":
        data = catalog_check(specs)
        print(json.dumps(data, indent=2))
        return 0
    if args.command == "list":
        for spec in specs:
            print(f"{spec.id}: {', '.join(r.id for r in spec.rows)}")
        return 0
    catalog_check(specs)
    return execute(args, specs)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"benchmark: {error}", file=sys.stderr)
        raise SystemExit(2) from error
