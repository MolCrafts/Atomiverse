"""The command line of the native timing cases (benchmarks/perf, ``atv_perf``).

perf list|run|compare|ab and profile nsys|ncu|chrome.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .framework import nsight, remote

ROOT = Path(__file__).resolve().parents[1]


def harness_options(parser: argparse.ArgumentParser) -> None:
    """Case selection and sampling options shared by perf and profile."""
    parser.add_argument("--case", required=True, help="atv_perf case id or glob")
    parser.add_argument("--variant", help="variant (default: the case's first; 'all' for perf run/ab)")
    parser.add_argument("--size", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--threads", type=int, default=1, help="pins OMP/OPENBLAS threads (default 1)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="case option passed to atv_perf (repeatable; see benchmarks/perf/README.md)",
    )


def source_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-manifest",
        type=Path,
        help="verified source identity of a transported snapshot (--cluster passes the one atv_devbox.py sync wrote)",
    )


def remote_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cluster", help="run on this devbox (atv_devbox.py name or molq cluster)")
    parser.add_argument(
        "--remote-python",
        default=None,
        help="interpreter on the devbox (default $ATV_REMOTE_PYTHON or /opt/atv-venv/bin/python)",
    )
    parser.add_argument("--remote-timeout", type=int, default=7200, help="seconds")


def perf_parsers(sub) -> None:
    perf = sub.add_parser("perf", help="native atv_perf cases: list, run, compare, ab").add_subparsers(
        dest="perf_command", required=True
    )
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
        dest="profile_command", required=True
    )
    nsys = prof.add_parser("nsys", help="Nsight Systems capture of one case's sample window")
    nsys.add_argument("--build-dir", type=Path)
    nsys.add_argument("--binary", type=Path)
    harness_options(nsys)
    nsys.add_argument("--audit", action="append", choices=nsight.AUDITS, default=[])
    nsys.add_argument(
        "--full-process",
        action="store_true",
        help="capture the whole process with GPU memory events (needed by --audit window)",
    )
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
        return remote.dispatch(
            args.cluster,
            sys.argv[1:],
            getattr(args, "out", None),
            timeout=args.remote_timeout,
            python=args.remote_python or remote.REMOTE_PYTHON,
        )
    from .framework import perf

    if args.perf_command == "compare":
        comparison = perf.compare_paths(args.a, args.b, threshold=args.threshold, floor_seconds=args.floor_seconds)
        print(perf.comparison_table(comparison), end="")
        if args.out:
            perf.write_comparison(args.out, comparison)
        return 0
    options = {}
    if args.perf_command in ("run", "ab"):
        if args.threads < 1 or args.repeats < 1 or args.warmup < 0:
            raise ValueError("threads and repeats must be positive, warmup non-negative")
        options = {
            "size": args.size,
            "steps": args.steps,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "threads": args.threads,
            "device": args.device,
            "params": tuple(args.param),
        }
    if args.perf_command == "list":
        binary = perf.harness_binary(args.build_dir, args.binary)
        for case in perf.list_cases(binary):
            print(f"{case['id']}  [{case['backend']}, {case['scope']}]  {case['summary']}")
            if case["variants"]:
                print("    variants: " + " ".join(case["variants"]))
        return 0
    if args.perf_command == "run":
        binary = perf.harness_binary(args.build_dir, args.binary)
        code, results = perf.perf_run(
            binary,
            args.case,
            args.variant,
            args.out,
            root=ROOT,
            timing=args.timing,
            source_manifest=args.source_manifest,
            **options,
        )
        print(perf.results_table(results), end="")
        print(f"Results: {args.out.resolve()}")
        return code
    comparison = perf.perf_ab(
        perf.harness_binary(None, args.binary_a),
        perf.harness_binary(None, args.binary_b),
        args.case,
        args.variant,
        args.out,
        rounds=args.rounds,
        root=ROOT,
        threshold=args.threshold,
        floor_seconds=args.floor_seconds,
        source_manifest=args.source_manifest,
        **options,
    )
    print(perf.comparison_table(comparison), end="")
    return 0


def profile_command(args: argparse.Namespace) -> int:
    if args.profile_command == "chrome":
        from .framework.profile import write_chrome_trace

        print(f"{write_chrome_trace(args.input, args.out)} trace events: {args.out}")
        return 0
    if args.cluster:
        return remote.dispatch(
            args.cluster,
            sys.argv[1:],
            args.out,
            timeout=args.remote_timeout,
            python=args.remote_python or remote.REMOTE_PYTHON,
        )
    from .framework.perf import harness_binary, harness_env

    binary = harness_binary(args.build_dir, args.binary)
    common = {
        "size": args.size,
        "steps": args.steps,
        "threads": args.threads,
        "device": args.device,
        "env": harness_env(args.threads),
        "params": tuple(args.param),
    }
    if args.profile_command == "nsys":
        summary = nsight.profile_nsys(
            binary,
            args.case,
            args.variant,
            args.out,
            audits=tuple(args.audit),
            full_process=args.full_process,
            **common,
        )
        print(nsight.summary_markdown(summary), end="")
        print(f"Summary: {args.out.resolve() / 'summary.json'}")
        return 0 if summary["passed"] else 1
    table = nsight.profile_ncu(
        binary,
        args.case,
        args.variant,
        args.out,
        nvtx_range=args.nvtx_range,
        section_set=args.section_set,
        launch_count=args.launch_count,
        **common,
    )
    print(nsight.ncu_markdown(table), end="")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Timing and profiles of Atomiverse")
    sub = parser.add_subparsers(dest="command", required=True)
    perf_parsers(sub)
    profile_parsers(sub)
    args = parser.parse_args()
    return perf_command(args) if args.command == "perf" else profile_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
