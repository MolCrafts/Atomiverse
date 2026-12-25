#!/usr/bin/env python3
"""Time atv_perf case md.nacl-ewald (one or more builds) and LAMMPS on the
same 512-ion NaCl system, state points, Ewald settings and thread counts;
print ms/step tables. Standard library only.

    run.py --atv before=/path/atv_perf --atv after=/path/... \\
           --lmp /path/lmp_omp --out DIR [--threads 1 4 8 16 64] [--repeats 3]

Each engine runs one untimed warm-up of --steps steps, then --steps measured
steps on the same trajectory. Atomiverse runs with --timing scopes; its
per-component buckets and loop time are the case's metrics.
    run.py --summarize --out DIR

Every run appends one JSON line to DIR/results.jsonl; --summarize only
rereads it. Engines run one after the other, never concurrently; with
--repeats the engines alternate, so a slow minute on a shared node hits all
of them. A cell is the run with the median loop time, and every engine is
also shown as a ratio to LAMMPS (below 1: faster than LAMMPS).
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUCKETS = ("pair", "kspace", "integrate", "thermostat", "neigh", "other")
LAMMPS_SECTIONS = {
    "Pair": "pair",
    "Kspace": "kspace",
    "Neigh": "neigh",
    "Comm": "other",
    "Output": "other",
    "Modify": "integrate",
    "Other": "other",
    "Bond": "other",
}


def run_atv(label, binary, state, setting, threads, steps, out_dir, thermostat):
    variant = f"{state}-{setting}" + ("-config" if thermostat == "config" else "")
    result_path = out_dir / f"{variant}.{label}.t{threads}.json"
    subprocess.run(
        [
            binary,
            "run",
            "--case",
            "md.nacl-ewald",
            "--variant",
            variant,
            "--threads",
            str(threads),
            "--steps",
            str(steps),
            "--warmup",
            "1",
            "--repeats",
            "1",
            "--timing",
            "scopes",
            "--artifacts",
            str(out_dir),
            "--json",
            str(result_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(result_path.read_text())
    if result["status"] != "ok":
        raise RuntimeError(f"{label} {variant}: {result['status']} ({result['reason']})")
    metrics = {name: m["value"] for name, m in result["metrics"].items()}
    if thermostat != "gauss":
        label = f"{label}/{thermostat}"
    row = {
        "engine": label,
        "state": state,
        "setting": setting,
        "threads": threads,
        "nk": int(metrics["k_vectors"]),
        "ms": float(metrics["loop_ms"]),
    }
    for b in BUCKETS:
        row[b] = float(metrics[f"{b}_ms"])
    return row


def run_lammps(binary, state, setting, threads, steps, warm, prefix):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    cmd = [
        binary,
        "-in",
        str(HERE / "in.nacl"),
        "-var",
        "PREFIX",
        str(prefix),
        "-var",
        "WARM",
        str(warm),
        "-var",
        "STEPS",
        str(steps),
        "-log",
        f"{prefix}.lmp.t{threads}.log",
        "-screen",
        "none",
    ]
    if threads > 1:
        cmd += ["-sf", "omp", "-pk", "omp", str(threads)]
    proc = subprocess.run(cmd, check=False, env=env)
    log = Path(f"{prefix}.lmp.t{threads}.log")
    text = log.read_text() if log.exists() else ""
    # Judge the run by its log: some LAMMPS builds abort in teardown after a
    # complete run, and that exit status says nothing about the timings.
    if "Total wall time" not in text:
        raise RuntimeError(
            f"LAMMPS exited {proc.returncode} before finishing; see {log}"
        )
    if proc.returncode != 0:
        print(
            f"note: LAMMPS exited {proc.returncode} after a complete run ({log})",
            file=sys.stderr,
        )
    loop = re.findall(r"Loop time of ([0-9.eE+-]+) on .* for (\d+) steps", text)[-1]
    if int(loop[1]) != steps:
        raise RuntimeError(f"LAMMPS ran {loop[1]} steps, expected {steps}")
    nk = int(re.findall(r"KSpace vectors: actual max1d max3d = (\d+)", text)[-1])
    row = {
        "engine": "lammps",
        "state": state,
        "setting": setting,
        "threads": threads,
        "nk": nk,
        "ms": 1e3 * float(loop[0]) / steps,
    }
    for b in BUCKETS:
        row[b] = 0.0
    last = text[text.rfind("MPI task timing breakdown") :]
    for line in last.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if cells[0] in LAMMPS_SECTIONS and len(cells) >= 3 and cells[2]:
            row[LAMMPS_SECTIONS[cells[0]]] += 1e3 * float(cells[2]) / steps
    return row


def median_runs(rows):
    """One row per (engine, state, setting, threads): the run whose loop time
    is the median (the lower middle for an even count), so its components
    belong to a real run."""
    runs = {}
    for r in rows:
        runs.setdefault(
            (r["engine"], r["state"], r["setting"], r["threads"]), []
        ).append(r)
    pick = {}
    for key, group in runs.items():
        mid = statistics.median_low([g["ms"] for g in group])
        pick[key] = next(g for g in group if g["ms"] == mid)
    return pick, {key: len(group) for key, group in runs.items()}


def summarize(out):
    rows = [
        json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()
    ]
    engines = list(dict.fromkeys(r["engine"] for r in rows))
    threads = sorted({r["threads"] for r in rows})
    cases = list(dict.fromkeys((r["state"], r["setting"]) for r in rows))
    pick, counts = median_runs(rows)
    print(
        f"runs per cell: {min(counts.values())}-{max(counts.values())} (median shown)\n"
    )

    print("## ms/step (loop)\n")
    print(
        "| state | setting | engine | k-vectors | "
        + " | ".join(f"{t} thr" for t in threads)
        + " |"
    )
    print("|---" * (4 + len(threads)) + "|")
    for state, setting in cases:
        for e in engines:
            got = [pick.get((e, state, setting, t)) for t in threads]
            nk = next((g["nk"] for g in got if g), "")
            cells = [f"{g['ms']:.3f}" if g else "" for g in got]
            print(f"| {state} | {setting} | {e} | {nk} | " + " | ".join(cells) + " |")
    if "lammps" in engines:
        print("\n## ms/step relative to LAMMPS (engine / lammps)\n")
        print(
            "| state | setting | engine | "
            + " | ".join(f"{t} thr" for t in threads)
            + " |"
        )
        print("|---" * (3 + len(threads)) + "|")
        for state, setting in cases:
            for e in engines:
                if e == "lammps":
                    continue
                cells = []
                for t in threads:
                    a = pick.get((e, state, setting, t))
                    b = pick.get(("lammps", state, setting, t))
                    cells.append(f"{a['ms'] / b['ms']:.2f}" if a and b else "")
                print(f"| {state} | {setting} | {e} | " + " | ".join(cells) + " |")
    for state, setting in cases:
        print(f"\n## {state}, {setting}: ms/step per component\n")
        print("| engine | threads | " + " | ".join(BUCKETS) + " | loop |")
        print("|---" * (3 + len(BUCKETS)) + "|")
        for e in engines:
            for t in threads:
                g = pick.get((e, state, setting, t))
                if g:
                    print(
                        f"| {e} | {t} | "
                        + " | ".join(f"{g[b]:.3f}" for b in BUCKETS)
                        + f" | {g['ms']:.3f} |"
                    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--atv", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument(
        "--lmp", help="LAMMPS binary with KSPACE (+ OPENMP for threads > 1)"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8, 16, 64])
    ap.add_argument("--states", nargs="+", default=["liquid", "fluid"])
    ap.add_argument("--settings", nargs="+", default=["paper", "accuracy"])
    ap.add_argument("--steps", type=int, default=1000,
                    help="warm-up and measured steps per engine")
    ap.add_argument("--repeats", type=int, default=1, help="runs per cell")
    ap.add_argument(
        "--thermostat",
        choices=("gauss", "config"),
        default="gauss",
        help="Atomiverse thermostat (LAMMPS always runs fix nvt)",
    )
    ap.add_argument("--summarize", action="store_true", help="only print the tables")
    a = ap.parse_args()
    if not a.summarize:
        if not a.atv:
            sys.exit("give at least one --atv LABEL=PATH")
        a.out.mkdir(parents=True, exist_ok=True)
        atv = [spec.split("=", 1) for spec in a.atv]
        with open(a.out / "results.jsonl", "a") as log:
            for state in a.states:
                for setting in a.settings:
                    variant = f"{state}-{setting}" + (
                        "-config" if a.thermostat == "config" else "")
                    # atv_perf writes PREFIX.data / PREFIX.lammps (in.nacl).
                    prefix = a.out / f"md.nacl-ewald--{variant}"
                    for t in a.threads:
                        for _ in range(a.repeats):
                            rows = [
                                run_atv(
                                    label,
                                    path,
                                    state,
                                    setting,
                                    t,
                                    a.steps,
                                    a.out,
                                    a.thermostat,
                                )
                                for label, path in atv
                            ]
                            if a.lmp:
                                rows.append(
                                    run_lammps(
                                        a.lmp,
                                        state,
                                        setting,
                                        t,
                                        a.steps,
                                        a.steps,
                                        prefix,
                                    )
                                )
                            for row in rows:
                                log.write(json.dumps(row) + "\n")
                                log.flush()
                                print(json.dumps(row), flush=True)
    summarize(a.out)


if __name__ == "__main__":
    main()
