"""Capture fresh, isolated QE 7.6 PW86PBE and PBE control calculations."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.framework.provenance import file_hash
from benchmarks.periodic.adapters import check_qe_xc, qe_observables
from benchmarks.periodic.bench_pw import SPEC


def capture(pw, source, row, destination):
    with TemporaryDirectory() as scratch:
        files = [source / "input.in", *source.glob("*.gth")]
        for path in files:
            shutil.copyfile(path, Path(scratch) / path.name)
        start = perf_counter()
        process = subprocess.run(
            [pw, "-in", "input.in"], cwd=scratch, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        seconds = perf_counter() - start
    output = process.stdout
    destination.write_text(output)
    process.check_returncode()
    version, values = qe_observables(output, row.systems[0], fermi_dirac=True)
    if version != "7.6":
        raise ValueError(f"Expected QE 7.6, got {version}")
    report = check_qe_xc(output, row.model["xc"])
    threads = int(os.environ["OMP_NUM_THREADS"])
    for label, expected in [("MPI processes", 1), ("Threads/MPI process", threads)]:
        match = re.search(rf"{label}:\s*(\d+)", output)
        if not match or int(match[1]) != expected:
            raise ValueError(f"Expected {expected} {label}, see {destination}")
    return dict(case=source.name, version=version, xc=report, ranks=1, threads=threads,
                seconds=seconds, iterations=int(re.findall(
                    r"convergence has been achieved in\s+(\d+)", output)[-1]),
                sha256={p.name: file_hash(p) for p in [pw, *files, destination]},
                **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pw", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = {row.id[3:].replace(".", "-"): row for row in SPEC.rows}
    pins = {}
    for case in args.cases:
        pins[case] = capture(args.pw.resolve(), args.inputs / case, rows[case],
                             args.output.with_name(case + ".out"))
        print(json.dumps(pins[case]), flush=True)
    args.output.write_text(json.dumps(pins, indent=2) + "\n")


if __name__ == "__main__":
    main()
