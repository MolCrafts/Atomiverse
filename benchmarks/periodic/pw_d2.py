"""Time public PW forces and stress against QE 7.6 on displaced periodic SiC."""

import argparse
import itertools
import json
import os
import re
import runpy
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from tools.qe_oracle import pin_periodic_dispersion as oracle

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "regressions/pw/d2-dispersion"


def sic16():
    """Double each primitive vector, FFT dimension and corresponding site range."""
    header, geometry = (
        (CASE / "qe/sic-on.in").read_text().split("CELL_PARAMETERS angstrom\n")
    )
    cell, sites = geometry.split("ATOMIC_POSITIONS angstrom\n")
    lattice = np.fromstring(cell, sep=" ").reshape(3, 3)
    header = header.replace("nat=2,", "nat=16,").replace("nbnd=4,", "nbnd=32,")
    header = re.sub(r"(nr[123]s?)=16,", r"\g<1>=32,", header)
    header = header.replace("conv_thr=1.0d-12", "conv_thr=1.0d-9")
    header = header.replace("diago_thr_init=1.0d-12", "diago_thr_init=1.0d-9")
    rows = [header + "CELL_PARAMETERS angstrom"]
    rows.extend(" ".join(f"{x:.10f}" for x in row) for row in 2 * lattice)
    rows.append("ATOMIC_POSITIONS angstrom")
    for shift in itertools.product(range(2), repeat=3):
        for line in sites.split("K_POINTS")[0].splitlines():
            element, *xyz = line.split()
            position = np.array(xyz, float) + shift @ lattice
            rows.append(element + " " + " ".join(f"{x:.10f}" for x in position))
    return "\n".join([*rows, "K_POINTS gamma", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=["sic16"], required=True)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    replay = runpy.run_path(str(CASE / "python.py"))["replay"]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"{args.system}.in"
        path.write_text(sic16())
        for potential in oracle.PSEUDOPOTENTIALS[2:]:
            shutil.copy(ROOT / potential, directory)
        print(
            json.dumps(
                dict(
                    system=args.system,
                    load=os.getloadavg(),
                    density_tol=1e-9,
                    qe_conv_thr_ry=1e-9,
                    qe_diago_thr_init=1e-9,
                    ions="fixed",
                    bands=32,
                    omp=os.getenv("OMP_NUM_THREADS"),
                    blas=os.getenv("OPENBLAS_NUM_THREADS"),
                )
            )
        )
        times = []
        for index in range(args.repeat + 1):
            start = time.perf_counter()
            record = replay(path)
            cpu = time.perf_counter() - start
            start = time.perf_counter()
            output = subprocess.run(
                ["pw.x", "-in", path.name],
                cwd=directory,
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
            qe = time.perf_counter() - start
            pin = oracle.parse(output.stdout, 16)
            errors = oracle.maxima(record, pin)
            iterations = re.search(
                r"convergence has been achieved in\s+(\d+)", output.stdout
            )
            print(
                json.dumps(
                    dict(
                        warmup=index == 0,
                        cpu_s=cpu,
                        qe76_s=qe,
                        iterations=record["iterations"],
                        qe_iterations=int(iterations[1]),
                        energy_ha=record["energy"],
                        qe_ha=pin["energy"],
                        errors=errors,
                    )
                ),
                flush=True,
            )
            if any(errors[key] > limit for key, limit in oracle.LIMITS.items()):
                raise ValueError("SiC16 exceeds the archived QE total tolerances")
            if index:
                times.append((cpu, qe))
        print(
            json.dumps(
                dict(
                    load=os.getloadavg(),
                    t_s=min(t[0] for t in times),
                    t_oracle_s=min(t[1] for t in times),
                )
            )
        )


if __name__ == "__main__":
    main()
