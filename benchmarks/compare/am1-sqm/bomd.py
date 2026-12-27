"""Alternate cold AM1 energy and gradient calls on the 674-atom chain."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from run import HERE, read_deck

# Both processes read the same deck, including setup in the reported wall time.
CHILD = """
import json, sys
import atomiverse as av
import molpy
import numpy as np
from pathlib import Path
from run import read_deck
z, xyz, charge = read_deck(Path(sys.argv[1]))
x, y, zpos = np.asarray(xyz).T
frame = molpy.Frame({"atoms": {"atomic_number": np.asarray(z, dtype=np.uint32),
                               "x": x, "y": y, "z": zpos}})
frame.meta["units_style"] = "metal"
am1 = av.AM1(charge, device="cpu", max_iter=1000,
             density_tol=1e-8, energy_tol=1e-8 / 23.061)
am1.forces(frame)
result = am1.last_result()
if not result.converged or not np.isfinite(result.forces_ev_a).all():
    raise ValueError("AM1 forces unavailable")
print(json.dumps(result.iterations))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqm", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
        OMP_MAX_ACTIVE_LEVELS="1",
    )
    for key in ("OMP_PROC_BIND", "OMP_PLACES"):
        env.pop(key, None)
    source = HERE / "chain674.sqm.in"
    print(
        len(read_deck(source)[0]),
        "atoms, threads",
        args.threads,
        "load",
        os.getloadavg(),
        "both: ΔE=1e-8 kcal/mol, ΔP=1e-8, max_iter=1000, analytic gradient",
        flush=True,
    )
    cpu, oracle = [], []
    with tempfile.TemporaryDirectory() as tmp:
        deck = Path(tmp) / "sqm.in"
        deck.write_text(
            source.read_text().replace(
                "printcharges=1,", "printcharges=1, tight_p_conv=1, verbosity=4,"
            )
        )
        for _ in range(5):
            start = time.perf_counter()
            out = subprocess.check_output(
                [sys.executable, "-c", CHILD, deck], cwd=HERE, env=env, text=True
            )
            cpu.append(time.perf_counter() - start)
            print(
                "CPU",
                cpu[-1],
                "cycles",
                json.loads(out.strip().splitlines()[-1]),
                flush=True,
            )
            start = time.perf_counter()
            subprocess.run(
                [args.sqm.resolve(), "-O", "-i", "sqm.in", "-o", "sqm.out"],
                cwd=tmp,
                env=env,
                check=True,
                capture_output=True,
            )
            oracle.append(time.perf_counter() - start)
            text = (Path(tmp) / "sqm.out").read_text()
            for field in ("Density matrix change", "Energy change"):
                value = re.search(field + r"\s*:\s*(\S+)", text)[1]
                if float(value.replace("D", "E")) != 1e-8:
                    raise ValueError((field, value))
            if "Calculation Completed" not in text or "Forces on QM atoms" not in text:
                raise ValueError("SQM gradient missing")
            print(
                re.search("AMBER SQM VERSION .*", text)[0],
                oracle[-1],
                re.search("SCF Converged to .*", text)[0],
                [s for s in text.splitlines() if "diag_routine=" in s],
                flush=True,
            )
    ratio = min(oracle) / min(cpu)
    speed = f"{ratio:.2f}x faster" if ratio >= 1 else f"{1 / ratio:.2f}x slower"
    print(
        "674 atoms, t_s",
        min(cpu),
        "t_oracle_s",
        min(oracle),
        speed,
        "than SQM, load",
        os.getloadavg(),
    )


if __name__ == "__main__":
    main()
