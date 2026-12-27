"""Compare AM1 gradients on shared snapshots of two short NVE trajectories."""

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


def system(deck):
    import atomiverse as av
    import molpy
    import numpy as np

    numbers, xyz, charge = read_deck(deck)
    mass = {1: 1.008, 6: 12.011, 8: 15.999, 9: 18.998, 35: 79.904}
    atoms = dict(zip("xyz", np.asarray(xyz).T))
    atoms["atomic_number"] = np.asarray(numbers, dtype=np.uint32)
    atoms["mass"] = np.array([mass[z] for z in numbers])
    for key in ("vx", "vy", "vz"):
        atoms[key] = np.zeros(len(numbers))
    frame = molpy.Frame({"atoms": atoms})
    frame.meta["units_style"] = "metal"
    method = av.AM1(
        charge, device="cpu", max_iter=1000, density_tol=1e-8, energy_tol=1e-8 / 23.061
    )
    return frame, method


def single_point():
    import numpy as np

    frame, method = system(Path(sys.argv[1]))
    method.forces(frame)
    result = method.last_result()
    if not result.converged or not np.isfinite(result.forces_ev_a).all():
        raise ValueError("AM1 forces unavailable")
    print(json.dumps(result.iterations))


def snapshots(source):
    import atomiverse as av
    import numpy as np

    frame, method = system(source)
    md = av.MD(device="cpu", units="metal")
    md.set_integrator(av.VelocityVerlet(0.1 / 1000))
    md.set_evaluator(method)
    header, rows = source.read_text().split("\n /\n")
    header = header.replace(
        "printcharges=1,", "printcharges=1, tight_p_conv=1, verbosity=4,"
    )
    labels = [row.split()[:2] for row in rows.splitlines() if row.strip()]
    previous = np.array(read_deck(source)[1])
    for step in (1, 2):
        md.enable_profiling()
        md.run(frame, 1)
        profile = md.profile()
        result = method.last_result()
        xyz = np.column_stack([frame["atoms"][key] for key in "xyz"])
        if (
            profile["steps"] != 1
            or profile["incomplete"]
            or not result.converged
            or not np.isfinite(xyz).all()
            or np.array_equal(xyz, previous)
        ):
            raise ValueError(f"incomplete AM1 step {step}")
        previous = xyz
        sites = {s["key"]: s["total_s"] for s in profile["sites"]}
        verlet = sum(
            sites[f"md/{phase}_integrate/velocity_verlet"]
            for phase in ("initial", "final")
        )
        overhead = profile["loop_seconds"] - sites["md/force/nested_driver"]
        print(
            len(labels),
            "atoms, step",
            step,
            "cycles",
            result.iterations,
            "propagation_s",
            overhead,
            "verlet_s",
            verlet,
            flush=True,
        )
        yield (
            header
            + "\n /\n"
            + "".join(
                f"{number} {symbol} {x:.15f} {y:.15f} {z:.15f}\n"
                for (number, symbol), (x, y, z) in zip(labels, xyz, strict=True)
            )
        )


def benchmark(source, sqm, threads):
    size = len(read_deck(source)[0])
    print(
        size,
        "atoms, threads",
        threads,
        "load",
        os.getloadavg(),
        "both: ΔE=1e-8 kcal/mol, ΔP=1e-8, max_iter=1000, analytic gradient",
        flush=True,
    )
    samples = list(snapshots(source))
    cpu, oracle = [], []
    with tempfile.TemporaryDirectory() as tmp:
        deck = Path(tmp) / "sqm.in"
        for trial in range(6):
            cpu_s = sqm_s = 0
            for step, sample in enumerate(samples, 1):
                deck.write_text(sample)
                start = time.perf_counter()
                out = subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        "from bomd import single_point; single_point()",
                        deck,
                    ],
                    cwd=HERE,
                    text=True,
                )
                elapsed = time.perf_counter() - start
                cpu_s += elapsed
                print(
                    size,
                    "atoms, trial",
                    trial,
                    "step",
                    step,
                    "CPU",
                    elapsed,
                    "cycles",
                    json.loads(out.strip().splitlines()[-1]),
                    flush=True,
                )
                start = time.perf_counter()
                subprocess.run(
                    [sqm, "-O", "-i", "sqm.in", "-o", "sqm.out"],
                    cwd=tmp,
                    check=True,
                    capture_output=True,
                )
                elapsed = time.perf_counter() - start
                sqm_s += elapsed
                text = (Path(tmp) / "sqm.out").read_text()
                for field in ("Density matrix change", "Energy change"):
                    value = re.search(field + r"\s*:\s*(\S+)", text)[1]
                    if float(value.replace("D", "E")) != 1e-8:
                        raise ValueError((field, value))
                if (
                    "Calculation Completed" not in text
                    or "Forces on QM atoms" not in text
                ):
                    raise ValueError("SQM gradient missing")
                print(
                    size,
                    "atoms, trial",
                    trial,
                    "step",
                    step,
                    re.search("AMBER SQM VERSION .*", text)[0],
                    elapsed,
                    re.search("SCF Converged to .*", text)[0],
                    [s for s in text.splitlines() if "diag_routine=" in s],
                    flush=True,
                )
            if trial:
                cpu.append(cpu_s)
                oracle.append(sqm_s)
    ratio = min(oracle) / min(cpu)
    speed = f"{ratio:.2f}x faster" if ratio >= 1 else f"{1 / ratio:.2f}x slower"
    print(
        size,
        "atoms, t_s",
        min(cpu),
        "t_oracle_s",
        min(oracle),
        speed,
        "than SQM, load",
        os.getloadavg(),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqm", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    os.environ.update(
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
        OMP_MAX_ACTIVE_LEVELS="1",
    )
    for key in ("OMP_PROC_BIND", "OMP_PLACES"):
        os.environ.pop(key, None)
    for name in ("trimer205.sqm.in", "chain674.sqm.in"):
        benchmark(HERE / name, args.sqm.resolve(), args.threads)


if __name__ == "__main__":
    main()
