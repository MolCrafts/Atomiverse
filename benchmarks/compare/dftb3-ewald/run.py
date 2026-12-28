"""Time periodic DFTB3 water forces at Γ, alternating engines by default."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "tools/tb_oracle/inputs/dftbplus/dftb3-ewald/bulk"
REGRESSION = ROOT / "regressions/semiempirical/dftb3"
sys.path.insert(0, str(ROOT / "tools/tb_oracle"))
from pin_dftb2_k import BOHR, HA, tagged


def cpu():
    from dampxh import av, method, molecule

    frame = molecule(CASE.name, CASE.parent)
    solver = method(av.DftbBoundary.lattice)
    start = perf_counter()
    forces = solver.forces(frame)
    elapsed = perf_counter() - start
    return (
        elapsed,
        av.__version__,
        solver.last_scc_iterations(),
        solver.last_scc_residual(),
        frame.meta["energy"],
        forces,
    )


def dftbplus():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(CASE / "geo.gen", work)
        sk = Path(os.environ["ATV_DFTBPLUS_SK_3OB"]).resolve()
        deck = (CASE / "dftb_in.hsd").read_text()
        (work / "dftb_in.hsd").write_text(
            deck.replace('Prefix = "./"', f'Prefix = "{sk}/"')
        )
        start = perf_counter()
        output = subprocess.check_output(["dftb+"], cwd=work, text=True)
        elapsed = perf_counter() - start
        if "SCC converged" not in (work / "detailed.out").read_text():
            raise RuntimeError(output)
        version = next(
            line.strip() for line in output.splitlines() if "DFTB+ release" in line
        )
        steps, residual = re.findall(
            r"^\s*(\d+)\s+[-+.\dE]+\s+[-+.\dE]+\s+([-+.\dE]+)\s*$", output, re.M
        )[-1]
        energy, forces = observables((work / "results.tag").read_text())
        return elapsed, version, int(steps), float(residual), energy, forces


def observables(tag):
    energy = tagged(tag, "mermin_energy", ())[0] * HA
    forces = np.reshape(tagged(tag, "forces", (3, 192)), (192, 3)) * HA / BOHR
    return energy, forces


def main():
    engines = {"cpu": cpu, "dftbplus": dftbplus}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=engines, help="Time only this engine")
    parser.add_argument(
        "--repeat", type=int, default=5, help="Measured runs after one warm-up"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.engine:
        engines = {args.engine: engines[args.engine]}

    sys.path.insert(0, str(REGRESSION))
    bulk = (
        (REGRESSION / "ewald.tag").read_text().split("CASE bulk\n")[1].split("CASE ")[0]
    )
    ref_energy, ref_forces = observables(bulk)
    load_before = os.getloadavg()
    best = {}
    for trial in range(-1, args.repeat):
        for name, solve in engines.items():
            elapsed, version, steps, residual, energy, forces = solve()
            de = abs(energy - ref_energy)
            df = np.max(abs(forces - ref_forces))
            print(
                json.dumps(
                    dict(
                        engine=name,
                        version=version,
                        trial=trial,
                        atoms=192,
                        threads=os.getenv("OMP_NUM_THREADS"),
                        scc_tol=1e-10,
                        max_scc=200,
                        ewald_tol=1e-13,
                        iterations=steps,
                        residual=residual,
                        t_s=elapsed,
                        energy_eV=energy,
                        error_eV=de,
                        max_force_error_eV_A=df,
                    )
                ),
                flush=True,
            )
            if not (de <= 1e-6 and df <= 1e-5 and residual <= 1e-10):
                raise ValueError(f"{name} failed the bulk DFTB3 check")
            if trial >= 0:
                best[name] = min(elapsed, best.get(name, elapsed))
    print(
        json.dumps(
            dict(best_s=best, load_before=load_before, load_after=os.getloadavg())
        )
    )


if __name__ == "__main__":
    main()
