"""Alternate cold combined force/stress solves on replicated polar water."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import atomiverse as av
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "regressions/semiempirical/dftb2"))
from dftb2_k import DECK, method, water_cell

sys.path.insert(0, str(ROOT / "tools/tb_oracle"))
from pin_dftb2_k import BOHR, HA, tagged


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", type=Path, required=True)
    p.add_argument("--sk-dir", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=3, help="Copies per cell edge")
    args = p.parse_args()
    threads = int(os.environ["OMP_NUM_THREADS"])
    if int(os.environ["OPENBLAS_NUM_THREADS"]) != threads:
        p.error("Set matching OpenMP and BLAS thread counts")
    frame = water_cell(args.repeat)
    frame.meta["units_style"] = "metal"
    block = frame["atoms"]
    n = len(block["x"])
    # Explicit inversion representatives in the order used by Atomiverse.
    hsd = DECK.read_text().replace("PLACEHOLDER_SK_DIR", str(args.sk_dir.resolve()))
    hsd = re.sub(
        r"KPointsAndWeights = \{[^}]*\}",
        """KPointsAndWeights = {
    -0.3333333333333333 0 0 2
     0                  0 0 1
  }""",
        hsd,
    )
    common = dict(
        atoms=n,
        orbitals=n * 2,
        threads=threads,
        reference="DFTB+ 26.1",
        mesh=[3, 1, 1],
        weights=[2 / 3, 1 / 3],
        scc_tol=1e-11,
        max_scc=200,
        mixing=0.3,
        history=6,
        ewald_accuracy=1e-11,
        load_before=os.getloadavg(),
    )
    print(json.dumps(common), flush=True)
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "dftb_in.hsd").write_text(hsd)
        with (work / "geo.gen").open("w") as gen:
            print(n, "S\nO H", file=gen)
            for i, (z, x, y, zc) in enumerate(
                zip(*(block[key] for key in ("atomic_number", "x", "y", "z"))), 1
            ):
                print(i, 1 if z == 8 else 2, x, y, zc, file=gen)
            print("0 0 0", file=gen)
            np.savetxt(gen, np.eye(3) * 7 * args.repeat)
        for trial in range(5):
            d = method()
            driver = av.Evaluate(units="metal").set_evaluator(d)
            start = time.perf_counter()
            driver.run(frame)
            cpu = time.perf_counter() - start
            if not any(d.last_stress()) or not np.any(frame["atoms"]["fx"]):
                raise RuntimeError("Expected forces and stress from Evaluate")
            start = time.perf_counter()
            output = subprocess.check_output(
                [args.executable.resolve()], cwd=work, text=True
            )
            oracle = time.perf_counter() - start
            if (
                "DFTB+ release 26.1 " not in output
                or "SCC converged" not in (work / "detailed.out").read_text()
            ):
                raise ValueError(output)
            iterations, residual = re.findall(
                r"^\s*(\d+)\s+[-+.\dE]+\s+[-+.\dE]+\s+([-+.\dE]+)\s*$", output, re.M
            )[-1]
            tag = (work / "results.tag").read_text()
            energy = tagged(tag, "mermin_energy", ())[0] * HA
            reference_force = (
                np.reshape(tagged(tag, "forces", (3, n)), (n, 3)) * HA / BOHR
            )
            forces = np.column_stack(
                [frame["atoms"][key] for key in ("fx", "fy", "fz")]
            )
            reference_stress = (
                np.reshape(tagged(tag, "stress", (3, 3)), (3, 3), order="F")
                * HA
                / BOHR**3
            )
            stress = np.asarray(d.last_stress())[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
            samples.append((cpu, oracle))
            print(
                json.dumps(
                    dict(
                        trial=trial,
                        atoms=n,
                        reference=common["reference"],
                        t_s=cpu,
                        t_oracle_s=oracle,
                        iterations=d.last_scc_iterations(),
                        oracle_iterations=int(iterations),
                        residual=d.last_scc_residual(),
                        oracle_residual=float(residual),
                        energy_eV=d.last_energy(),
                        oracle_eV=energy,
                        max_force_error_eV_A=np.max(abs(forces - reference_force)),
                        max_stress_error_eV_A3=np.max(abs(stress - reference_stress)),
                    )
                ),
                flush=True,
            )
    cpu, oracle = np.min(samples, axis=0)
    speed = (
        f"{oracle / cpu:.2f}x faster than"
        if oracle >= cpu
        else f"{cpu / oracle:.2f}x slower than"
    )
    print(
        json.dumps(
            dict(
                **common,
                load_after=os.getloadavg(),
                t_s=cpu,
                t_oracle_s=oracle,
                speed=speed + " DFTB+ 26.1",
            )
        )
    )


if __name__ == "__main__":
    main()
