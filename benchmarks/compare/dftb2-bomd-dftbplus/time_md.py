"""Run from the root with PYTHONPATH=. and matched OMP and BLAS thread counts."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
from regressions.semiempirical.dftb2.bomd import WATER, VELOCITY, WaterMD, HA
from tools.tb_oracle.pin_dftb2_bomd import DECK, link_mio, scc_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sk-dir", type=Path, required=True)
    parser.add_argument("--waters", type=int, default=128)
    args = parser.parse_args()
    n = args.waters
    side = int(np.ceil(np.cbrt(n)))
    centers = np.indices((side,) * 3).reshape(3, -1).T[:n] * 3.2
    positions = (centers[:, None, :] + WATER).reshape(-1, 3)
    geometry = [f"{3 * n} C", "O H"]
    for i, (x, y, z) in enumerate(positions):
        geometry.append(f"{i + 1} {1 if i % 3 == 0 else 2} {x:.17g} {y:.17g} {z:.17g}")
    velocities = "".join(f"{x} {y} {z}\n" for x, y, z in VELOCITY) * n
    deck = DECK.read_text()
    deck = (
        deck[: deck.index("Velocities")]
        + "Velocities [AA/ps] = {\n"
        + velocities
        + deck[deck.index("}", deck.index("Velocities")) :]
    )
    print(
        json.dumps(
            dict(
                atoms=3 * n,
                load=os.getloadavg(),
                threads=os.environ["OMP_NUM_THREADS"],
                blas=os.environ["OPENBLAS_NUM_THREADS"],
                both="mio-1-1, neutral singlet, SCC 1e-10 e, cap 200, NVE 8 x 0.1 fs, every state",
            )
        ),
        flush=True,
    )
    cpu = []
    oracle = []
    for _ in range(5):
        run = WaterMD(positions, 0.1)
        counts = []
        start = perf_counter()
        for step in range(9):
            run.md.run(run.frame, int(step > 0))
            counts.append(run.method.last_scc_iterations())
            state = run.state()
        cpu.append(perf_counter() - start)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            link_mio(folder, args.sk_dir)
            (folder / "geo.gen").write_text("\n".join(geometry) + "\n")
            (folder / "dftb_in.hsd").write_text(deck)
            start = perf_counter()
            stdout = subprocess.check_output(["dftb+"], cwd=folder, text=True)
            oracle.append(perf_counter() - start)
            iterations = [i for i, _ in scc_records(stdout, 1e-10)]
            energy = (
                float(
                    (folder / "md.out")
                    .read_text()
                    .rsplit("Potential Energy:", 1)[1]
                    .split()[0]
                )
                * HA
            )
            if len(iterations) != 9 or not abs(energy - state["potential"]) <= n * 1e-4:
                raise ValueError((iterations, energy, state["potential"]))
        print(
            json.dumps(
                dict(
                    version="DFTB+ 26.1",
                    atoms=3 * n,
                    t_s=cpu[-1],
                    t_oracle_s=oracle[-1],
                    cpu_scc=counts,
                    oracle_scc=iterations,
                    energy=state["potential"],
                    oracle_energy=energy,
                )
            ),
            flush=True,
        )
    print(
        json.dumps(
            dict(
                version="DFTB+ 26.1",
                atoms=3 * n,
                load=os.getloadavg(),
                t_s=min(cpu),
                t_oracle_s=min(oracle),
            )
        )
    )


if __name__ == "__main__":
    main()
