"""Time alternating public MD runs on the same binary ZBL liquid.

Run with OMP_NUM_THREADS=1, a single MPI rank and both Python modules
available. The temporary LAMMPS data file is written before timing.
"""

import argparse
import json
import os

import numpy as np
from bulk import ATOMS, CUTOFF, DENSITY, DT, SKIN, cpu_run, liquid, oracle, oracle_run

if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 for both engines")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=ATOMS, help="perfect cube")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    count, steps = args.atoms, args.steps
    if min(count, steps, args.repeats) < 1:
        parser.error("atoms, steps and repeats must be positive")
    try:
        system = liquid(count)
    except ValueError as error:
        parser.error(str(error))
    with oracle(*system) as (sim, path):
        info = {
            "atoms": count,
            "density": DENSITY,
            "steps": steps,
            "threads": 1,
            "lammps": sim.version(),
            "dt": DT,
            "skin": SKIN,
            "cutoff": CUTOFF,
            "load_before": os.getloadavg(),
        }
        times = []
        for trial in range(args.repeats):
            cpu = cpu_run(*system, steps)
            ref = oracle_run(sim, path, steps)
            np.testing.assert_allclose(
                cpu[1], ref[1] * (14.399645478487878 / 14.399645), rtol=1e-8, atol=0
            )
            print(
                json.dumps(
                    dict(
                        **info,
                        trial=trial,
                        t_s=cpu[0],
                        t_oracle_s=ref[0],
                        energies=cpu[1:],
                        reference=ref[1:],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
            times.append((cpu[0], ref[0]))
        best, best_ref = np.min(times, axis=0)
        print(
            json.dumps(
                dict(**info, t_s=best, t_oracle_s=best_ref, load_after=os.getloadavg())
            )
        )
