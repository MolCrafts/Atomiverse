"""Time one type-selected force projection on the equilibrated LJ liquid."""

import argparse
import json
import os

import numpy as np

from benchmarks.compare.viscous.bulk import DT, N, STEPS, cpu_run, lammps_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cpu", "lammps"])
    parser.add_argument("style", choices=["lineforce", "planeforce"])
    parser.add_argument(
        "input", help="gravity.npz from compare/gravity/bulk.py prepare"
    )
    args = parser.parse_args()
    with np.load(args.input) as data:
        types, x, v = data["types"], data["x"], data["v"]
    if types.shape != (N,) or x.shape != (N, 3) or v.shape != (N, 3):
        raise ValueError(f"Expected types, positions and velocities for {N} atoms")
    before = os.getloadavg()
    if args.mode == "cpu":
        from atomiverse.md import FixLineForce, FixPlaneForce

        projection = FixLineForce if args.style == "lineforce" else FixPlaneForce
        elapsed, pe = cpu_run(types, x, v, evaluator=projection(2, -3, 5, type_id=1))
    else:
        elapsed, pe = lammps_run(
            types,
            x,
            v,
            fix=f"group selected type 1\nfix project selected {args.style} 2 -3 5",
        )
    print(
        json.dumps(
            dict(
                mode=args.mode,
                style=args.style,
                lammps=20250722,
                n=N,
                steps=STEPS,
                dt=DT,
                units="lj",
                density=0.8,
                cutoff=2.5,
                skin=0.3,
                threads=int(os.environ["OMP_NUM_THREADS"]),
                before=before,
                after=os.getloadavg(),
                pe=pe,
                **{"t_s" if args.mode == "cpu" else "t_oracle_s": elapsed},
            ),
            allow_nan=False,
        )
    )
