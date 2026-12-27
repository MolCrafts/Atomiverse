"""Alternate warmed public MD runs with single-rank LAMMPS wall/morse."""

import argparse
import json
import os

import numpy as np
from bulk import COUNT, STEPS, cpu, reference, slab


def measure(pairs):
    inputs = slab()
    cpu_time, energy = cpu(*inputs, pairs)
    lammps_time, expected, version = reference(*inputs, pairs)
    np.testing.assert_allclose(energy, expected, rtol=1e-8, atol=0)
    print(
        json.dumps(
            {
                "atoms": COUNT,
                "steps": STEPS,
                "pairs": pairs,
                "version": version,
                "cpu": cpu_time,
                "lammps": lammps_time,
                "load": os.getloadavg(),
                "threads": os.environ["OMP_NUM_THREADS"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps({"initial_load": os.getloadavg()}))
    for _ in range(args.repeat):
        measure(False)
        measure(True)
