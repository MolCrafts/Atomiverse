"""Time alternating public MD runs on the same binary Mie liquid.

Run with OMP_NUM_THREADS=1, a single MPI rank and both Python modules
available. The temporary LAMMPS data file is written before timing.
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import molpy
import numpy as np
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import MieCut
from lammps import lammps

DENSITY = 0.8
CUTOFF = 2.5
SKIN = 0.3
DT = 0.002
PARAMS = [[1.0, 1.0, 13.5, 5.25], [0.8, 0.95, 10.2, 6.3]]


def cpu_run(side, kind, xyz, velocity, steps, pair):
    count = len(kind)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(side)
    atoms = molpy.Block()
    atoms.insert("mass", np.ones(count))
    atoms.insert("tag", np.arange(1, count + 1, dtype=np.int32))
    atoms.insert("type_id", kind.copy())
    for i, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, i].copy())
        atoms.insert("v" + key, velocity[:, i].copy())
    frame["atoms"] = atoms
    md = MD(device="cpu", units="lj")
    md.enable_profiling("off")
    md.set_integrator(VelocityVerlet(DT))
    md.set_neighbor(NeighborList(CUTOFF, SKIN))
    md.set_evaluator(pair)
    md.set_thermo(steps)
    start = perf_counter()
    md.run(frame, steps)
    return perf_counter() - start, frame.meta["energy"]


def oracle_run(sim, path, steps, interaction):
    sim.commands_string(f"""clear
units lj
atom_style atomic
boundary p p p
read_data "{path}"
{interaction}
neighbor {SKIN} bin
neigh_modify every 1 delay 0 check yes
fix stepper all nve
timestep {DT}
thermo {steps}
thermo_style custom step pe press
thermo_modify norm no
""")
    start = perf_counter()
    sim.command(f"run {steps} post no")
    return perf_counter() - start, sim.get_thermo("pe")


def compare(pair, interaction, description, *, warmup=True):
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 for both engines")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--atoms", type=int, default=46656, help="perfect cube")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    count, steps = args.atoms, args.steps
    if min(count, steps, args.repeats) < 1:
        parser.error("atoms, steps and repeats must be positive")
    width = round(count ** (1 / 3))
    side = (count / DENSITY) ** (1 / 3)
    if width**3 != count or side <= 2 * (CUTOFF + SKIN):
        parser.error(
            "atoms must be a perfect cube with side longer than two neighbor radii"
        )
    rng = np.random.default_rng(215)
    xyz = (np.indices((width,) * 3).reshape(3, count).T + 0.5) * side / width
    xyz += rng.uniform(-0.03, 0.03, xyz.shape)
    velocity = rng.normal(0, 1, xyz.shape)
    velocity -= velocity.mean(axis=0)
    kind = np.arange(count, dtype=np.uint64) % 2
    with (
        TemporaryDirectory() as folder,
        lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim,
    ):
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        path = Path(folder) / "liquid.data"
        ids = np.arange(1, count + 1)
        with path.open("w") as out:
            print(f"Mie liquid\n\n{count} atoms\n2 atom types\n", file=out)
            for axis in "xyz":
                print(f"0 {side} {axis}lo {axis}hi", file=out)
            print("\nMasses\n\n1 1\n2 1\n\nAtoms # atomic\n", file=out)
            np.savetxt(
                out,
                np.column_stack((ids, kind + 1, xyz)),
                fmt="%d %d %.17g %.17g %.17g",
            )
            print("\nVelocities\n", file=out)
            np.savetxt(
                out, np.column_stack((ids, velocity)), fmt="%d %.17g %.17g %.17g"
            )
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
        for trial in range(-int(warmup), args.repeats):
            cpu = cpu_run(side, kind, xyz, velocity, steps, pair)
            ref = oracle_run(sim, path, steps, interaction)
            np.testing.assert_allclose(cpu[1:], ref[1:], rtol=1e-8, atol=0)
            if trial < 0:
                continue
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
        best, oracle = np.min(times, axis=0)
        print(
            json.dumps(
                dict(**info, t_s=best, t_oracle_s=oracle, load_after=os.getloadavg())
            )
        )


if __name__ == "__main__":
    coeffs = "\n".join(
        f"pair_coeff {i} {i} {eps} {sigma} {n} {m}"
        for i, (eps, sigma, n, m) in enumerate(PARAMS, 1)
    )
    compare(
        MieCut({(i, i): row for i, row in enumerate(PARAMS)}, CUTOFF, shift=True),
        f"pair_style mie/cut {CUTOFF}\npair_modify mix geometric shift yes tail no\n{coeffs}",
        __doc__,
    )
