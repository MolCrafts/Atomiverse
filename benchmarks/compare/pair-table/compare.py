"""Time alternating public MD runs on the same binary tabulated LJ liquid.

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
from atomiverse.potentials.pair import Table
from lammps import lammps

DENSITY = 0.8
CUTOFF = 2.5
SKIN = 0.3
DT = 0.002
NODES = 2048
R = np.sqrt(np.linspace(0.6**2, CUTOFF**2, NODES))
TABLES = {}
for key, epsilon, sigma in [((0, 0), 1, 1), ((0, 1), 0.9, 0.975), ((1, 1), 0.8, 0.95)]:
    z = (sigma / R) ** 6
    TABLES[key] = (
        R.tolist(),
        (4 * epsilon * z * (z - 1)).tolist(),
        (24 * epsilon * z * (2 * z - 1) / R).tolist(),
        None,
        None,
        True,
    )


def cpu_run(side, kind, xyz, velocity, steps):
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
    md.set_evaluator(Table(TABLES, NODES))
    md.set_thermo(steps)
    start = perf_counter()
    md.run(frame, steps)
    return perf_counter() - start, frame.meta["energy"]


def oracle_run(sim, path, steps):
    coeffs = "\n".join(
        f'pair_coeff {i + 1} {j + 1} "{path.with_suffix(".table")}" LJ{i}{j}'
        for i, j in TABLES
    )
    sim.commands_string(f"""clear
units lj
atom_style atomic
boundary p p p
read_data "{path}"
pair_style table linear {NODES}
{coeffs}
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


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 for both engines")
    parser = argparse.ArgumentParser(description=__doc__)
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
            print(f"tabulated LJ liquid\n\n{count} atoms\n2 atom types\n", file=out)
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
        with path.with_suffix(".table").open("w") as out:
            print("# LJ tables", file=out)
            for (i, j), (r, e, f, *_) in TABLES.items():
                print(f"\nLJ{i}{j}\nN {NODES} RSQ 0.6 {CUTOFF}\n", file=out)
                np.savetxt(
                    out,
                    np.column_stack((np.arange(1, NODES + 1), r, e, f)),
                    fmt="%d %.17g %.17g %.17g",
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
        for trial in range(args.repeats):
            cpu = cpu_run(side, kind, xyz, velocity, steps)
            ref = oracle_run(sim, path, steps)
            np.testing.assert_allclose(cpu[1:], ref[1:], rtol=1e-8, atol=0)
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
