"""Run one engine on the seeded binary ZBL liquid."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

ATOMS = 46656
DENSITY = 0.08
CUTOFF = 3.0
SKIN = 0.3
DT = 1e-6


def cpu_run(side, kind, xyz, velocity, steps):
    import molpy
    from atomiverse.md import MD
    from atomiverse.md.integrator import VelocityVerlet
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials.pair import ZBL

    count = len(kind)
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(side)
    atoms = molpy.Block()
    atoms.insert("mass", np.full(count, 16.0))
    atoms.insert("tag", np.arange(1, count + 1, dtype=np.int32))
    atoms.insert("type_id", kind.copy())
    atoms.insert("atomic_number", (8 + 6 * kind).astype(np.uint64))
    for i, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, i].copy())
        atoms.insert("v" + key, velocity[:, i].copy())
    frame["atoms"] = atoms
    md = MD(device="cpu", units="metal")
    md.enable_profiling("off")
    md.set_integrator(VelocityVerlet(DT))
    md.set_neighbor(NeighborList(CUTOFF, SKIN))
    md.set_evaluator(ZBL(1, CUTOFF))
    md.set_thermo(steps)
    start = perf_counter()
    md.run(frame, steps)
    return perf_counter() - start, frame.meta["energy"]


def oracle_run(sim, path, steps):
    sim.commands_string(f"""clear
units metal
atom_style atomic
boundary p p p
read_data "{path}"
pair_style zbl 1 {CUTOFF}
pair_coeff 1 1 8 8
pair_coeff 1 2 8 14
pair_coeff 2 2 14 14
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


def liquid(count):
    width = round(count ** (1 / 3))
    side = (count / DENSITY) ** (1 / 3)
    if width**3 != count or side <= 2 * (CUTOFF + SKIN):
        raise ValueError(
            "atoms must be a perfect cube with side longer than two neighbor radii"
        )
    rng = np.random.default_rng(215)
    xyz = (np.indices((width,) * 3).reshape(3, count).T + 0.5) * side / width
    xyz += rng.uniform(-0.22, 0.22, xyz.shape)
    velocity = rng.normal(0, 1, xyz.shape)
    velocity -= velocity.mean(axis=0)
    kind = np.arange(count, dtype=np.uint64) % 2
    return side, kind, xyz, velocity


@contextmanager
def oracle(side, kind, xyz, velocity):
    from lammps import lammps

    count = len(kind)
    with (
        TemporaryDirectory() as folder,
        lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim,
    ):
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        path = Path(folder) / "liquid.data"
        ids = np.arange(1, count + 1)
        with path.open("w") as out:
            print(f"ZBL liquid\n\n{count} atoms\n2 atom types\n", file=out)
            for axis in "xyz":
                print(f"0 {side} {axis}lo {axis}hi", file=out)
            print("\nMasses\n\n1 16\n2 16\n\nAtoms # atomic\n", file=out)
            np.savetxt(
                out,
                np.column_stack((ids, kind + 1, xyz)),
                fmt="%d %d %.17g %.17g %.17g",
            )
            print("\nVelocities\n", file=out)
            np.savetxt(
                out, np.column_stack((ids, velocity)), fmt="%d %.17g %.17g %.17g"
            )
        yield sim, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("cpu", "lammps"), required=True)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    os.environ["OMP_NUM_THREADS"] = "1"
    system = liquid(ATOMS)
    info = {"engine": args.engine, "atoms": ATOMS, "steps": args.steps, "threads": 1}
    if args.engine == "cpu":
        elapsed, energy = cpu_run(*system, args.steps)
    else:
        with oracle(*system) as (sim, path):
            info["lammps"] = sim.version()
            elapsed, energy = oracle_run(sim, path, args.steps)
    print(json.dumps(dict(**info, t_s=elapsed, energy=energy), allow_nan=False))
