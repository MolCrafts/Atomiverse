"""Time the confined wall/morse slab with one engine."""

import argparse
import json
import os
from time import perf_counter

import numpy as np

N = 36
LENGTH = N / 0.8 ** (1 / 3)
COUNT = N**3
DT = 0.001
STEPS = 100
KEYS = ("x", "y", "z", "vx", "vy", "vz")


def slab():
    rng = np.random.default_rng(427)
    x = np.indices((N, N, N)).reshape(3, -1).T + 0.5
    x = x * LENGTH / N
    v = rng.normal(size=x.shape)
    v *= 0.3
    tags = np.arange(1, COUNT + 1, dtype=np.int32)
    return x, v, tags


def cpu(x, v, tags, pairs):
    import molpy
    from atomiverse import MD, NeighborList, PairLJCut
    from atomiverse.md import FixWallMorse, FixWallReflect

    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("tag", tags)
    atoms.insert("type_id", np.ones(COUNT, dtype=np.uint32))
    atoms.insert("mass", np.ones(COUNT))
    for key, column in zip(KEYS, np.column_stack([x, v]).T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(LENGTH, pbc=[True, True, False])
    driver = MD(dt=DT, units="lj")
    if pairs:
        driver.set_neighbor(NeighborList(2.5, 0.3))
        driver.set_evaluator(PairLJCut(1.0, 1.0, 2.5))
    for side, plane in ((-1, 0), (1, LENGTH)):
        driver.set_observer(FixWallReflect(2, side, plane))
        driver.set_evaluator(FixWallMorse(2, side, plane, 1, 4, 1, 3))

    driver.run(frame, 0)
    start = perf_counter()
    driver.run(frame, STEPS)
    elapsed = perf_counter() - start
    return elapsed, frame.meta["energy"]


def reference(x, v, tags, pairs):
    from lammps import lammps

    ref = lammps(cmdargs=["-screen", "none", "-log", "none"])
    assert ref.version() == 20250722
    ref.commands_string(f"""units lj
atom_style atomic
boundary p p f
region domain block 0 {LENGTH} 0 {LENGTH} 0 {LENGTH} units box
create_box 1 domain
mass 1 1""")
    if pairs:
        ref.commands_string("""pair_style lj/cut 2.5
pair_coeff 1 1 1 1
pair_modify shift yes
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes""")
    created = ref.create_atoms(COUNT, tags, [1] * COUNT, x.ravel(), v.ravel())
    assert created == COUNT
    ref.commands_string(f"""fix step all nve
fix guard all wall/reflect zlo 0 zhi {LENGTH} units box
fix faces all wall/morse zlo 0 1 4 1 3 zhi {LENGTH} 1 4 1 3 units box
fix_modify faces energy yes virial yes
timestep {DT}
thermo 0
thermo_modify norm no""")
    ref.command("run 0 post no")
    start = perf_counter()
    ref.command(f"run {STEPS} post no")
    elapsed = perf_counter() - start
    energy = ref.get_thermo("pe")
    version = ref.version()
    ref.close()
    return elapsed, energy, version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("cpu", "lammps"), required=True)
    args = parser.parse_args()
    result = {
        "engine": args.engine,
        "atoms": COUNT,
        "steps": STEPS,
        "pairs": True,
        "threads": os.environ.get("OMP_NUM_THREADS"),
    }
    if args.engine == "cpu":
        elapsed, energy = cpu(*slab(), pairs=True)
    else:
        elapsed, energy, result["version"] = reference(*slab(), pairs=True)
    print(json.dumps(dict(result, seconds=elapsed, energy=energy)))
