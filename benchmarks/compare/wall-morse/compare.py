"""Alternate warmed public MD runs with single-rank LAMMPS wall/morse."""

import json
import os
from time import perf_counter

import molpy
import numpy as np
from atomiverse import MD, NeighborList, PairLJCut
from atomiverse.md import FixWallMorse, FixWallReflect
from lammps import lammps

N = 36
LENGTH = N / 0.8 ** (1 / 3)
COUNT = N**3
DT = 0.001
STEPS = 100
KEYS = ("x", "y", "z", "vx", "vy", "vz")


def measure(pairs):
    rng = np.random.default_rng(427)
    x = np.indices((N, N, N)).reshape(3, -1).T + 0.5
    x = x * LENGTH / N
    v = rng.normal(size=x.shape)
    v *= 0.3
    tags = np.arange(1, COUNT + 1, dtype=np.int32)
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
    driver.run(frame, 0)
    ref.command("run 0 post no")
    start = perf_counter()
    driver.run(frame, STEPS)
    middle = perf_counter()
    ref.command(f"run {STEPS} post no")
    end = perf_counter()
    np.testing.assert_allclose(
        frame.meta["energy"], ref.get_thermo("pe"), rtol=1e-8, atol=0
    )
    print(
        json.dumps(
            dict(
                atoms=COUNT,
                steps=STEPS,
                pairs=pairs,
                version=ref.version(),
                cpu=middle - start,
                lammps=end - middle,
                load=os.getloadavg(),
                threads=os.environ["OMP_NUM_THREADS"],
            )
        ),
        flush=True,
    )
    ref.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps({"initial_load": os.getloadavg()}))
    for _ in range(args.repeat):
        measure(False)
        measure(True)
