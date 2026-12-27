"""Alternate warmed public MD runs with single-rank LAMMPS wall/reflect."""

import json
import os
from time import perf_counter

import molpy
import numpy as np
from atomiverse.md import MD, FixEfield, FixWallReflect
from lammps import lammps

N = 37
COUNT = N**3
DT = 1 / 64
STEPS = 512
KEYS = ("x", "y", "z", "vx", "vy", "vz")


def main():
    rng = np.random.default_rng(427)
    x = np.indices((N, N, N)).reshape(3, -1).T + 0.5
    x += rng.integers(-128, 129, x.shape) / 1024
    v = rng.integers(-512, 513, x.shape) / 256
    tags = np.arange(1, COUNT + 1, dtype=np.int32)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("tag", tags)
    atoms.insert("type_id", np.ones(COUNT, dtype=np.uint32))
    atoms.insert("mass", np.ones(COUNT))
    atoms.insert("charge", np.zeros(COUNT))
    for key, column in zip(KEYS, np.column_stack([x, v]).T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    driver = MD(dt=DT, units="lj")
    driver.set_evaluator(FixEfield(0, 0, 0))
    walls = []
    for i, axis in enumerate("xyz"):
        driver.set_observer(FixWallReflect(i, -1, 0))
        driver.set_observer(FixWallReflect(i, 1, N))
        walls.append(f"{axis}lo 0 {axis}hi {N}")

    ref = lammps(cmdargs=["-screen", "none", "-log", "none"])
    assert ref.version() == 20250722
    ref.commands_string(f"""units lj
atom_style atomic
boundary f f f
region domain block -2 {N + 2} -2 {N + 2} -2 {N + 2} units box
create_box 1 domain
mass 1 1""")
    created = ref.create_atoms(COUNT, tags, [1] * COUNT, x.ravel(), v.ravel())
    assert created == COUNT
    ref.commands_string(f"""fix step all nve
fix faces all wall/reflect {" ".join(walls)} units box
timestep {DT}
thermo 0""")
    load = os.getloadavg()
    times = []
    previous = v
    for steps in (32, *([STEPS] * 5)):
        start = perf_counter()
        driver.run(frame, steps)
        middle = perf_counter()
        ref.command(f"run {steps} post no")
        end = perf_counter()
        out = frame["atoms"]
        actual = np.column_stack([out[key] for key in KEYS])[np.argsort(out["tag"])]
        expected = np.column_stack(
            [
                np.ctypeslib.as_array(ref.gather_atoms(key, 1, 3)).reshape(-1, 3)
                for key in ("x", "v")
            ]
        )
        np.testing.assert_array_equal(actual, expected)
        flips = np.sum(previous * actual[:, 3:] < 0, axis=0)
        assert np.all(flips > 0)
        previous = actual[:, 3:]
        if steps == STEPS:
            times.append((middle - start, end - middle, flips.tolist()))
    print(
        json.dumps(
            dict(
                lammps=ref.version(),
                atoms=COUNT,
                threads=int(os.environ["OMP_NUM_THREADS"]),
                settings="both LJ NVE, unit density and masses, no pair force, six planes, endpoints only",
                dt=DT,
                steps=STEPS,
                load_before=load,
                load_after=os.getloadavg(),
                cpu_oracle_seconds_and_flips=times,
                t_s=min(t[0] for t in times),
                t_oracle_s=min(t[1] for t in times),
            )
        ),
        flush=True,
    )
    ref.close()


if __name__ == "__main__":
    main()
