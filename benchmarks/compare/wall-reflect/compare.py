"""Alternate warmed public MD runs with single-rank LAMMPS wall/reflect."""

import json
import os
from time import perf_counter

import molpy
import numpy as np
from atomiverse import MD, NeighborList, PairLJCut
from atomiverse.md import FixWallReflect
from lammps import lammps

N = 36
LENGTH = N / 0.8 ** (1 / 3)
COUNT = N**3
DT = 0.004
STEPS = 100
KEYS = ("x", "y", "z", "vx", "vy", "vz")


def main():
    rng = np.random.default_rng(427)
    x = np.indices((N, N, N)).reshape(3, -1).T + 0.5
    x = x * LENGTH / N
    v = rng.normal(size=x.shape)
    v[::N, 2] = -2
    v[N - 1 :: N, 2] = 2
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
    driver.set_neighbor(NeighborList(2.5, 0.3))
    driver.set_evaluator(PairLJCut(1.0, 1.0, 2.5))
    driver.set_observer(FixWallReflect(2, -1, 0))
    driver.set_observer(FixWallReflect(2, 1, LENGTH))

    ref = lammps(cmdargs=["-screen", "none", "-log", "none"])
    assert ref.version() == 20250722
    ref.commands_string(f"""units lj
atom_style atomic
boundary p p f
region domain block 0 {LENGTH} 0 {LENGTH} 0 {LENGTH} units box
create_box 1 domain
mass 1 1
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
pair_modify shift yes
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes""")
    created = ref.create_atoms(COUNT, tags, [1] * COUNT, x.ravel(), v.ravel())
    assert created == COUNT
    ref.commands_string(f"""fix step all nve
fix faces all wall/reflect zlo 0 zhi {LENGTH} units box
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
    out = frame["atoms"]
    actual = np.column_stack([out[key] for key in KEYS])[np.argsort(out["tag"])]
    expected = np.column_stack(
        [
            np.ctypeslib.as_array(ref.gather_atoms(key, 1, 3)).reshape(-1, 3)
            for key in ("x", "v")
        ]
    )
    forces = np.column_stack([out[key] for key in ("fx", "fy", "fz")])
    forces = forces[np.argsort(out["tag"])]
    reference_f = np.ctypeslib.as_array(ref.gather_atoms("f", 1, 3)).reshape(-1, 3)
    energy = frame.meta["energy"]
    reference_e = ref.get_thermo("pe")
    delta = actual - expected
    delta[:, :2] -= LENGTH * np.rint(delta[:, :2] / LENGTH)
    assert ref.get_natoms() == COUNT and ref.get_thermo("step") == STEPS
    assert np.all((actual[:, 2] >= 0) & (actual[:, 2] <= LENGTH))
    flips = int(np.sum(v[:, 2] * actual[:, 5] < 0))
    assert flips > 0
    print(
        json.dumps(
            dict(
                lammps=ref.version(),
                atoms=COUNT,
                steps=STEPS,
                cpu_s=middle - start,
                oracle_s=end - middle,
                normal_sign_changes=flips,
                energy=energy,
                reference_energy=reference_e,
                max_abs_force=np.max(np.abs(forces - reference_f), axis=0).tolist(),
                max_abs_x_v=np.max(np.abs(delta), axis=0).tolist(),
            )
        ),
        flush=True,
    )
    ref.close()
    assert np.all(np.abs(delta) <= 1e-8 * np.abs(expected))
    np.testing.assert_allclose(forces, reference_f, rtol=1e-8, atol=0)
    np.testing.assert_allclose(energy, reference_e, rtol=1e-8, atol=0)
    return middle - start, end - middle


if __name__ == "__main__":
    load = os.getloadavg()
    times = [main() for _ in range(5)]
    print(
        json.dumps(
            dict(
                lammps=20250722,
                atoms=COUNT,
                threads=int(os.environ["OMP_NUM_THREADS"]),
                settings="both LJ NVE, density 0.8, unit masses, shifted lj/cut 2.5, skin 0.3, p p f, zlo/zhi",
                dt=DT,
                steps=STEPS,
                load_before=load,
                load_after=os.getloadavg(),
                t_s=min(t[0] for t in times),
                t_oracle_s=min(t[1] for t in times),
            )
        )
    )
