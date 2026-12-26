"""Run with OMP_NUM_THREADS=1 and LAMMPS 20250722 in the Atomiverse environment."""

import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from lammps import lammps

WARM = 50
STEPS = 100
DECK = """
units lj
atom_style atomic
atom_modify map array
lattice fcc 0.8442
region cell block 0 23 0 23 0 23
create_box 1 cell
create_atoms 1 box
mass 1 1
velocity all create 1.44 87287 mom yes rot no dist gaussian
pair_style lj/cut 2.5
pair_coeff * * 1 1
pair_modify shift yes
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
timestep 0.005
fix integrate all nve
thermo_style custom step pe ke etotal
thermo_modify norm no
thermo 1
"""


def run_pair(profile=False):
    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as ref:
        assert ref.version() == 20250722
        ref.commands_string(DECK)
        n = int(ref.get_natoms())
        assert n == 4 * 23**3
        frame = molpy.Frame()
        frame.box = molpy.Box.cube(ref.extract_box()[1][0])
        frame.meta["units_style"] = "lj"
        atoms = molpy.Block()
        atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
        atoms.insert("type_id", np.ones(n, dtype=np.uint32))
        atoms.insert("mass", np.ones(n))
        for field, prefix in (("x", ""), ("v", "v")):
            values = np.ctypeslib.as_array(ref.gather_atoms(field, 1, 3))
            for dim, axis in enumerate("xyz"):
                atoms.insert(prefix + axis, values[dim::3].copy())
        frame["atoms"] = atoms
        sim = av.MD(device="cpu", units="lj")
        sim.set_integrator(av.VelocityVerlet(0.005))
        sim.set_neighbor(av.NeighborList(2.5, 0.3))
        sim.set_evaluator(av.PairLJCut(1.0, 1.0, 2.5, energy_shift=True))
        sim.enable_profiling("off")
        sim.run(frame, WARM)
        if profile:
            sim.enable_profiling("scopes")
        start = perf_counter()
        sim.run(frame, STEPS)
        cpu = perf_counter() - start
        if profile:
            print(json.dumps(sim.profile()), flush=True)
        ref.command(f"run {WARM} post no")
        start = perf_counter()
        ref.command(f"run {STEPS} pre no post no")
        oracle = perf_counter() - start
        assert ref.get_thermo("step") == WARM + STEPS
        np.testing.assert_allclose(
            [frame.meta["energy"], frame.meta["kinetic"]],
            [ref.get_thermo("pe"), ref.get_thermo("ke")],
            rtol=1e-8,
            atol=0,
            equal_nan=False,
        )
        print(
            json.dumps(
                dict(
                    atoms=n,
                    lammps=ref.version(),
                    threads=1,
                    warmup=WARM,
                    steps=STEPS,
                    dt=0.005,
                    thermo_every=1,
                    profile=profile,
                    t_s=cpu,
                    t_oracle_s=oracle,
                )
            ),
            flush=True,
        )
        return cpu, oracle


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 for both programs")
    before = os.getloadavg()
    pairs = [run_pair() for _ in range(5)]
    cpu, oracle = map(min, zip(*pairs))
    speed = (
        f"{oracle / cpu:.2f}x faster than"
        if cpu <= oracle
        else f"{cpu / oracle:.2f}x slower than"
    )
    print(
        json.dumps(
            dict(
                atoms=48668,
                steps=STEPS,
                t_s=cpu,
                t_oracle_s=oracle,
                load_before=before,
                load_after=os.getloadavg(),
                speed=f"{speed} LAMMPS 20250722",
            )
        ),
        flush=True,
    )
    if cpu > oracle:
        run_pair(profile=True)
