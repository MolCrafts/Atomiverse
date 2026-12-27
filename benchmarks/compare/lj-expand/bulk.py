"""Run with python -m benchmarks.compare.lj-expand.bulk and OMP_NUM_THREADS=1."""

import json
import os
from time import perf_counter

import atomiverse as av
import numpy as np
from lammps import lammps

from benchmarks.compare.langevin.replay import system

CELLS = 23
N = 4 * CELLS**3
DT = 0.002
DELTA = -0.05
CUTOFF = 2.5
STEPS = 50
DECK = f"""
clear
units lj
atom_modify map array
lattice fcc 0.8
region cell block 0 {CELLS} 0 {CELLS} 0 {CELLS}
create_box 1 cell
create_atoms 1 box
mass 1 1
pair_style lj/expand {CUTOFF}
pair_coeff * * 1 1 {DELTA}
pair_modify shift yes tail no
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
timestep {DT}
thermo 0
thermo_style custom step pe press
thermo_modify norm no
"""


def benchmark(sim):
    assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
    assert os.environ["OMP_NUM_THREADS"] == "1"
    sim.commands_string(
        DECK
        + """
velocity all create 2.5 48621 mom yes dist gaussian
fix melt all nvt temp 1.5 1.5 0.1
run 500 post no
"""
    )
    side = sim.get_thermo("lx")
    initial = {k: sim.gather_atoms(k, 1, 3) for k in "xv"}
    x, v = (np.ctypeslib.as_array(initial[k]).reshape(N, 3) for k in "xv")
    settings = dict(
        atoms=N,
        density=0.8,
        threads=1,
        dt=DT,
        delta=DELTA,
        cutoff=CUTOFF,
        skin=0.3,
        integrator="NVE Verlet",
        every=1,
        delay=0,
        check=True,
        thermo="endpoints",
        atomiverse=av.__version__,
        lammps=sim.version(),
    )
    print(json.dumps(dict(**settings, load_before=os.getloadavg())), flush=True)
    times = []
    for steps in (0, 10, *([STEPS] * 5)):
        md, frame = system(x, v, np.ones(N), side, None, dt=DT)
        md.set_neighbor(av.NeighborList(CUTOFF + DELTA, 0.3))
        md.set_evaluator(av.PairLJExpand(1, 1, DELTA, CUTOFF))
        sim.commands_string(DECK + "fix integrate all nve")
        for key, values in initial.items():
            sim.scatter_atoms(key, 1, 3, values)
        start = perf_counter()
        md.run(frame, steps)
        cpu = perf_counter() - start
        start = perf_counter()
        sim.command(f"run {steps} post no")
        oracle = perf_counter() - start
        profile = md.profile()
        assert profile["steps"] == sim.get_thermo("step") == steps
        pe, ref = frame.meta["energy"], sim.get_thermo("pe")
        print(
            json.dumps(
                dict(
                    **settings,
                    steps=steps,
                    t_s=cpu,
                    t_oracle_s=oracle,
                    energy=pe,
                    oracle_energy=ref,
                    sites={s["key"]: s["total_s"] for s in profile["sites"]},
                )
            ),
            flush=True,
        )
        np.testing.assert_allclose(pe, ref, rtol=1e-8, atol=0, equal_nan=False)
        if steps == STEPS:
            times.append((cpu, oracle))
    cpu, oracle = np.min(times, axis=0)
    speed = (
        f"{oracle / cpu:.2f}x faster than"
        if cpu <= oracle
        else f"{cpu / oracle:.2f}x slower than"
    )
    print(
        json.dumps(
            dict(
                **settings,
                steps=STEPS,
                t_s=cpu,
                t_oracle_s=oracle,
                speed=f"CPU {speed} LAMMPS",
                load_after=os.getloadavg(),
            )
        )
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        benchmark(sim)
