"""Alternate public MD and LAMMPS on a common equilibrated LJ liquid."""

import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from lammps import lammps

ARGS = ["-log", "none", "-screen", "none"]
PAIR = """
mass 1 1
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
pair_modify shift yes
neighbor 0.3 bin
neigh_modify delay 0 every 1 check yes
thermo 0
"""
WARM = 20
STEPS = 100
DT = 0.002
TARGET = 4.0
DAMP = 2.0
BULK = 50.0


def liquid():
    with lammps(cmdargs=ARGS) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        sim.commands_string(f"""
units lj
lattice fcc 0.8442
region cell block 0 25 0 25 0 20
create_box 1 cell
create_atoms 1 box
{PAIR}
velocity all create 2.5 48621 mom yes dist gaussian
fix melt all nvt temp 1.5 1.5 0.1
timestep 0.005
run 500 post no
""")
        lengths = [sim.get_thermo(key) for key in ("lx", "ly", "lz")]
        x, v = (
            np.array(sim.gather_atoms(key, 1, 3)).reshape(-1, 3) for key in ("x", "v")
        )
        assert len(x) == 50_000
        return lengths, x % lengths, v


def reference(lengths, x, v):
    with lammps(cmdargs=ARGS) as sim:
        sim.commands_string(f"""units lj
region cell block 0 {lengths[0]} 0 {lengths[1]} 0 {lengths[2]} units box
create_box 1 cell
""")
        n = len(x)
        created = sim.create_atoms(n, None, [1] * n, x.ravel(), v.ravel())
        assert created == n
        sim.commands_string(f"""
{PAIR}
timestep {DT}
fix integrate all nve
fix baro all press/berendsen iso {TARGET} {TARGET} {DAMP} modulus {BULK}
run {WARM} post no
""")
        start = perf_counter()
        sim.command(f"run {STEPS} pre no post no")
        return perf_counter() - start, sim.get_thermo("vol")


def cpu(lengths, x, v):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts(lengths, [0.0] * 3)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(x) + 1, dtype=np.int32))
    atoms.insert("type_id", np.ones(len(x), dtype=np.uint32))
    atoms.insert("mass", np.ones(len(x)))
    for axis, pos, vel in zip("xyz", x.T, v.T):
        atoms.insert(axis, pos.copy())
        atoms.insert("v" + axis, vel.copy())
    frame["atoms"] = atoms
    sim = av.MD(device="cpu", units="lj")
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1, 1, 2.5, energy_shift=True))
    sim.set_integrator(av.VelocityVerlet(DT))
    sim.set_barostat(av.BerendsenBarostat(TARGET, DAMP, DT, BULK))
    sim.run(frame, WARM)
    start = perf_counter()
    sim.run(frame, STEPS)
    return perf_counter() - start, frame.box.volume()


if __name__ == "__main__":
    assert os.environ["OMP_NUM_THREADS"] == "1"
    state = liquid()
    settings = dict(
        atoms=len(state[1]),
        threads=1,
        warmup=WARM,
        steps=STEPS,
        dt=DT,
        target=TARGET,
        damping=DAMP,
        modulus=BULK,
        atomiverse=av.__version__,
        lammps=20250722,
    )
    print(json.dumps(dict(**settings, load_before=os.getloadavg())), flush=True)
    times = []
    for _ in range(5):
        t_s, volume = cpu(*state)
        t_oracle_s, oracle_volume = reference(*state)
        print(
            json.dumps(
                dict(
                    **settings,
                    t_s=t_s,
                    t_oracle_s=t_oracle_s,
                    volume=volume,
                    oracle_volume=oracle_volume,
                )
            ),
            flush=True,
        )
        np.testing.assert_allclose(volume, oracle_volume, rtol=1e-8, atol=0)
        times.append((t_s, t_oracle_s))
    best, oracle = np.min(times, axis=0)
    print(
        json.dumps(
            dict(**settings, load_after=os.getloadavg(), t_s=best, t_oracle_s=oracle)
        )
    )
