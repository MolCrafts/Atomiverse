"""One timed Verlet trajectory per invocation, using gravity's equilibrated LJ liquid."""

import argparse
import json
import os
from time import perf_counter

import numpy as np

N = 4 * 23**3
EDGE = (N / 0.8) ** (1 / 3)
STEPS = 40
DT = 0.002
GAMMA = 0.4
SCALE = 1.5


def lammps_run(types, x, v, *, fix=f"fix drag all viscous {GAMMA} scale 2 {SCALE}"):
    from lammps import lammps

    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        sim.commands_string(f"""units lj
atom_style atomic
atom_modify map array sort 1000 0
region cell block 0 {EDGE} 0 {EDGE} 0 {EDGE}
create_box 2 cell
mass 1 1
mass 2 2
pair_style lj/cut 2.5
pair_coeff * * 1 1
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
thermo 0
thermo_modify norm no
timestep {DT}
""")
        created = sim.create_atoms(N, None, types.tolist(), x.ravel(), v.ravel())
        if created != N:
            raise RuntimeError(f"LAMMPS created {created} atoms, expected {N}")
        sim.command("fix step all nve")
        sim.commands_string(fix)
        sim.command("run 0 post no")
        start = perf_counter()
        sim.command(f"run {STEPS} post no")
        return perf_counter() - start, sim.get_thermo("pe")


def cpu_run(types, x, v, *, evaluator=None):
    import molpy
    from atomiverse.md import MD, FixViscous
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials.pair import LJCut

    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(EDGE)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, N + 1, dtype=np.int32))
    atoms.insert("mass", types.astype(float))
    atoms.insert("type_id", types.astype(np.uint64))
    for prefix, data in (("", x), ("v", v)):
        for d, axis in enumerate("xyz"):
            atoms.insert(prefix + axis, data[:, d].copy())
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="lj", dt=DT)
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(LJCut(1, 1, 2.5, energy_shift=False))
    sim.set_evaluator(
        FixViscous(GAMMA, scales={2: SCALE}) if evaluator is None else evaluator
    )
    sim.run(frame, 0)
    start = perf_counter()
    sim.run(frame, STEPS)
    return perf_counter() - start, frame.meta["energy"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cpu", "lammps"])
    parser.add_argument(
        "input", help="gravity.npz from compare/gravity/bulk.py prepare"
    )
    args = parser.parse_args()
    run = cpu_run if args.mode == "cpu" else lammps_run
    before = os.getloadavg()
    with np.load(args.input) as data:
        types, x, v = data["types"], data["x"], data["v"]
    if types.shape != (N,) or x.shape != (N, 3) or v.shape != (N, 3):
        raise ValueError(f"Expected types, positions and velocities for {N} atoms")
    elapsed, pe = run(types, x, v)
    print(
        json.dumps(
            dict(
                mode=args.mode,
                lammps=20250722,
                n=N,
                steps=STEPS,
                dt=DT,
                units="lj",
                density=0.8,
                cutoff=2.5,
                skin=0.3,
                sort=1000,
                gamma=GAMMA,
                scales={2: SCALE},
                threads=int(os.environ["OMP_NUM_THREADS"]),
                before=before,
                after=os.getloadavg(),
                **{"t_s" if args.mode == "cpu" else "t_oracle_s": elapsed},
                pe=pe,
            ),
            allow_nan=False,
        )
    )
