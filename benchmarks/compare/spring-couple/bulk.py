"""One timed Verlet trajectory per invocation, with an equilibrated LJ input."""

import argparse
import json
import os
from time import perf_counter

import numpy as np

N = 50000
EDGE = (N / 0.8) ** (1 / 3)
STEPS = 100
DT = 0.002
K = 2.5


def lammps_run(prepare, path):
    from lammps import lammps

    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        sim.commands_string(f"""units lj
atom_style atomic
atom_modify map array sort 1000 0
region cell block 0 {EDGE} 0 {EDGE} 0 {EDGE}
create_box 1 cell
mass 1 1
pair_style lj/cut 2.5
pair_coeff * * 1 1
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
thermo 0
thermo_modify norm no
timestep {DT}
""")
        if prepare:
            xyz = (np.indices((37, 37, 37)).reshape(3, -1).T + 0.5) * (EDGE / 37)
            xyz = xyz[np.random.default_rng(91).choice(len(xyz), N, replace=False)]
            vel = np.random.default_rng(1234).normal(size=(N, 3))
        else:
            xyz, vel = np.load(path)
        assert sim.create_atoms(N, None, [1] * N, xyz.ravel(), vel.ravel()) == N
        sim.command("fix step all nve")
        if prepare:
            sim.command("fix heat all langevin 1.2 1.2 0.1 34191")
            sim.command("run 500 post no")
            sim.command("run 0 post no")
            np.save(
                path,
                np.array([sim.gather_atoms(key, 1, 3) for key in ("x", "v")]).reshape(
                    2, N, 3
                ),
            )
            return
        sim.command("group A id 1:25000")
        sim.command("group B id 25001:50000")
        sim.command(f"fix tether A spring couple {K} B 0.5 NULL -1 1")
        sim.command("fix_modify tether energy yes")
        start = perf_counter()
        sim.command(f"run {STEPS} post no")
        return (
            perf_counter() - start,
            sim.get_thermo("pe"),
            sim.extract_fix("tether", 0, 0),
        )


def atomiverse_run(path, device):
    import molpy
    from atomiverse.md import MD, FixSpringCouple
    from atomiverse.md.integrator import VelocityVerlet
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials.pair import LJCut

    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(EDGE)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, N + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(N))
    atoms.insert("group_mask", np.repeat(np.array([1, 2], dtype=np.uint64), N // 2))
    atoms.insert("type_id", np.ones(N, dtype=np.uint64))
    for prefix, data in zip(("", "v"), np.load(path), strict=True):
        for d, axis in enumerate("xyz"):
            atoms.insert(prefix + axis, data[:, d].copy())
    frame["atoms"] = atoms
    sim = MD(device=device, units="lj")
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_integrator(VelocityVerlet(DT))
    sim.set_evaluator(LJCut(1, 1, 2.5, energy_shift=False))
    spring = FixSpringCouple(K, 1, 2, (0.5, None, -1), 1)
    sim.set_evaluator(spring)
    sim.enable_profiling("off")
    start = perf_counter()
    sim.run(frame, STEPS)
    return perf_counter() - start, frame.meta["energy"], spring.last_energy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "cpu", "lammps"])
    parser.add_argument("input", help="Shared liquid .npy file")
    args = parser.parse_args()
    result = (
        atomiverse_run(args.input, args.mode)
        if args.mode == "cpu"
        else lammps_run(args.mode == "prepare", args.input)
    )
    if result:
        elapsed, pe, spring = result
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
                    K=K,
                    threads=int(os.environ["OMP_NUM_THREADS"]),
                    load=os.getloadavg(),
                    t_s=elapsed,
                    pe=pe,
                    spring=spring,
                )
            )
        )
