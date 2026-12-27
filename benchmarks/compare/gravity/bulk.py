"""Prepare one LJ fluid, then alternate cpu and lammps in the same directory."""

import argparse
import json
import os
from time import perf_counter

import numpy as np

N = 4 * 23**3
SIDE = (N / 0.8) ** (1 / 3)
STEPS = 40


def reference(prepare, isolated):
    from lammps import lammps

    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        sim.commands_string(f"""units lj
atom_modify map array
region cell block 0 {SIDE} 0 {SIDE} 0 {SIDE} units box
create_box 2 cell
mass 1 1
mass 2 2
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
timestep 0.002
fix integrate all nve""")
        # Without a neighbor list local MD preserves stored coordinates.
        if isolated:
            sim.command("neigh_modify once yes")
        else:
            sim.commands_string("pair_style lj/cut 2.5\npair_coeff * * 1 1")
        if prepare:
            sim.commands_string("""lattice fcc 0.8
create_atoms 1 box basis 2 2 basis 4 2
velocity all create 1.2 183737
fix bath all langevin 1.2 1.2 0.1 89373
run 300 post no""")
            assert sim.get_natoms() == N
            np.savez(
                "gravity.npz",
                types=np.array(sim.gather_atoms("type", 0, 1)),
                x=np.array(sim.gather_atoms("x", 1, 3)).reshape(N, 3) % SIDE,
                v=np.array(sim.gather_atoms("v", 1, 3)).reshape(N, 3),
            )
            return
        with np.load("gravity.npz") as data:
            sim.create_atoms(
                N,
                None,
                data["types"].tolist(),
                data["x"].ravel().tolist(),
                data["v"].ravel().tolist(),
            )
        assert sim.get_natoms() == N
        sim.commands_string("""fix grav all gravity 0.01 vector 3 -4 0
fix_modify grav energy yes
thermo_style custom step pe f_grav
thermo_modify norm no
run 0 post no""")
        start = perf_counter()
        sim.command(f"run {STEPS} post no")
        return (
            perf_counter() - start,
            sim.get_thermo("pe"),
            sim.extract_fix("grav", 0, 0),
        )


def cpu(isolated):
    import molpy
    from atomiverse import NeighborList
    from atomiverse.md import MD, FixGravity
    from atomiverse.potentials.pair import LJCut

    frame = molpy.Frame()
    frame.box = molpy.Box.cube(SIDE)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    with np.load("gravity.npz") as data:
        atoms.insert("mass", data["types"].astype(float))
        atoms.insert("type_id", data["types"].astype(np.uint32))
        for key, prefix in (("x", ""), ("v", "v")):
            for axis, col in zip("xyz", data[key].T):
                atoms.insert(prefix + axis, col.copy())
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="lj", dt=0.002)
    if not isolated:
        sim.set_neighbor(NeighborList(2.5, 0.3))
        sim.set_evaluator(LJCut(1.0, 1.0, 2.5, energy_shift=False))
    field = FixGravity(0.01, 3, -4, 0)
    sim.set_evaluator(field)
    sim.run(frame, 0)
    start = perf_counter()
    sim.run(frame, STEPS)
    return perf_counter() - start, frame.meta["energy"], field.last_energy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "cpu", "lammps"])
    parser.add_argument("--isolated", action="store_true")
    args = parser.parse_args()
    before = os.getloadavg()
    result = (
        cpu(args.isolated)
        if args.mode == "cpu"
        else reference(args.mode == "prepare", args.isolated)
    )
    if result:
        elapsed, pe, gravity = result
        print(
            json.dumps(
                dict(
                    lammps=20250722,
                    mode=args.mode,
                    isolated=args.isolated,
                    atoms=N,
                    steps=STEPS,
                    dt=0.002,
                    threads=os.environ["OMP_NUM_THREADS"],
                    before=before,
                    after=os.getloadavg(),
                    t_s=elapsed,
                    pe=pe,
                    gravity=gravity,
                ),
                allow_nan=False,
            )
        )
