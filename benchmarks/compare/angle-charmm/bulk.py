"""Periodic LJ trimers. Run prepare once, then alternate cpu and lammps in the same scratch directory."""

import argparse
import json
import os
from time import perf_counter

import numpy as np

SIDE = 36 / 0.8 ** (1 / 3)
N = 36**3
STEPS = 100
TRIPLES = np.arange(N, dtype=np.uint64).reshape(-1, 3)
BONDS = np.vstack((TRIPLES[:, :2], TRIPLES[:, 1:]))


def prepare(style):
    # Tile each 3 x 2 rectangle with two bent molecules.
    tiles = np.indices((12, 18, 36)).reshape(3, -1).T * [3, 2, 1]
    basis = [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [2, 0, 0]]
    xyz = (tiles[:, None, :] + basis + 0.5).reshape(N, 3) * (SIDE / 36)
    with open("trimers.data", "w") as f:
        print("LJ trimers\n", file=f)
        for label, count in (
            ("atom", N),
            ("bond", len(BONDS)),
            ("angle", len(TRIPLES)),
        ):
            print(count, label + "s", file=f)
            print(
                2 if label == "angle" and style == "harmonic" else 1,
                label,
                "types",
                file=f,
            )
        for axis in "xyz":
            print(0, SIDE, axis + "lo", axis + "hi", file=f)
        print("\nAtoms\n", file=f)
        for i, r in enumerate(xyz):
            print(i + 1, i // 3 + 1, 1, *r, file=f)
        for name, indices in (("Bonds", BONDS), ("Angles", TRIPLES)):
            print(f"\n{name}\n", file=f)
            for i, row in enumerate(indices + 1):
                kind = i % 2 if name == "Angles" and style == "harmonic" else 0
                print(i + 1, kind + 1, *row, file=f)


def reference(mode, style):
    from lammps import lammps

    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        if mode == "prepare":
            prepare(style)
        coefficients = (
            "angle_coeff 1 25 105\nangle_coeff 2 30 110"
            if style == "harmonic"
            else "angle_coeff 1 25 105 10 1.6"
        )
        sim.commands_string(f"""units lj
atom_style molecular
read_data trimers.data
mass * 1
pair_style lj/cut 2.5
pair_coeff * * 1 1
special_bonds lj 0 0 1
bond_style harmonic
bond_coeff 1 200 1
angle_style {style}
{coefficients}
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
timestep 0.002
thermo 0
thermo_modify norm no
fix step all nve""")
        if mode == "prepare":
            sim.commands_string("""velocity all create 1.2 823761
fix bath all langevin 1.2 1.2 0.1 879123
run 500 post no""")
            np.savez(
                "liquid.npz",
                **{
                    key: np.array(sim.gather_atoms(key, 1, 3)).reshape(N, 3)
                    for key in ("x", "v")
                },
            )
            return
        with np.load("liquid.npz") as data:
            for key in ("x", "v"):
                sim.scatter_atoms(key, 1, 3, np.ctypeslib.as_ctypes(data[key]))
        if mode == "check-lammps":
            sim.command("run 0 post no")
            np.savez(
                "initial.npz",
                energy=sim.get_thermo("pe"),
                angle=sim.get_thermo("eangle"),
                forces=np.array(sim.gather_atoms("f", 1, 3)).reshape(N, 3),
            )
            return
        start = perf_counter()
        sim.command(f"run {STEPS} post no")
        return perf_counter() - start, sim.get_thermo("pe"), sim.get_thermo("eangle")


def cpu(mode, style):
    import molpy
    from atomiverse.md import MD
    from atomiverse.md.integrator import VelocityVerlet
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials import angle
    from atomiverse.potentials.bond import Harmonic
    from atomiverse.potentials.pair import LJCut

    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(SIDE)
    atoms = molpy.Block()
    with np.load("liquid.npz") as data:
        for key in ("x", "v"):
            for axis, col in zip("xyz", data[key].T, strict=True):
                atoms.insert(("v" if key == "v" else "") + axis, col.copy())
    atoms.insert("mass", np.ones(N))
    atoms.insert("type_id", np.ones(N, dtype=np.uint64))
    atoms.insert("tag", np.arange(1, N + 1, dtype=np.int32))
    frame["atoms"] = atoms
    for name, rows in (("bonds", BONDS), ("angles", TRIPLES)):
        block = molpy.Block()
        for axis, col in zip("ijk", rows.T):
            block.insert("atom" + axis, col.copy())
        ids = np.zeros(len(rows), dtype=np.uint64)
        if name == "angles" and style == "harmonic":
            ids[1::2] = 1
        block.insert("type_id", ids)
        frame[name] = block
    md = MD(device="cpu", units="lj")
    md.set_neighbor(NeighborList(2.5, 0.3))
    md.set_integrator(VelocityVerlet(0.002))
    md.set_evaluator(
        LJCut(1.0, 1.0, 2.5, s12=0.0, s13=0.0, s14=1.0, energy_shift=False)
    )
    md.set_evaluator(Harmonic([200], [1]))
    if style == "harmonic":
        md.set_evaluator(angle.Harmonic([25, 30], np.deg2rad([105, 110]).tolist()))
    else:
        md.set_evaluator(angle.Charmm([25], [np.deg2rad(105)], [10], [1.6]))
    if mode == "check-cpu":
        md.run(frame, 0)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
        with np.load("initial.npz") as ref:
            for name, actual in (
                ("energy", frame.meta["energy"]),
                ("angle", frame.meta["energy_angle"]),
                ("forces", forces),
            ):
                np.testing.assert_allclose(
                    actual, ref[name], atol=0, rtol=1e-8, equal_nan=False, err_msg=name
                )
        print(json.dumps(dict(lammps=20250722, atoms=N, initial="passed")))
        return
    profile = mode == "profile"
    md.enable_profiling("components" if profile else "off")
    start = perf_counter()
    md.run(frame, STEPS)
    elapsed = perf_counter() - start
    if profile:
        print(json.dumps(md.profile()))
    return elapsed, frame.meta["energy"], frame.meta["energy_angle"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["prepare", "cpu", "lammps", "profile", "check-cpu", "check-lammps"],
    )
    parser.add_argument("--style", choices=["charmm", "harmonic"], default="charmm")
    args = parser.parse_args()
    mode = args.mode
    result = (
        cpu(mode, args.style)
        if mode in ("cpu", "profile", "check-cpu")
        else reference(mode, args.style)
    )
    if result:
        elapsed, energy, angle = result
        print(
            json.dumps(
                dict(
                    mode=mode,
                    style=args.style,
                    lammps=20250722,
                    atoms=N,
                    steps=STEPS,
                    threads=os.environ["OMP_NUM_THREADS"],
                    load=os.getloadavg(),
                    t_s=elapsed,
                    energy=energy,
                    angle=angle,
                ),
                allow_nan=False,
            )
        )
