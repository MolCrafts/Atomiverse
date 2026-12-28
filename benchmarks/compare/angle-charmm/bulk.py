"""Periodic LJ trimers. Run prepare once, then alternate cpu and lammps in the same scratch directory."""

import argparse
import json
import os
from time import perf_counter

import numpy as np

STEPS = 100
FOURIER = (10, 0.625, 0.5, 0.5)


# A smooth bending well, sampled on a nonuniform degree grid.
DEGREES = np.array([0, 30, 55, 85, 100, 110, 140, 160, 180])
DELTA = np.radians(DEGREES - 105)
TABLE = np.column_stack((DEGREES, 25 * DELTA**2, -50 * DELTA * np.pi / 180))


def prepare():
    # Tile each 3 x 2 rectangle with two bent molecules.
    shape = (12, 19, 37) if N == 50001 else (12, 18, 36)
    cell = np.array([3, 2, 1])
    tiles = np.indices(shape).reshape(3, -1).T * cell
    basis = [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [2, 0, 0]]
    molecules = (tiles[:, None, :] + basis + 0.5).reshape(-1, 3, 3)
    if len(TRIPLES) < len(molecules):
        # Spread vacancies across the lattice without splitting a trimer.
        molecules = molecules[
            np.linspace(0, len(molecules) - 1, len(TRIPLES), dtype=int)
        ]
    xyz = molecules.reshape(N, 3) * (SIDE / (shape * cell))
    with open("trimers.data", "w") as f:
        print("LJ trimers\n", file=f)
        for label, count in (
            ("atom", N),
            ("bond", len(BONDS)),
            ("angle", len(TRIPLES)),
        ):
            print(count, label + "s", file=f)
            print(
                ANGLE_TYPES if label == "angle" else 1,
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
                kind = ANGLE_IDS[i] if name == "Angles" else 0
                print(i + 1, kind + 1, *row, file=f)


def reference(mode, style="charmm"):
    from lammps import lammps

    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        if mode == "prepare":
            prepare()
        coeffs = FOURIER if style == "fourier" else (25, 105, 10, 1.6)
        coefficients = (
            "angle_coeff 1 25 105\nangle_coeff 2 30 110"
            if style in ("harmonic", "cosine/squared")
            else f"angle_coeff 1 {' '.join(map(str, coeffs))}"
        )
        pair = "lj/cut 2.5\npair_coeff * * 1 1"
        if style == "sdk":
            pair = "lj/spica 2.5\npair_coeff * * lj9_6 1 1"
            coefficients = "angle_coeff 1 25 70"
        if style == "table":
            if mode == "prepare":
                np.savetxt(
                    "bend.table",
                    np.column_stack((np.arange(1, len(TABLE) + 1), TABLE)),
                    header=f"BEND\nN {len(TABLE)}\n",
                    comments="",
                    fmt=["%d", "%.17g", "%.17g", "%.17g"],
                )
            style = "table spline 1025"
            coefficients = "angle_coeff 1 bend.table BEND"
        sim.commands_string(f"""units lj
atom_style molecular
read_data trimers.data
mass * 1
pair_style {pair}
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
                if data[key].shape != (N, 3) or sim.get_natoms() != N:
                    raise ValueError("Rerun prepare with the selected atom count")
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


def atomiverse(mode, style):
    import molpy
    from atomiverse.md import MD
    from atomiverse.md.integrator import VelocityVerlet
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials import angle
    from atomiverse.potentials.bond import Harmonic
    from atomiverse.potentials.pair import LJCut, SDK

    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(SIDE)
    atoms = molpy.Block()
    with np.load("liquid.npz") as data:
        for key in ("x", "v"):
            for axis, col in zip("xyz", data[key].T, strict=True):
                atoms.insert(("v" if key == "v" else "") + axis, col.copy())
    atoms.insert("mass", np.ones(N))
    atoms.insert("type_id", np.full(N, 0 if style == "sdk" else 1, dtype=np.uint64))
    atoms.insert("tag", np.arange(1, N + 1, dtype=np.int32))
    frame["atoms"] = atoms
    for name, rows in (("bonds", BONDS), ("angles", TRIPLES)):
        block = molpy.Block()
        for axis, col in zip("ijk", rows.T):
            block.insert("atom" + axis, col.copy())
        block.insert(
            "type_id",
            ANGLE_IDS if name == "angles" else np.zeros(len(rows), dtype=np.uint64),
        )
        frame[name] = block
    device = "cuda" if mode in ("cuda", "check-cuda") else "cpu"
    md = MD(device=device, units="lj")
    md.set_neighbor(NeighborList(2.5, 0.3))
    md.set_integrator(VelocityVerlet(0.002))
    md.set_evaluator(
        SDK(1, 1, 2.5, special=[0, 0, 1])
        if style == "sdk"
        else LJCut(1.0, 1.0, 2.5, s12=0.0, s13=0.0, s14=1.0, energy_shift=False)
    )
    md.set_evaluator(Harmonic([200], [1]))
    if style == "harmonic":
        md.set_evaluator(angle.Harmonic([25, 30], np.deg2rad([105, 110]).tolist()))
    elif style == "sdk":
        md.set_evaluator(angle.SDK([25], [np.deg2rad(70)], {(0, 0): ("lj9_6", 1, 1)}))
    elif style == "table":
        md.set_evaluator(
            angle.Table(*([col.tolist()] for col in TABLE.T), 1025, "spline")
        )
    elif style == "cosine/squared":
        md.set_evaluator(angle.CosineSquared([25, 30], np.deg2rad([105, 110]).tolist()))
    elif style == "fourier":
        md.set_evaluator(angle.Fourier(*([value] for value in FOURIER)))
    else:
        md.set_evaluator(angle.Charmm([25], [np.deg2rad(105)], [10], [1.6]))
    if mode in ("check-cpu", "check-cuda"):
        if style == "sdk":
            with np.load("liquid.npz") as data:
                legs = data["x"][TRIPLES[:, (0, 2)]] - data["x"][TRIPLES[:, 1, None]]
                legs -= SIDE * np.rint(legs / SIDE)
                distances = np.linalg.norm(legs[:, 0] - legs[:, 1], axis=1)
                print(
                    json.dumps(dict(active_fraction=np.mean(distances < np.cbrt(1.5))))
                )
        md.run(frame, 0)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
        actual = dict(
            energy=frame.meta["energy"], angle=frame.meta["energy_angle"], forces=forces
        )
        references = [("initial.npz", 1e-8)]
        if device == "cuda":
            references.append(("cpu.npz", 1e-9))
        for path, tolerance in references:
            with np.load(path) as ref:
                for name, value in actual.items():
                    np.testing.assert_allclose(
                        value,
                        ref[name],
                        atol=0,
                        rtol=tolerance,
                        equal_nan=False,
                        err_msg=f"{path} {name}",
                    )
        if device == "cpu":
            np.savez("cpu.npz", **actual)
        print(
            json.dumps(dict(lammps=20250722, atoms=N, initial="passed", device=device))
        )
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
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Tabulated angles require the CPU modes.",
    )
    parser.add_argument(
        "mode",
        choices=[
            "prepare",
            "cpu",
            "cuda",
            "lammps",
            "profile",
            "check-cuda",
            "check-cpu",
            "check-lammps",
        ],
    )
    parser.add_argument(
        "--style",
        choices=["charmm", "fourier", "harmonic", "cosine/squared", "sdk", "table"],
        default="charmm",
    )
    parser.add_argument("--atoms", type=int, choices=[46656, 50001], default=46656)
    args = parser.parse_args()
    if args.mode in ("cuda", "check-cuda") and args.style in ("sdk", "table"):
        parser.error(f"CUDA modes do not support --style {args.style}")
    N = args.atoms
    SIDE = (N / 0.8) ** (1 / 3) if N == 50001 else 36 / 0.8 ** (1 / 3)
    TRIPLES = np.arange(N, dtype=np.uint64).reshape(-1, 3)
    BONDS = np.vstack((TRIPLES[:, :2], TRIPLES[:, 1:]))
    ANGLE_TYPES = 2 if args.style in ("harmonic", "cosine/squared") else 1
    ANGLE_IDS = np.arange(len(TRIPLES), dtype=np.uint64) % ANGLE_TYPES
    mode = args.mode
    started = perf_counter()
    result = (
        atomiverse(mode, args.style)
        if mode not in ("prepare", "lammps", "check-lammps")
        else reference(mode, args.style)
    )
    if result:
        elapsed, energy, angle = result
        outside_run = perf_counter() - started - elapsed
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
                    outside_run_s=outside_run,
                    energy=energy,
                    angle=angle,
                ),
                allow_nan=False,
            )
        )
