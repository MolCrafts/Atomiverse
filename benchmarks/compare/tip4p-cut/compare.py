"""Alternate CPU Evaluate with CUDA Evaluate or LAMMPS run 0 on the same periodic water box."""

import argparse
import ctypes
import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np

SHAPE = (32, 32, 16)
COUNT = int(np.prod(SHAPE))
SPACING = 3.106
OH = 0.9572
ANGLE_DEG = 104.52
THETA = np.deg2rad(ANGLE_DEG)
QDIST = 0.15
EPSILON = 0.155
SIGMA = 3.15365
CUTOFF = 9
SKIN = 1
# Use LJ units with length 1 Å and energy 1 kcal/mol to match Coulomb constants.
QH = 0.52 * np.sqrt(332.06371)


def water_frame(xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(
        molpy.core.Cell.matrix(np.diag(np.array(SHAPE) * SPACING).tolist())
    )
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 3 * COUNT + 1, dtype=np.int32))
    atoms.insert("type_id", np.tile(np.array([1, 2, 2], dtype=np.uint64), COUNT))
    atoms.insert("charge", np.tile([-2 * QH, QH, QH], COUNT))
    atoms.insert("mass", np.tile([15.9994, 1.008, 1.008], COUNT))
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    oxygen = np.arange(0, 3 * COUNT, 3, dtype=np.uint64)
    for name, endpoints in (
        (
            "bonds",
            (oxygen.repeat(2), np.column_stack((oxygen + 1, oxygen + 2)).ravel()),
        ),
        ("angles", (oxygen + 1, oxygen, oxygen + 2)),
    ):
        block = molpy.Block()
        for key, column in zip(("atomi", "atomj", "atomk"), endpoints):
            block.insert(key, column)
        block.insert("type_id", np.zeros(len(endpoints[0]), dtype=np.uint64))
        frame[name] = block
    return frame


def configure_lammps(lmp, xyz):
    if lmp.version() != 20250722 or lmp.extract_setting("world_size") != 1:
        raise RuntimeError("Use one LAMMPS 20250722 rank")
    lmp.commands_string(f"""
units lj
atom_style full
atom_modify map array sort 0 0
region cell block 0 {SPACING} 0 {SPACING} 0 {SPACING} units box
create_box 2 cell bond/types 1 angle/types 1 extra/bond/per/atom 2 extra/angle/per/atom 1 extra/special/per/atom 2
create_atoms 1 single 1 1 1 units box
create_atoms 2 single 1.5 1.7 1 units box
create_atoms 2 single 1.5 0.3 1 units box
mass 1 15.9994
mass 2 1.008
set type 1 charge {-2 * QH}
set type 2 charge {QH}
set group all mol 1
bond_style harmonic
angle_style harmonic
bond_coeff 1 0 {OH}
angle_coeff 1 0 {ANGLE_DEG}
special_bonds lj/coul 0 0 0
create_bonds single/bond 1 1 2
create_bonds single/bond 1 1 3
create_bonds single/angle 1 2 1 3
replicate {SHAPE[0]} {SHAPE[1]} {SHAPE[2]}
pair_style lj/cut/tip4p/cut 1 2 1 1 {QDIST} {CUTOFF} {CUTOFF}
pair_coeff * * 0 1
pair_coeff 1 1 {EPSILON} {SIGMA}
pair_modify shift yes
neighbor {SKIN} bin
compute pv all pressure NULL virial
thermo_style custom step pe c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
thermo_modify norm no
""")
    lmp.scatter_atoms("x", 1, 3, xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))


def evaluator(device):
    pair = av.PairLJCutTip4pCut(1, 2, QDIST, OH, THETA, EPSILON, SIGMA, CUTOFF)
    pair.set_special_bonds(0, 0, 0)
    sim = av.Evaluate(device=device, units="lj")
    sim.set_neighbor(av.NeighborList(pair.neighbor_cutoff(), SKIN))
    sim.set_evaluator(pair)
    sim.build()

    return sim


def observables(frame):
    atoms = frame["atoms"]
    forces = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
    return np.r_[
        frame.meta["energy"],
        forces[np.argsort(atoms["tag"])].ravel(),
        frame.meta["stress"],
    ]


def coordinates():
    rng = np.random.default_rng(314159)
    origins = (np.indices(SHAPE).reshape(3, -1).T + 0.5) * SPACING
    origins += rng.uniform(-0.15, 0.15, origins.shape)
    # Random orthonormal bisector and transverse axes.
    axes, _ = np.linalg.qr(rng.normal(size=(COUNT, 3, 3)))
    bisector = axes[:, :, 0] * rng.choice([-1, 1], (COUNT, 1))
    center = origins + OH * np.cos(THETA / 2) * bisector
    offset = OH * np.sin(THETA / 2) * axes[:, :, 1]
    xyz = np.ascontiguousarray(
        np.stack((origins, center + offset, center - offset), axis=1).reshape(-1, 3)
    )
    return xyz


def compare(lmp=None):
    xyz = coordinates()
    cpu = evaluator("cpu")
    if lmp is None:
        cuda = evaluator("cuda")
    else:
        configure_lammps(lmp, xyz)

    settings = dict(
        atomiverse=av.__version__,
        lammps=lmp.version() if lmp is not None else None,
        atoms=len(xyz),
        threads=int(os.environ["OMP_NUM_THREADS"]),
        ranks=1,
        steps=0,
        cutoff=CUTOFF,
        skin=SKIN,
        units="lj",
        load_before=os.getloadavg(),
    )
    cpu_s, other_s = [], []
    for sample in range(6):
        frame = water_frame(xyz)
        start = perf_counter()
        cpu.run(frame)
        cpu_s.append(perf_counter() - start)
        if lmp is None:
            other = water_frame(xyz)
            start = perf_counter()
            cuda.run(other)
            other_s.append(perf_counter() - start)
            energy = other.meta["energy"]
            if not sample:
                np.testing.assert_allclose(
                    observables(other), observables(frame), atol=0, rtol=1e-9
                )
        else:
            start = perf_counter()
            lmp.command("run 0 post no")
            other_s.append(perf_counter() - start)
            energy = lmp.get_thermo("pe")
            if not sample:
                forces = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3))
                pressure = lmp.extract_compute("pv", 0, 1)
                virial = (
                    np.array(pressure[:6])
                    * lmp.get_thermo("vol")
                    / lmp.extract_global("nktv2p")
                )
                np.testing.assert_allclose(
                    observables(frame), np.r_[energy, forces, virial], atol=0, rtol=1e-8
                )
        if lmp is None:
            np.testing.assert_allclose(energy, frame.meta["energy"], atol=0, rtol=1e-9)
        else:
            np.testing.assert_allclose(frame.meta["energy"], energy, atol=0, rtol=1e-8)
    key = "cuda" if lmp is None else "oracle"
    settings[key + "_s"] = other_s[1:]
    settings["t_" + key + "_s"] = min(other_s[1:])
    print(
        json.dumps(
            dict(
                settings,
                load_after=os.getloadavg(),
                cpu_s=cpu_s[1:],
                t_s=min(cpu_s[1:]),
                energy=frame.meta["energy"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Compare CPU with LAMMPS (cpu) or with CUDA (cuda)",
    )
    if parser.parse_args().device == "cuda":
        compare()
    else:
        from lammps import lammps

        with lammps(cmdargs=["-log", "none", "-screen", "none"]) as engine:
            compare(engine)
