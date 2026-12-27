"""Alternate static water evaluations against single-rank LAMMPS or CPU MD."""

import argparse
import ctypes
import json
import os
import time

import molpy
import numpy as np
from atomiverse.md import MD, FixEfield, FixWallLJ93, VirtualSites
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import CoulCut

N = 23
SPACING = 3.106
COUNT = N**3
DX = 0.9572 * np.cos(np.deg2rad(104.52 / 2))
DY = 0.9572 * np.sin(np.deg2rad(104.52 / 2))
ALPHA = 0.15 / DX
ORIGINS = (np.indices((N, N, N)).reshape(3, -1).T + 0.5) * SPACING
ORIGINS += np.random.default_rng(314159).uniform(-0.15, 0.15, ORIGINS.shape)
XYZ = ORIGINS[:, None, :] + np.array(
    [[0, 0, 0], [DX, DY, 0], [DX, -DY, 0], [0.15, 0, 0]]
)


def water():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(N * SPACING)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 4 * COUNT + 1, dtype=np.int32))
    atoms.insert("type_id", np.tile(np.array([1, 2, 2, 3], dtype=np.uint32), COUNT))
    atoms.insert("mass", np.tile([15.9994, 1.008, 1.008, 0.0], COUNT))
    atoms.insert("charge", np.tile([0.0, 0.52, 0.52, -1.04], COUNT))
    for k, col in zip("xyz", XYZ.reshape(-1, 3).T, strict=True):
        atoms.insert(k, col.copy())
    frame["atoms"] = atoms
    bonds = molpy.Block()
    parent = np.repeat(4 * np.arange(COUNT, dtype=np.uint32), 3)
    bonds.insert("atomi", parent)
    bonds.insert("atomj", parent + np.tile(np.array([1, 2, 3], dtype=np.uint32), COUNT))
    bonds.insert("type_id", np.ones(len(parent), dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def reference(wall):
    from lammps import lammps

    lmp = lammps(cmdargs=["-screen", "none", "-log", "none"])
    assert lmp.version() == 20250722
    rows = 4 if wall else 3
    lmp.commands_string(f"""
units metal
atom_style full
atom_modify map array sort 0 0
region cell block 0 {SPACING} 0 {SPACING} 0 {SPACING}
create_box {3 if wall else 2} cell bond/types 1 angle/types 1 extra/bond/per/atom 3 extra/angle/per/atom 1 extra/special/per/atom 3
create_atoms 1 single 1 1 1
create_atoms 2 single 1.5 1.7 1
create_atoms 2 single 1.5 0.3 1
mass 1 15.9994
mass 2 1.008
set type 2 charge 0.52
bond_style harmonic
angle_style harmonic
bond_coeff 1 0 0.9572
angle_coeff 1 0 104.52
special_bonds lj/coul 0 0 0
create_bonds single/bond 1 1 2
create_bonds single/bond 1 1 3
create_bonds single/angle 1 2 1 3
""")
    if wall:
        lmp.commands_string("""
create_atoms 3 single 1.15 1 1
mass 3 1
set type 3 charge -1.04
create_bonds single/bond 1 1 4
""")
    else:
        lmp.command("set type 1 charge -1.04")
    lmp.commands_string(f"""
set group all mol 1
replicate {N} {N} {N}
neighbor 1.0 bin
thermo_modify norm no
""")
    coords = np.ascontiguousarray(XYZ[:, :rows, :])
    lmp.scatter_atoms("x", 1, 3, coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if wall:
        lmp.commands_string("""
pair_style coul/cut 9
pair_coeff * *
fix load all wall/lj93 xlo -2.5 0.010338 3.6 12 units box pbc yes
fix_modify load energy yes
""")

    else:
        lmp.commands_string("""
pair_style lj/cut/tip4p/cut 1 2 1 1 0.15 9 9
pair_coeff * * 0 1
fix load all efield/tip4p 0.2 -0.1 0.05
fix_modify load energy yes
""")
    return lmp


def driver(wall, device):
    sim = MD(device=device, units="metal")
    sim.enable_profiling("off")
    sim.set_integrator(VelocityVerlet(0.001))
    sim.set_neighbor(NeighborList(9.0, 1.0))
    sim.set_evaluator(CoulCut(9.0, 0.0, 0.0, 0.0, coulomb=14.399645))
    sites = VirtualSites(device=device)
    for tag in range(1, 4 * COUNT, 4):
        sites.add_weighted3(tag + 3, tag, tag + 1, tag + 2, ALPHA)
    sim.set_observer(sites)
    if wall:
        sim.set_observer(FixWallLJ93(0, -1, -2.5, 0.010338, 3.6, 12.0, device=device))
    else:
        sim.on("post_force").add(FixEfield(0.2, -0.1, 0.05))
    sim.build()
    return sim


def compare(wall, device):
    rows = 4 if wall else 3
    sim = driver(wall, device)
    lmp = reference(wall) if device == "cpu" else None
    host = driver(wall, "cpu") if not lmp else None
    elapsed = []
    other = []
    for sample in range(6):
        frame = water()
        start = time.perf_counter()
        sim.run(frame, 0)
        elapsed.append(time.perf_counter() - start)
        if lmp:
            start = time.perf_counter()
            lmp.command("run 0 post no")
            if wall:
                # A static M is an explicit row. Transfer its complete force by tag.
                local = lmp.numpy.extract_atom("f")[: 4 * COUNT]
                index = np.argsort(lmp.numpy.extract_atom("id")[: 4 * COUNT]).reshape(
                    -1, 4
                )
                load = local[index[:, 3]]
                local[index[:, 0]] += (1 - ALPHA) * load
                local[index[:, 1]] += 0.5 * ALPHA * load
                local[index[:, 2]] += 0.5 * ALPHA * load
                local[index[:, 3]] = 0.0
            other.append(time.perf_counter() - start)
            ref = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).reshape(
                -1, rows, 3
            )
            energy = lmp.get_thermo("pe")
        else:
            twin = water()
            start = time.perf_counter()
            host.run(twin, 0)
            other.append(time.perf_counter() - start)
            ref = forces(twin)
            energy = twin.meta["energy"]
        actual = forces(frame)
        rtol = 1e-8 if lmp else 1e-9
        np.testing.assert_array_equal(actual[:, 3], 0.0)
        np.testing.assert_allclose(actual[:, : ref.shape[1]], ref, rtol=rtol, atol=0)
        np.testing.assert_allclose(frame.meta["energy"], energy, rtol=rtol, atol=0)
    print(
        json.dumps(
            dict(
                case="wall" if wall else "field",
                device=device,
                waters=COUNT,
                atoms=4 * COUNT,
                reference_atoms=ref.shape[1] * COUNT,
                reference="LAMMPS" if lmp else "cpu",
                version=lmp.version() if lmp else None,
                threads=os.environ["OMP_NUM_THREADS"],
                cutoff=9,
                skin=1,
                steps=0,
                samples=elapsed[1:],
                reference_samples=other[1:],
                t_s=min(elapsed[1:]),
                t_reference_s=min(other[1:]),
            )
        ),
        flush=True,
    )
    if lmp:
        lmp.close()


def forces(frame):
    atoms = frame["atoms"]
    return np.column_stack([atoms["f" + key] for key in "xyz"])[
        np.argsort(atoms["tag"])
    ].reshape(-1, 4, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Compare CPU with LAMMPS or CUDA with CPU.",
    )
    args = parser.parse_args()
    print(json.dumps({"load_before": os.getloadavg()}), flush=True)
    compare(False, args.device)
    compare(True, args.device)
    print(json.dumps({"load_after": os.getloadavg()}))
