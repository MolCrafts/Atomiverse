"""Five alternating public single points on one perturbed periodic salt lattice."""

import ctypes
import json
import math
import os
from time import perf_counter

import atomiverse
import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.longrange import CoulLong, KSpaceEwald
from atomiverse.neighbor import NeighborList
from lammps import lammps


def main():
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Set OMP_NUM_THREADS=1 for single-rank serial LAMMPS")
    length, alpha, cutoff, skin, k = 36, 0.32, 9.5, 0.3, 22
    accuracy = math.exp(-1.00001 * (math.pi * k / (alpha * length)) ** 2)
    n = length**3
    grid = np.indices((length,) * 3).reshape(3, -1).T
    q = (-1.0) ** grid.sum(axis=1)
    # Keep squared distances on table nodes throughout the cutoff sphere.
    xyz = grid + np.random.default_rng(20250722).integers(3, 6, (n, 3)) / 8
    tags = np.arange(1, n + 1, dtype=np.int32)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(length)
    atoms = molpy.Block()
    atoms.insert("tag", tags)
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    atoms.insert("charge", q.copy())
    for name, data in zip("xyz", xyz.T):
        atoms.insert(name, data.copy())
    frame["atoms"] = atoms
    sim = Evaluate(device="cpu", units="lj")
    sim.set_neighbor(NeighborList(cutoff, skin))
    sim.set_evaluator(CoulLong(alpha, cutoff))
    sim.set_evaluator(KSpaceEwald(alpha, accuracy))

    oracle = lammps(cmdargs=["-screen", "none", "-log", "none"])
    try:
        if oracle.version() != 20250722 or oracle.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        oracle.commands_string(f"""units lj
atom_style charge
atom_modify map array
region cell block 0 {length} 0 {length} 0 {length} units box
create_box 1 cell
mass 1 1""")
        if oracle.create_atoms(n, tags, [1] * n, xyz.ravel()) != n:
            raise RuntimeError("Incomplete lattice")
        oracle.scatter_atoms(
            "q", 1, 1, q.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        )
        oracle.commands_string(f"""neighbor {skin} bin
neigh_modify one 8000 page 100000
pair_style coul/long {cutoff}
pair_coeff * *
pair_modify table 16 tabinner 0.6
kspace_style ewald 1e-10
kspace_modify gewald {alpha} kmax/ewald {k} {k} {k}
compute pv all pressure NULL virial
thermo_style custom step pe c_pv
thermo_modify norm no""")
        settings = dict(
            atomiverse=atomiverse.__version__,
            lammps=oracle.version(),
            n=n,
            length=length,
            threads=1,
            iterations=0,
            alpha=alpha,
            cutoff=cutoff,
            skin=skin,
            k=k,
            modes=22236,
            accuracy=accuracy,
        )
        print(json.dumps(dict(**settings, load_before=os.getloadavg())), flush=True)
        times = []
        for run in range(6):
            start = perf_counter()
            sim.run(frame)
            cpu = perf_counter() - start
            start = perf_counter()
            oracle.command("run 0 post no")
            ref = perf_counter() - start
            np.testing.assert_allclose(
                frame.meta["energy"], oracle.get_thermo("pe"), rtol=1e-8, atol=0
            )
            if run:
                times.append((cpu, ref))
            print(
                json.dumps(
                    dict(
                        **settings,
                        run=run,
                        cpu_s=cpu,
                        oracle_s=ref,
                        energy=frame.meta["energy"],
                        pe=oracle.get_thermo("pe"),
                    )
                ),
                flush=True,
            )
        atoms = frame["atoms"]
        forces = np.column_stack([atoms["f" + a] for a in "xyz"])
        ordered = forces[np.argsort(atoms["tag"])].ravel()
        pressure = oracle.extract_compute("pv", 0, 1)
        np.testing.assert_allclose(
            frame.meta["stress"], np.array(pressure[:6]) * length**3, rtol=1e-8, atol=0
        )
        np.testing.assert_allclose(
            ordered, np.array(oracle.gather_atoms("f", 1, 3)), rtol=1e-8, atol=0
        )
        print(
            json.dumps(
                dict(
                    **settings,
                    load_after=os.getloadavg(),
                    t_s=min(t[0] for t in times),
                    t_oracle_s=min(t[1] for t in times),
                )
            )
        )
    finally:
        oracle.close()


if __name__ == "__main__":
    main()
