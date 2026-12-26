"""Single-rank, single-thread NVE comparison. Run with OMP_NUM_THREADS=1."""

import json
import math
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from lammps import lammps

ALPHA, CUTOFF, SKIN = 0.85, 3.5, 0.3
DT, STEPS = 0.002, 20
DENSITY = 0.8


def bulk():
    # Displace an FCC liquid starting configuration without close contacts.
    cells = 23
    rng = np.random.default_rng(812)
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    lattice = np.indices((cells,) * 3).reshape(3, -1).T
    xyz = (lattice[:, None] + basis).reshape(-1, 3)
    xyz += rng.uniform(0.15, 0.35, xyz.shape)
    spacing = (4 / DENSITY) ** (1 / 3)
    v = rng.normal(size=xyz.shape)
    v -= v.mean(axis=0)
    q = rng.permutation(np.tile([1.0, -1.0], len(xyz) // 2))
    return cells * spacing, xyz * spacing, v, q


def cpu(pair, side, xyz, v, q):
    f = molpy.Frame()
    f.box = molpy.Box.cube(side)
    f.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for i, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, i].copy())
        atoms.insert("v" + key, v[:, i].copy())
    atoms.insert("mass", np.ones(len(q)))
    atoms.insert("charge", q.copy())
    atoms.insert("type_id", (q < 0).astype(np.uint64))
    f["atoms"] = atoms
    md = av.MD(dt=DT, units="lj", device="cpu")
    md.set_neighbor(av.NeighborList(CUTOFF, SKIN))
    md.set_evaluator(pair(ALPHA, CUTOFF))
    md.build()
    start = perf_counter()
    md.run(f, STEPS)
    return perf_counter() - start, f.meta["energy"]


def oracle(sim, style, side, xyz, v, q):
    sim.commands_string(f"""
clear
units lj
atom_style charge
boundary p p p
region cell block 0 {side} 0 {side} 0 {side} units box
create_box 2 cell
mass * 1
""")
    if sim.create_atoms(
        len(q), None, (1 + (q < 0)).tolist(), xyz.ravel().tolist(), v.ravel().tolist()
    ) != len(q):
        raise ValueError("Incomplete bulk cell")
    sim.commands_string(f"""
set type 1 charge 1
set type 2 charge -1
pair_style coul/{style} {ALPHA} {CUTOFF}
pair_coeff * *
neighbor {SKIN} bin
neigh_modify delay 0 every 1 check yes
fix integrate all nve
timestep {DT}
thermo_style custom step pe ke pxx pyy pzz pxy pxz pyz
thermo_modify norm no
thermo 1
""")
    start = perf_counter()
    sim.command(f"run {STEPS} post no")
    return perf_counter() - start, sim.get_thermo("pe")


def main():
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Use OMP_NUM_THREADS=1 for both engines")
    data = bulk()
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        for style, pair in (("dsf", av.PairCoulDSF), ("wolf", av.PairCoulWolf)):
            before = os.getloadavg()
            trials = []
            for trial in range(6):
                t, pe = cpu(pair, *data)
                ref, expected = oracle(sim, style, *data)
                if not math.isclose(pe, expected, rel_tol=1e-8):
                    raise AssertionError((style, pe, expected))
                if trial:
                    trials.append([t, ref])
            best, baseline = map(min, zip(*trials))
            print(
                json.dumps(
                    dict(
                        style=style,
                        atoms=len(data[-1]),
                        density=DENSITY,
                        alpha=ALPHA,
                        cutoff=CUTOFF,
                        skin=SKIN,
                        threads=1,
                        dt=DT,
                        steps=STEPS,
                        units="lj",
                        integrator="nve",
                        atomiverse=av.__version__,
                        lammps=sim.version(),
                        load_before=before,
                        load_after=os.getloadavg(),
                        trials=trials,
                        pe=pe,
                        pe_oracle=expected,
                        t_s=best,
                        t_oracle_s=baseline,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
