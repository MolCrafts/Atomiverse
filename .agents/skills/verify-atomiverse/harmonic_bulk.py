"""Replay inspecttime.py from bond-harmonic-coincident-zero-rest/simplify-58f4b2c0a (time)."""

import json
import sys
import time

EDGE = 36
REST = {"zero": [0, 0], "mixed": [0, 1.2], "positive": [1.2, 1.2]}


def settings(case):
    return {
        "n": EDGE**3,
        "bonds": EDGE**2 * (EDGE - 1),
        "threads": 1,
        "units": "lj",
        "integrator": "nve",
        "seed": 424,
        "density": 0.84,
        "r0": REST[case],
        "k": 3,
        "cutoff": 2.5,
        "skin": 0.3,
        "dt": 0.001,
        "shift": True,
        "s12": 0,
        "warm_steps": 3,
    }


def run(backend, rest, steps):
    cfg = settings(rest)
    n, r0, warm_steps = cfg["n"], cfg["r0"], cfg["warm_steps"]
    side = (n / cfg["density"]) ** (1 / 3)
    if backend == "oracle":
        from lammps import lammps

        sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
        version = sim.version()
        if version != 20250722 or sim.extract_setting("world_size") != 1:
            raise ValueError("LAMMPS version/ranks")
        sim.commands_string(f"""units {cfg["units"]}
    atom_style bond
    read_data inspectbulk.data
    mass 1 1
    pair_style lj/cut {cfg["cutoff"]}
    pair_coeff * * 1 1
    pair_modify shift {"yes" if cfg["shift"] else "no"}
    special_bonds lj {cfg["s12"]} 1 1
    bond_style harmonic
    bond_coeff 1 {cfg["k"]} {r0[0]}
    bond_coeff 2 {cfg["k"]} {r0[1]}
    neighbor {cfg["skin"]} bin
    neigh_modify every 1 delay 0 check yes
    fix int all {cfg["integrator"]}
    timestep {cfg["dt"]}
    thermo_style custom step pe ebond pxx pyy pzz pxy pxz pyz
    thermo_modify norm no
    thermo 0""")
        start = time.perf_counter()
        sim.command(f"run {warm_steps} post no")
        warm = time.perf_counter() - start
        start = time.perf_counter()
        sim.command(f"run {steps} post no")
        elapsed = time.perf_counter() - start
        e, b = sim.get_thermo("pe"), sim.get_thermo("ebond")
        if sim.get_thermo("step") != warm_steps + steps or sim.get_natoms() != n:
            raise ValueError("Incomplete LAMMPS run")
        sim.close()
    else:
        import atomiverse as av
        import molpy
        import numpy as np
        from atomiverse.md import MD
        from atomiverse.neighbor import NeighborList
        from atomiverse.potentials import bond, pair

        version = av.__version__
        if backend == "generate":
            xyz = (
                (
                    np.indices((EDGE,) * 3).reshape(3, -1).T
                    + 0.5
                    + np.random.default_rng(cfg["seed"]).uniform(-0.04, 0.04, (n, 3))
                )
                * side
                / EDGE
            )
            i = np.arange(n, dtype=np.uint64)
            i = i[i % EDGE != EDGE - 1]
            types = 1 + i % 2
            np.savez("bulk.npz", xyz=xyz, i=i, types=types)
            with open("inspectbulk.data", "w") as f:
                print(
                    f"bulk\n\n{n} atoms\n{len(i)} bonds\n1 atom types\n2 bond types\n",
                    file=f,
                )
                for k in "xyz":
                    print(f"0 {side} {k}lo {k}hi", file=f)
                print("\nAtoms\n", file=f)
                for j, p in enumerate(xyz):
                    print(j + 1, j // EDGE + 1, 1, *p, file=f)
                print("\nBonds\n", file=f)
                for j, t in enumerate(types):
                    print(j + 1, t, int(i[j]) + 1, int(i[j]) + 2, file=f)
            return
        with np.load("bulk.npz") as data:
            xyz, i, types = data["xyz"], data["i"], data["types"]
        f = molpy.Frame()
        f.meta["units_style"] = cfg["units"]
        f.box = molpy.Box.cube(side)
        a = molpy.Block()
        for k, v in zip("xyz", xyz.T):
            a.insert(k, v.copy())
            a.insert("v" + k, np.zeros(n))
        a.insert("mass", np.ones(n))
        a.insert("type_id", np.ones(n, dtype=np.uint64))
        f["atoms"] = a
        bonds = molpy.Block()
        for k, v in zip(("atomi", "atomj", "type_id"), (i, i + 1, types)):
            bonds.insert(k, v)
        f["bonds"] = bonds
        sim = MD(dt=cfg["dt"], units=cfg["units"])
        sim.set_neighbor(NeighborList(cfg["cutoff"], cfg["skin"]))
        sim.set_evaluator(
            pair.LJCut(1, 1, cfg["cutoff"], s12=cfg["s12"], energy_shift=cfg["shift"])
        )
        sim.set_evaluator(bond.Harmonic([0, cfg["k"], cfg["k"]], [0, *r0]))
        sim.set_thermo(0)
        start = time.perf_counter()
        sim.run(f, warm_steps)
        warm = time.perf_counter() - start
        if sim.profile()["steps"] != warm_steps:
            raise ValueError("Incomplete warm-up")
        start = time.perf_counter()
        sim.run(f, steps)
        elapsed = time.perf_counter() - start
        if sim.profile()["steps"] != warm_steps + steps:
            raise ValueError("Incomplete CPU run")
        e, b = f.meta["energy"], f.meta["energy_bond"]
    print(
        json.dumps(
            {
                "settings": cfg,
                "n": n,
                "bonds": cfg["bonds"],
                "r0": r0,
                "backend": backend,
                "version": version,
                "case": rest,
                "steps": steps,
                "warm": warm,
                "t_s": elapsed,
                "pe": e,
                "ebond": b,
            }
        )
    )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
