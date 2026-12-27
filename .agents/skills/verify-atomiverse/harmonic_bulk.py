"""Replay inspecttime.py from bond-harmonic-coincident-zero-rest/simplify-58f4b2c0a (time)."""

import sys, time, json

backend, rest, steps = sys.argv[1:]
n = 36**3
side = (n / 0.84) ** (1 / 3)
r0 = {"zero": (0, 0), "positive": (1.2, 1.2), "mixed": (0, 1.2)}[rest]
if backend == "oracle":
    from lammps import lammps

    sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
    version = sim.version()
    if version != 20250722 or sim.extract_setting("world_size") != 1:
        raise ValueError("LAMMPS version/ranks")
    sim.commands_string(f"""units lj
atom_style bond
read_data inspectbulk.data
mass 1 1
pair_style lj/cut 2.5
pair_coeff * * 1 1
pair_modify shift yes
special_bonds lj 0 1 1
bond_style harmonic
bond_coeff 1 3 {r0[0]}
bond_coeff 2 3 {r0[1]}
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
fix int all nve
timestep 0.001
thermo_style custom step pe ebond pxx pyy pzz pxy pxz pyz
thermo_modify norm no
thermo 0""")
    start = time.perf_counter()
    sim.command("run 3 post no")
    warm = time.perf_counter() - start
    start = time.perf_counter()
    sim.command(f"run {steps} post no")
    elapsed = time.perf_counter() - start
    e, b = sim.get_thermo("pe"), sim.get_thermo("ebond")
    if sim.get_thermo("step") != 3 + int(steps) or sim.get_natoms() != n:
        raise ValueError("Incomplete LAMMPS run")
    sim.close()
else:
    import numpy as np, molpy, atomiverse as av
    from atomiverse.md import MD
    from atomiverse.potentials import bond, pair
    from atomiverse.neighbor import NeighborList

    version = av.__version__
    if backend == "generate":
        xyz = (
            (
                np.indices((36,) * 3).reshape(3, -1).T
                + 0.5
                + np.random.default_rng(424).uniform(-0.04, 0.04, (n, 3))
            )
            * side
            / 36
        )
        i = np.arange(n, dtype=np.uint64)
        i = i[i % 36 != 35]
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
                print(j + 1, j // 36 + 1, 1, *p, file=f)
            print("\nBonds\n", file=f)
            for j, t in enumerate(types):
                print(j + 1, t, int(i[j]) + 1, int(i[j]) + 2, file=f)
        sys.exit()
    with np.load("bulk.npz") as data:
        xyz, i, types = data["xyz"], data["i"], data["types"]
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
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
    sim = MD(dt=0.001, units="lj")
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(pair.LJCut(1, 1, 2.5, s12=0, energy_shift=True))
    sim.set_evaluator(bond.Harmonic([0, 3, 3], [0, *r0]))
    sim.set_thermo(0)
    start = time.perf_counter()
    sim.run(f, 3)
    warm = time.perf_counter() - start
    if sim.profile()["steps"] != 3:
        raise ValueError("Incomplete warm-up")
    start = time.perf_counter()
    sim.run(f, int(steps))
    elapsed = time.perf_counter() - start
    if sim.profile()["steps"] != 3 + int(steps):
        raise ValueError("Incomplete CPU run")
    e, b = f.meta["energy"], f.meta["energy_bond"]
print(
    json.dumps(
        dict(
            r0=r0,
            backend=backend,
            version=version,
            case=rest,
            n=n,
            bonds=n - n // 36,
            steps=int(steps),
            warm=warm,
            t_s=elapsed,
            pe=e,
            ebond=b,
        )
    )
)
