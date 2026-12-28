"""Time five alternating public MD runs on the same periodic chain melt.

Run with OMP_NUM_THREADS=1, a single MPI rank and both Python modules
available. The temporary LAMMPS data file is written before timing.
"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import molpy
import numpy as np
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import Harmonic
from atomiverse.potentials.dihedral import Table
from atomiverse.potentials.pair import LJCut
from lammps import lammps

WIDTH = 74
N = 36 * 38 * 37
SIDE = (N / 0.85) ** (1 / 3)
CUTOFF = 2 ** (1 / 6)
SKIN = 0.3
STEPS = 100
DT = 0.002
R = np.linspace(0, 2 * np.pi, 300, endpoint=False)
E = np.array([1 + np.cos(R), 1 + 0.4 * np.sin(R)])
F = np.array([np.sin(R), -0.4 * np.cos(R)])
POINTS = 601
SPLINE = os.environ.get("SPLINE") == "1"
rng = np.random.default_rng(215)
# Each pair of lanes forms a zigzag chain with right-angle bends.
tiles = np.indices((36, 19, 37)).reshape(3, -1).T * [1, 2, 1]
sites = (tiles[:, None, :] + [[0, 0, 0], [0, 1, 0]]).reshape(-1, 37, 2, 3)
sites[:, 1::2] = sites[:, 1::2, ::-1].copy()
xyz = (sites.reshape(N, 3) + 0.5) * SIDE / [36, 38, 37]
xyz += rng.uniform(-0.03, 0.03, xyz.shape)
velocity = rng.normal(0, 1, xyz.shape)
velocity -= velocity.mean(axis=0)
first = np.arange(N, dtype=np.uint64).reshape(-1, WIDTH)[:, :-1].ravel()
start_row = first[first % WIDTH < WIDTH - 3]
kind = start_row % 2


def cpu_run():
    setup = perf_counter()
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(SIDE)
    atoms = molpy.Block()
    atoms.insert("mass", np.ones(N))
    atoms.insert("tag", np.arange(1, N + 1, dtype=np.int32))
    atoms.insert("type_id", np.ones(N, np.uint64))
    for i, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, i].copy())
        atoms.insert("v" + key, velocity[:, i].copy())
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", first.copy())
    bonds.insert("atomj", first + 1)
    bonds.insert("type_id", np.zeros_like(first))
    frame["bonds"] = bonds
    torsions = molpy.Block()
    for i, k in enumerate("ijkl"):
        torsions.insert("atom" + k, start_row + i)
    torsions.insert("type_id", kind.copy())
    frame["dihedrals"] = torsions
    md = MD(device="cpu", units="lj")
    md.enable_profiling("off")
    md.set_integrator(VelocityVerlet(DT))
    md.set_neighbor(NeighborList(CUTOFF, SKIN))
    md.set_evaluator(LJCut(1.0, 1.0, CUTOFF))
    md.set_evaluator(Harmonic([100], [1.05]))
    md.set_evaluator(
        Table([R.tolist()] * 2, E.tolist(), F.tolist(), POINTS, spline=SPLINE)
    )
    md.set_thermo(STEPS)
    start = perf_counter()
    md.run(frame, STEPS)
    return (
        perf_counter() - start,
        start - setup,
        frame.meta["energy"],
        frame.meta["energy_dihedral"],
    )


def oracle_run(sim, path):
    setup = perf_counter()
    table = path.with_suffix(".table")
    coeffs = "\n".join(f'dihedral_coeff {i} "{table}" B{i}' for i in (1, 2))
    sim.commands_string(f"""clear
units lj
atom_style molecular
boundary p p p
read_data "{path}"
special_bonds lj 1 1 1
pair_style lj/cut {CUTOFF}
pair_modify shift yes
pair_coeff * * 1 1
bond_style harmonic
bond_coeff 1 100 1.05
dihedral_style table {"spline" if SPLINE else "linear"} {POINTS}
{coeffs}
neighbor {SKIN} bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 3.0
fix stepper all nve
timestep {DT}
thermo {STEPS}
thermo_style custom step pe edihed press
thermo_modify norm no
""")
    start = perf_counter()
    sim.command(f"run {STEPS} post no")
    return (
        perf_counter() - start,
        start - setup,
        sim.get_thermo("pe"),
        sim.get_thermo("edihed"),
    )


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 for both engines")
    with (
        TemporaryDirectory() as folder,
        lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim,
    ):
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        path = Path(folder) / "chains.data"
        with path.with_suffix(".table").open("w") as out:
            for i in range(2):
                print(f"\nB{i + 1}\nN {len(R)} RADIANS\n", file=out)
                np.savetxt(
                    out,
                    np.column_stack((np.arange(1, len(R) + 1), R, E[i], F[i])),
                    fmt="%d %.17g %.17g %.17g",
                )
        ids = np.arange(1, N + 1)
        with path.open("w") as out:
            print(
                f"Chain melt\n\n{N} atoms\n{len(first)} bonds\n{len(start_row)} dihedrals\n1 atom types\n1 bond types\n2 dihedral types\n",
                file=out,
            )
            for axis in "xyz":
                print(f"0 {SIDE} {axis}lo {axis}hi", file=out)
            print("\nMasses\n\n1 1\n\nAtoms # molecular\n", file=out)
            np.savetxt(
                out,
                np.column_stack((ids, (ids - 1) // WIDTH + 1, xyz)),
                fmt="%d %d 1 %.17g %.17g %.17g",
            )
            print("\nVelocities\n", file=out)
            np.savetxt(
                out, np.column_stack((ids, velocity)), fmt="%d %.17g %.17g %.17g"
            )
            print("\nBonds\n", file=out)
            np.savetxt(
                out,
                np.column_stack(
                    (
                        np.arange(1, len(first) + 1),
                        np.ones_like(first),
                        first + 1,
                        first + 2,
                    )
                ),
                fmt="%d",
            )
            print("\nDihedrals\n", file=out)
            np.savetxt(
                out,
                np.column_stack(
                    (
                        np.arange(1, len(kind) + 1),
                        kind + 1,
                        *(start_row + i for i in range(1, 5)),
                    )
                ),
                fmt="%d",
            )
        cpu_run()
        oracle_run(sim, path)
        info = {
            "spline": SPLINE,
            "dihedrals": len(kind),
            "atoms": N,
            "bonds": len(first),
            "steps": STEPS,
            "threads": 1,
            "lammps": sim.version(),
            "dt": DT,
            "skin": SKIN,
            "cutoff": CUTOFF,
            "load_before": os.getloadavg(),
        }
        times = []
        for trial in range(int(os.environ.get("TRIALS", "5"))):
            cpu = cpu_run()
            ref = oracle_run(sim, path)
            print(
                json.dumps(
                    dict(
                        **info,
                        trial=trial,
                        t_s=cpu[0],
                        t_oracle_s=ref[0],
                        setup_s=cpu[1],
                        oracle_setup_s=ref[1],
                        energies=cpu[2:],
                        reference=ref[2:],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
            np.testing.assert_allclose(
                cpu[2:], ref[2:], rtol=1e-8, atol=0, equal_nan=False
            )
            times.append((cpu[0], ref[0]))
        best, oracle = np.min(times, axis=0)
        print(
            json.dumps(
                dict(**info, t_s=best, t_oracle_s=oracle, load_after=os.getloadavg())
            )
        )
