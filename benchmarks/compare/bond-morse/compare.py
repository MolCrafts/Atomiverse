"""Time five alternating public MD runs on the same periodic chain melt.

Run with OMP_NUM_THREADS=1, a single MPI rank and both Python modules
available. The temporary LAMMPS data file is written before timing.
"""

import argparse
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
from atomiverse.potentials.bond import Morse
from atomiverse.potentials.pair import LJCut

WIDTH = 37
N = WIDTH**3
SIDE = (N / 0.85) ** (1 / 3)
CUTOFF = 2 ** (1 / 6)
SKIN = 0.3
STEPS = 100
DT = 0.002
PARAMS = [[12.0, 2.0, 1.0], [15.0, 1.8, 1.05]]
rng = np.random.default_rng(215)
xyz = (np.indices((WIDTH,) * 3).reshape(3, N).T + 0.5) * SIDE / WIDTH
xyz += rng.uniform(-0.03, 0.03, xyz.shape)
velocity = rng.normal(0, 1, xyz.shape)
velocity -= velocity.mean(axis=0)
first = np.arange(N, dtype=np.uint64).reshape(-1, WIDTH)[:, :-1].ravel()
kind = first % 2


def md_run(device):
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
    bonds.insert("type_id", kind.copy())
    frame["bonds"] = bonds
    md = MD(device=device, units="lj")
    md.enable_profiling("off")
    md.set_integrator(VelocityVerlet(DT))
    md.set_neighbor(NeighborList(CUTOFF, SKIN))
    md.set_evaluator(LJCut(1.0, 1.0, CUTOFF))
    md.set_evaluator(Morse(*np.asarray(PARAMS).T.tolist()))
    md.set_thermo(STEPS)
    start = perf_counter()
    md.run(frame, STEPS)
    return perf_counter() - start, frame.meta["energy"], frame.meta["energy_bond"]


def oracle_run(sim, path):
    coeffs = "\n".join(
        f"bond_coeff {i} {d} {a} {r}" for i, (d, a, r) in enumerate(PARAMS, 1)
    )
    sim.commands_string(f"""clear
units lj
atom_style bond
boundary p p p
read_data "{path}"
special_bonds lj 1 1 1
pair_style lj/cut {CUTOFF}
pair_modify shift yes
pair_coeff * * 1 1
bond_style morse
{coeffs}
neighbor {SKIN} bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 3.0
fix stepper all nve
timestep {DT}
thermo {STEPS}
thermo_style custom step pe ebond press
thermo_modify norm no
""")
    start = perf_counter()
    sim.command(f"run {STEPS} post no")
    return perf_counter() - start, sim.get_thermo("pe"), sim.get_thermo("ebond")


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 for both engines")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="alternate CPU and CUDA without LAMMPS"
    )
    args = parser.parse_args()
    info = {
        "atoms": N,
        "bonds": len(first),
        "steps": STEPS,
        "threads": 1,
        "dt": DT,
        "skin": SKIN,
        "cutoff": CUTOFF,
        "load_before": os.getloadavg(),
    }
    if args.cuda:
        for trial in range(5):
            for device in ("cpu", "cuda"):
                elapsed, energy, bond = md_run(device)
                print(
                    json.dumps(
                        dict(
                            **info,
                            trial=trial,
                            device=device,
                            t_s=elapsed,
                            energies=[energy, bond],
                            load_after=os.getloadavg(),
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
        raise SystemExit

    from lammps import lammps

    with (
        TemporaryDirectory() as folder,
        lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim,
    ):
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        path = Path(folder) / "chains.data"
        ids = np.arange(1, N + 1)
        with path.open("w") as out:
            print(
                f"Chain melt\n\n{N} atoms\n{len(first)} bonds\n1 atom types\n2 bond types\n",
                file=out,
            )
            for axis in "xyz":
                print(f"0 {SIDE} {axis}lo {axis}hi", file=out)
            print("\nMasses\n\n1 1\n\nAtoms # bond\n", file=out)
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
                    (np.arange(1, len(first) + 1), kind + 1, first + 1, first + 2)
                ),
                fmt="%d",
            )
        info["lammps"] = sim.version()
        times = []
        for trial in range(5):
            cpu = md_run("cpu")
            ref = oracle_run(sim, path)
            print(
                json.dumps(
                    dict(
                        **info,
                        trial=trial,
                        t_s=cpu[0],
                        t_oracle_s=ref[0],
                        energies=cpu[1:],
                        reference=ref[1:],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
            np.testing.assert_allclose(cpu[1:], ref[1:], rtol=1e-8, atol=0)
            times.append((cpu[0], ref[0]))
        best, oracle = np.min(times, axis=0)
        print(
            json.dumps(
                dict(**info, t_s=best, t_oracle_s=oracle, load_after=os.getloadavg())
            )
        )
