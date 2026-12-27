"""Time five alternating public MD runs on the same binary Mie liquid.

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
from atomiverse.potentials.pair import MieCut
from lammps import lammps

WIDTH = 37
N = WIDTH**3
SIDE = (N / 0.85) ** (1 / 3)
CUTOFF = 2.5
SKIN = 0.3
STEPS = 40
DT = 0.002
PARAMS = [[1.0, 1.0, 13.5, 5.25], [0.8, 0.95, 10.2, 6.3]]
rng = np.random.default_rng(215)
xyz = (np.indices((WIDTH,) * 3).reshape(3, N).T + 0.5) * SIDE / WIDTH
xyz += rng.uniform(-0.03, 0.03, xyz.shape)
velocity = rng.normal(0, 1, xyz.shape)
velocity -= velocity.mean(axis=0)
kind = np.arange(N, dtype=np.uint64) % 2


def cpu_run():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(SIDE)
    atoms = molpy.Block()
    atoms.insert("mass", np.ones(N))
    atoms.insert("tag", np.arange(1, N + 1, dtype=np.int32))
    atoms.insert("type_id", kind.copy())
    for i, key in enumerate("xyz"):
        atoms.insert(key, xyz[:, i].copy())
        atoms.insert("v" + key, velocity[:, i].copy())
    frame["atoms"] = atoms
    md = MD(device="cpu", units="lj")
    md.enable_profiling("off")
    md.set_integrator(VelocityVerlet(DT))
    md.set_neighbor(NeighborList(CUTOFF, SKIN))
    md.set_evaluator(
        MieCut({(i, i): row for i, row in enumerate(PARAMS)}, CUTOFF, shift=True)
    )
    md.set_thermo(STEPS)
    start = perf_counter()
    md.run(frame, STEPS)
    return perf_counter() - start, frame.meta["energy"]


def oracle_run(sim, path):
    coeffs = "\n".join(
        f"pair_coeff {i} {i} {eps} {sigma} {n} {m}"
        for i, (eps, sigma, n, m) in enumerate(PARAMS, 1)
    )
    sim.commands_string(f"""clear
units lj
atom_style atomic
boundary p p p
read_data "{path}"
pair_style mie/cut {CUTOFF}
pair_modify mix geometric shift yes tail no
{coeffs}
neighbor {SKIN} bin
neigh_modify every 1 delay 0 check yes
fix stepper all nve
timestep {DT}
thermo {STEPS}
thermo_style custom step pe press
thermo_modify norm no
""")
    start = perf_counter()
    sim.command(f"run {STEPS} post no")
    return perf_counter() - start, sim.get_thermo("pe")


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 for both engines")
    with (
        TemporaryDirectory() as folder,
        lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim,
    ):
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        path = Path(folder) / "liquid.data"
        ids = np.arange(1, N + 1)
        with path.open("w") as out:
            print(f"Mie liquid\n\n{N} atoms\n2 atom types\n", file=out)
            for axis in "xyz":
                print(f"0 {SIDE} {axis}lo {axis}hi", file=out)
            print("\nMasses\n\n1 1\n2 1\n\nAtoms # atomic\n", file=out)
            np.savetxt(
                out,
                np.column_stack((ids, kind + 1, xyz)),
                fmt="%d %d %.17g %.17g %.17g",
            )
            print("\nVelocities\n", file=out)
            np.savetxt(
                out, np.column_stack((ids, velocity)), fmt="%d %.17g %.17g %.17g"
            )
        info = {
            "atoms": N,
            "density": 0.85,
            "steps": STEPS,
            "threads": 1,
            "lammps": sim.version(),
            "dt": DT,
            "skin": SKIN,
            "cutoff": CUTOFF,
            "load_before": os.getloadavg(),
        }
        times = []
        for trial in range(5):
            cpu = cpu_run()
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
