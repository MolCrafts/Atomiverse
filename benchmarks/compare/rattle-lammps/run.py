"""Alternate public CPU and single-rank LAMMPS RATTLE on the LINCS trimer lattice."""

import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import atomiverse
import numpy as np
from lammps import lammps

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "regressions/dynamics/rattle")
)
from replay import read, trajectory


def lattice():
    side = 36
    spacing = np.cbrt(1 / 0.8)
    i = np.arange(side**3)
    data = np.column_stack(
        (
            np.full(len(i), 2),
            (0.5 + i % side) * spacing,
            (0.5 + i // side % side) * spacing + 0.25 * (i % 3 == 1),
            (0.5 + i // side**2) * spacing,
            np.full(len(i), 0.21),
            np.full(len(i), 0.28),
            0.12 + 0.5 * (i % 3 - 1),
        )
    )
    left = i[i % 3 != 2]
    return (
        data,
        side * spacing,
        np.column_stack((left, left + 1)),
        np.hypot(spacing, 0.25),
    )


def write_data(file, data, length, bonds):
    file.write(
        f"LJ trimers\n\n{len(data)} atoms\n{len(bonds)} bonds\n1 atom types\n1 bond types\n"
    )
    for d in "xyz":
        file.write(f"0 {length} {d}lo {d}hi\n")
    file.write("\nMasses\n\n1 1\n\nAtoms # bond\n\n")
    for i, (_, x, y, z, *_) in enumerate(data):
        file.write(f"{i + 1} {i // 3 + 1} 1 {x} {y} {z}\n")
    file.write("\nVelocities\n\n")
    for i, (*_, vx, vy, vz) in enumerate(data, 1):
        file.write(f"{i} {vx} {vy} {vz}\n")
    file.write("\nBonds\n\n")
    for k, (i, j) in enumerate(bonds, 1):
        file.write(f"{k} 1 {i + 1} {j + 1}\n")
    file.flush()


def compare(sim, file, threads):
    data, length, bonds, target = lattice()
    write_data(file, data, length, bonds)
    settings = dict(
        cpu=atomiverse.__version__,
        lammps=sim.version(),
        threads=threads,
        atoms=len(data),
        steps=100,
        warmup=3,
        dt=0.001,
        tolerance=1e-12,
        max_iter=500,
        iterations="neither Python API reports per-step sweeps",
    )
    print(json.dumps(dict(**settings, load_before=os.getloadavg())), flush=True)
    times = []
    for run in range(5):
        md, frame = trajectory(data, length, bonds, target)
        md.run(frame, 3)
        sim.commands_string(f"""clear
units lj
atom_style bond
read_data {file.name}
bond_style harmonic
bond_coeff 1 0 {target}
special_bonds lj 0 1 1
pair_style lj/cut 2.5
pair_coeff * * 1 1
pair_modify shift yes
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
timestep 0.001
fix integrate all nve
fix constraint all rattle 1e-12 500 0 b 1
run 3 post no""")
        ids, x, v = read(frame)
        np.testing.assert_array_equal(ids, np.arange(1, len(data) + 1))
        for key, actual in (("x", x), ("v", v)):
            ref = np.array(sim.gather_atoms(key, 1, 3)).reshape(-1, 3)
            np.testing.assert_allclose(actual, ref, rtol=1e-8, atol=0)
        start = perf_counter()
        md.run(frame, 100)
        cpu = perf_counter() - start
        start = perf_counter()
        sim.command("run 100 pre no post no")
        oracle = perf_counter() - start
        assert sim.get_thermo("step") == 103
        times.append((cpu, oracle))
        print(
            json.dumps(dict(**settings, run=run, t_s=cpu, t_oracle_s=oracle)),
            flush=True,
        )
    cpu, oracle = np.min(times, axis=0)
    print(
        json.dumps(
            dict(**settings, t_s=cpu, t_oracle_s=oracle, load_after=os.getloadavg())
        ),
        flush=True,
    )


if __name__ == "__main__":
    threads = int(os.environ["OMP_NUM_THREADS"])
    args = ["-log", "none", "-screen", "none"]
    if threads > 1:
        args.extend(["-sf", "omp", "-pk", "omp", str(threads)])
    with (
        lammps(cmdargs=args) as sim,
        NamedTemporaryFile(mode="w") as file,
    ):
        if (
            sim.version() != 20250722
            or sim.extract_setting("world_size") != 1
            or threads < 1
        ):
            raise RuntimeError(
                "requires LAMMPS 22 July 2025, one rank and positive OMP_NUM_THREADS"
            )
        compare(sim, file, threads)
