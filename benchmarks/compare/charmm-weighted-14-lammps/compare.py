"""Alternate the weighted chain benchmark with LAMMPS stable_22Jul2025."""

import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from lammps import lammps

SIDE = 36
N = SIDE**3
SPACING = math.cbrt(1 / 0.8)


def write_chains(path):
    with path.open("w") as out:
        print(f"Chains\n\n{N} atoms\n{N * 3 // 4} bonds\n{N // 2} dihedrals", file=out)
        print("1 atom types\n1 bond types\n2 dihedral types\n", file=out)
        for axis in "xyz":
            print(0, SIDE * SPACING, axis + "lo", axis + "hi", file=out)
        print("\nAtoms # full\n", file=out)
        for i in range(N):
            x = 0.25 + i % SIDE * SPACING
            y = 0.25 + i // SIDE % SIDE * SPACING + 0.12 * (i % 2)
            z = 0.25 + i // SIDE**2 * SPACING + 0.08 * (i % 4 == 3)
            print(i + 1, i // 4 + 1, 1, 0.25 if i % 2 else -0.25, x, y, z, file=out)
        print("\nBonds\n", file=out)
        for i in range(N // 4):
            for j in range(3):
                print(3 * i + j + 1, 1, 4 * i + j + 1, 4 * i + j + 2, file=out)
        print("\nDihedrals\n", file=out)
        for i in range(N // 4):
            for kind in (1, 2):
                print(2 * i + kind, kind, *range(4 * i + 1, 4 * i + 5), file=out)


def compare(binary, work):
    data = work / "chain.data"
    write_chains(data)
    print(json.dumps({"load_before": os.getloadavg()}), flush=True)
    for trial in range(5):
        subprocess.run(
            [
                binary,
                "run",
                "--case",
                "md.charmm-cpu",
                "--variant",
                "liquid",
                "--size",
                str(SIDE),
                "--steps",
                "20",
                "--repeats",
                "1",
                "--warmup",
                "1",
                "--threads",
                "8",
                "--json",
                work / "result.json",
                *(["--artifacts", work] if trial == 0 else []),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        (result,) = json.loads((work / "result.json").read_text())
        with lammps(
            cmdargs=["-log", "none", "-screen", "none", "-sf", "omp", "-pk", "omp", "8"]
        ) as sim:
            setup = f"""units lj
atom_style full
special_bonds charmm
read_data "{data}"
mass * 1
bond_style harmonic
bond_coeff 1 30 {SPACING}
dihedral_style hybrid charmm fourier
dihedral_coeff 1 charmm 0 3 0 1
dihedral_coeff 2 fourier 1 0.1 3 {math.degrees(0.2)}
pair_style lj/charmm/coul/charmm 2.999999 3
pair_coeff 1 1 1 1 0.5 1
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 4
fix int all nve
timestep 0.00001
thermo 1
thermo_style custom step pe pxx pyy pzz pxy pxz pyz
thermo_modify norm no
run 0"""
            sim.commands_string(setup)
            if (
                sim.version() != 20250722
                or sim.extract_setting("nthreads") != 8
                or result["host"]["omp_threads"] != 8
            ):
                raise RuntimeError("Expected LAMMPS 20250722 and eight threads")
            if trial == 0:
                forces = sim.gather_atoms("f", 1, 3)
                with (
                    work / "md.charmm-cpu--liquid.initial.rank0.csv"
                ).open() as stream:
                    energy = float(stream.readline().split()[-1])
                    rows = {int(r["id"]): r for r in csv.DictReader(stream)}
                if rows.keys() != set(range(N)) or not math.isclose(
                    energy, sim.get_thermo("pe"), rel_tol=1e-8
                ):
                    raise ValueError("Initial tags or energy differ")
                worst = 0
                for i, row in rows.items():
                    for k, key in enumerate(("fx", "fy", "fz")):
                        ref = forces[3 * i + k]
                        value = float(row[key])
                        if not math.isclose(
                            value, ref, rel_tol=1e-8, abs_tol=0 if ref else 1e-12
                        ):
                            raise ValueError((i, key, value, ref))
                        worst = max(worst, abs(value - ref))
                print(
                    json.dumps(
                        {
                            "version": sim.version(),
                            "initial_pe": energy,
                            "max_force_error": worst,
                        }
                    ),
                    flush=True,
                )
                # Untimed replay. pair/local visits ordinary pairs within
                # the outer cutoff, with the same special exclusions.
                sim.commands_string("""compute distances all pair/local dist
compute farthest all reduce max c_distances inputs local
thermo_style custom step c_farthest
run 0""")
                farthest = sim.extract_compute("farthest", 0, 0)
                for _ in range(40):
                    sim.command("run 1 pre no post no")
                    farthest = max(farthest, sim.extract_compute("farthest", 0, 0))
                if not farthest < 2.999999:
                    raise ValueError(f"Ordinary pair entered switch at {farthest}")
                print(
                    json.dumps({"version": sim.version(), "max_distance": farthest}),
                    flush=True,
                )
                sim.command("clear")
                sim.commands_string(setup)
            sim.command("run 20")
            start = time.perf_counter()
            sim.command("run 20 pre no post no")
            elapsed = time.perf_counter() - start
            pe = sim.get_thermo("pe")
            if not math.isclose(
                result["metrics"]["potential"]["value"], pe, rel_tol=1e-8
            ):
                raise ValueError("Final potential energies differ")
            print(
                json.dumps(
                    {
                        "version": sim.version(),
                        "atoms": N,
                        "threads": 8,
                        "steps": 20,
                        "pe": pe,
                        "t_s": result["samples"][0]["seconds"],
                        "t_oracle_s": elapsed,
                    }
                ),
                flush=True,
            )
    print(json.dumps({"load_after": os.getloadavg()}), flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        compare(sys.argv[1], Path(directory))
