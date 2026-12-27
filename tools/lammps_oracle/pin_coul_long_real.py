"""LAMMPS 22 Jul 2025 bulk CoulLong split. Run with the LEPTON package."""

import json
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

N = 36
BOX = N / 0.8 ** (1 / 3)
DIELECTRIC = 12.5663706 / (4 * math.pi)
DECK = Path(__file__).parent / "inputs/coul_long_real/in.lattice"
CASES = ("native", "reciprocal", "real", "analytic", "matched")


def lattice():
    sites = np.indices((N, N, N)).reshape(3, -1).T
    jitter = np.random.default_rng(42).uniform(-0.04, 0.04, sites.shape)
    return (sites + 0.5 + jitter) * BOX / N, np.where(sites.sum(1) % 2, 1.0, -1.0)


def configure(sim, case):
    if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
        raise RuntimeError("Requires LAMMPS 20250722 on one rank")
    xyz, q = lattice()
    sim.commands_string(DECK.read_text().format(box=BOX))
    sim.create_atoms(len(q), None, np.where(q > 0, 1, 2).tolist(), xyz.ravel().tolist())
    sim.commands_string(
        "set type 1 charge 1\nset type 2 charge -1\nvelocity all set 0 0 0"
    )
    if sim.get_natoms() != len(q) or q.sum() != 0:
        raise RuntimeError("Incomplete or non-neutral lattice")
    np.testing.assert_array_equal(sim.gather_atoms("q", 1, 1)[:], q)
    np.testing.assert_array_equal(sim.gather_atoms("x", 1, 3)[:], xyz.ravel())

    if case in ("native", "reciprocal"):
        cutoff = 2.5 if case == "native" else 0.5
        sim.commands_string(
            f"pair_style coul/long {cutoff}\npair_coeff * *\npair_modify table 0"
        )
    else:
        if case == "real":
            sim.command("pair_style lepton 2.5")
            style = ""
        else:
            sim.commands_string(
                "pair_style hybrid/overlay lepton 2.5 coul/long 0.5\npair_coeff * * coul/long"
            )
            style = "lepton "
        for pair, sign in (("1 1", ""), ("1 2", "-"), ("2 2", "")):
            sim.command(f'pair_coeff {pair} {style}"{sign}erfc(r)/r"')
    if case == "matched":
        sim.command(f"dielectric {DIELECTRIC:.17g}")
    if case != "real":
        sim.commands_string(
            "kspace_style pppm 1e-4\nkspace_modify order 5 mesh 80 80 80 gewald 1 diff ik"
        )
    sim.commands_string("""fix int all nve
compute p all pressure NULL virial
compute pr all pressure NULL pair
compute pk all pressure NULL kspace
thermo_style custom step evdwl ecoul elong pe c_p[*] c_pr[*] c_pk[*]
thermo_modify norm no format float %.17g""")


def pin(case):
    from lammps import lammps
    from pin_screened_walk import gather

    with TemporaryDirectory() as directory:
        log = Path(directory) / "log"
        with lammps(cmdargs=["-screen", "none", "-log", str(log)]) as sim:
            configure(sim, case)
            sim.command("run 0 post no")
            row = gather(sim)
            for key in ("pr", "pk"):
                tensor = sim.extract_compute(key, 0, 1)
                row[key] = [tensor[i] * sim.get_thermo("vol") for i in range(6)]
            row.update(
                seed=42,
                density=0.8,
                jitter=0.04,
                skin=0.3,
                cutoff=0.5 if case == "reciprocal" else 2.5,
                case=case,
                version=sim.version(),
                n=N**3,
                box=BOX,
                dielectric=DIELECTRIC if case == "matched" else 1,
            )
        if case != "real":
            setup = (
                log.read_text()
                .split("PPPM initialization ...")[1]
                .split("Neighbor list info")[0]
            )
            if not all(
                re.search(pattern, setup)
                for pattern in (
                    r"grid = 80 80 80\b",
                    r"stencil order = 5\b",
                    r"G vector .* = 1\s",
                    "double precision",
                )
            ):
                raise RuntimeError(setup)
            row.update(mesh=[80] * 3, order=5, alpha=1, diff="ik")
    return row


if __name__ == "__main__":
    for case in CASES:
        row = pin(case)
        if "--full" not in sys.argv:
            force = row.pop("force")
            row["force_first_last"] = force[:3] + force[-3:]
        print(json.dumps(row, allow_nan=False), flush=True)
