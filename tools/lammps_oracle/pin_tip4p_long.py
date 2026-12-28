"""Print LAMMPS 22 July 2025 implicit TIP4P split snapshots."""

import json
import os
from pathlib import Path

from lammps import lammps


def snapshot(m, s13, eps, compute):
    from contextlib import closing

    with closing(lammps(cmdargs=["-screen", "none", "-log", "none"])) as sim:
        if sim.version() != 20250722:
            raise RuntimeError("Requires LAMMPS 20250722")
        sim.commands_string(
            Path("in.water")
            .read_text()
            .format(
                m=m,
                compute=compute,
                s12=0,
                s13=s13,
                shift=0,
                qo=-1.04,
                qh=0.52,
                d=0.15,
                lj=5,
                coul=6,
                eps=eps,
            )
        )
        row = {
            "version": sim.version(),
            "mesh": m,
            "s13": s13,
            "epsilon": eps,
            "compute": compute,
        }
        for key in ("pe", "evdwl", "ecoul", "elong"):
            row[key] = sim.get_thermo(key)
        for key in ("pv", "pp", "pk"):
            pressure = sim.extract_compute(key, 0, 1)
            row[key] = [pressure[i] * sim.get_thermo("vol") for i in range(6)]
        row["forces"] = list(sim.gather_atoms("f", 1, 3))
        return row


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent / "inputs/tip4p_long")
    for mesh in (15, 16, 32):
        for weight, epsilon in ((0, 0.155), (0.4, 0)):
            for enabled in ("yes", "no"):
                print(json.dumps(snapshot(mesh, weight, epsilon, enabled)), flush=True)
