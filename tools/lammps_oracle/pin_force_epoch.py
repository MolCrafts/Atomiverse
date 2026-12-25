"""Pin switched constant forces across single-step Verlet runs in LJ units."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/force-epoch/in.force_epoch").read_text()


def record(sim, case):
    pressure = sim.extract_compute("pv", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return {
        "version": sim.version(),
        "case": case,
        "step": int(sim.get_thermo("step")),
        "tags": list(sim.gather_atoms("id", 0, 1)),
        "x": list(sim.gather_atoms("x", 1, 3)),
        "image": list(sim.gather_atoms("image", 0, 3)),
        "v": list(sim.gather_atoms("v", 1, 3)),
        "force": list(sim.gather_atoms("f", 1, 3)),
        "bias": sim.extract_fix("bias", 0, 0),
        "pe": sim.get_thermo("pe"),
        "virial": [pressure[i] * scale for i in range(6)],
    }


def pins(sim):
    for style in ("addforce", "efield"):
        sim.commands_string(DECK)
        for phase in ("A", "B", "repeat", "return", "type"):
            if phase == "type" and style == "efield":
                break
            if phase != "repeat":
                if phase != "A":
                    sim.command("unfix bias")
                group = "second" if phase == "type" else "first"
                if style == "efield":
                    group = "all"
                vector = "-1 -2 3" if phase == "B" else "1 2 3"
                sim.commands_string(f"""
fix bias {group} {style} {vector}
fix_modify bias energy yes virial no
thermo_style custom step pe f_bias vol c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
thermo_modify norm no
run 0 post no
""")
                yield record(sim, f"{style}/{phase}/setup")
            sim.command("run 1 pre no post no")
            yield record(sim, f"{style}/{phase}")


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722
        for row in pins(sim):
            print(json.dumps(row, allow_nan=False))
