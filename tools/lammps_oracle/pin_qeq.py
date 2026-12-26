"""Print raw metal-unit QEq records by atom ID with LAMMPS 22 Jul 2025."""

import json
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from lammps import lammps

INPUT = (
    Path(__file__).resolve().parents[1]
    / "metalwalls_oracle"
    / "inputs"
    / "lammps"
    / "qeq-fluctuating-charge"
)


def record(sim):
    pressure = sim.extract_compute("pv", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return {
        "version": sim.version(),
        "K": sim.extract_global("qqrd2e"),
        "step": int(sim.get_thermo("step")),
        "nbuild": int(sim.get_thermo("nbuild")),
        "x": list(sim.gather_atoms("x", 1, 3)),
        "q": list(sim.gather_atoms("q", 1, 1)),
        "objective": sim.extract_compute("objective", 0, 0),
        "ecoul": sim.get_thermo("ecoul"),
        "epair": sim.get_thermo("epair"),
        "f": list(sim.gather_atoms("f", 1, 3)),
        "virial": [pressure[i] * scale for i in range(6)],
    }


if __name__ == "__main__":
    deck = (INPUT / "in.qeq_point").read_text().split("thermo_style")[0]
    deck = deck.replace("param.qeq", f'"{INPUT / "param.qeq"}"')
    with (
        TemporaryDirectory() as tmp,
        chdir(tmp),
        lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim,
    ):
        if sim.version() != 20250722 or not sim.has_style("fix", "qeq/point"):
            raise RuntimeError("Need LAMMPS 20250722 with QEQ")
        sim.commands_string(
            deck
            + """
variable half atom 0.5*q*(5.343*(type==1)+8.741*(type==2)+4.528*(type==3))
compute objective all reduce sum v_half
compute pv all pressure NULL pair
thermo 1
thermo_style custom step nbuild ecoul epair c_objective c_pv[*]
run 0
"""
        )
        print(json.dumps(record(sim), allow_nan=False))
        sim.commands_string("""
group moving id 3
velocity moving set 300000 -200000 100000 units box
fix integrate all nve
timestep 1e-7
neigh_modify every 2 delay 0 check no
run 1 post no
""")
        print(json.dumps(record(sim), allow_nan=False))
        sim.command("run 1 pre no")
        print(json.dumps(record(sim), allow_nan=False))
