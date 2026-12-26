"""Print total LJ-unit TIP4P observables in tag order from LAMMPS."""

import json
import os
from pathlib import Path

from lammps import lammps
from pin_radial import observables

if __name__ == "__main__":
    os.chdir(Path(__file__).parent / "inputs" / "tip4p_cut")
    deck = Path("in.water").read_text()
    fields = ["shift", "d", "lj", "coul", "eps", "qo", "qh", "s12", "s13"]
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        for row in Path("cases").read_text().splitlines():
            case, *params = row.split()
            sim.commands_string(deck.format(**dict(zip(fields, params, strict=True))))
            record = {
                "lammps": version,
                "case": case,
                "evdwl": sim.get_thermo("evdwl"),
                "ecoul": sim.get_thermo("ecoul"),
                "values": observables(sim),
            }
            print(json.dumps(record, allow_nan=False))
