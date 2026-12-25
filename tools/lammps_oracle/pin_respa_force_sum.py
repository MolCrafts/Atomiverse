"""Pin double-precision totals across two LAMMPS rRESPA levels."""

import json

from lammps import lammps

from pin_small_force_resolution import INPUT, measure

if __name__ == "__main__":
    deck = (INPUT / "small_force_resolution/in.respa").read_text()
    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use one rank of LAMMPS 20250722")
        for name, k, x, r0, vx, steps in [
            ("control", 1e6, 5, 0.5, 0, 0),
            ("positive", 1.5e6, 5, 0.5, 0, 0),
            ("negative", 1.5e6, 3, 0.5, 0, 0),
            ("cancel", 1.5e6, 5, 1.5, 0, 0),
            ("before", 1e6, 5, 0.5, 50, 2),
            ("cross", 1e6, 5, 0.5, 50, 3),
        ]:
            sim.command("clear")
            for key, value in dict(k=k, x=x, r0=r0, vx=vx).items():
                sim.command(f"variable {key} equal {value}")
            sim.commands_string(deck)
            record = measure(sim, name, "metal", 3, steps)
            record.update(k=k, x=x, r0=r0, vx=vx, steps=steps)
            print(json.dumps(record, allow_nan=False))
