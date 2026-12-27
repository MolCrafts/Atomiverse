"""Print single-rank LAMMPS Tersoff pins in metal units."""

import hashlib
import json
from pathlib import Path

import lammps
from pin_radial import observables

INPUT = Path(__file__).parent / "inputs" / "tersoff"
POTENTIALS = Path(lammps.__file__).parent / "share" / "lammps" / "potentials"


def pins(sim):
    deck = (INPUT / "in.tersoff").read_text()
    rows = iter((INPUT / "cases").read_text().splitlines())
    for header in rows:
        case, file, names, shift, x, y, z, xy, xz, yz, n = header.split()
        mapping = names.split(",")
        potential = (INPUT if file == "custom" else POTENTIALS) / f"{file}.tersoff"
        atoms = []
        for _ in range(int(n)):
            kind, *xyz = next(rows).split()
            atoms.append(f"create_atoms {kind} single {' '.join(xyz)}")
        commands = deck.format(
            x=x,
            y=y,
            z=z,
            xy=xy,
            xz=xz,
            yz=yz,
            types=len(mapping),
            atoms="\n".join(atoms),
            option=f" shift {shift}" if float(shift) else "",
            potential=potential.name,
            mapping=" ".join(mapping),
        )
        sim.commands_string(commands.replace(potential.name, str(potential)))
        yield {
            "version": sim.version(),
            "case": case,
            "mapping": mapping,
            "shift": float(shift),
            "input_sha256": hashlib.sha256(commands.encode()).hexdigest(),
            "potential": potential.name,
            "potential_sha256": hashlib.sha256(potential.read_bytes()).hexdigest(),
            "values": observables(sim),
        }


if __name__ == "__main__":
    with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722
        for record in pins(sim):
            print(json.dumps(record, allow_nan=False))
