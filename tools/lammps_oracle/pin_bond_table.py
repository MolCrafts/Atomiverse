"""Print LAMMPS linear bond table observations, one fresh instance per case."""

import json
from importlib.metadata import version
from pathlib import Path

from lammps import lammps
from pin_charmm_public_proof import fields
from pin_radial import observables

ROOT = Path(__file__).resolve().parent / "inputs/bond-table"
DECK = (ROOT / "in.single").read_text()
TABLE = ROOT / "bonds.table"


def pin(name, xyz, sections=("UNIFORM",), points=5, error=None):
    bonds = [(i, i, i + 1) for i in range(1, len(xyz))]
    commands = [f'bond_coeff {i} "{TABLE}" {key}' for i, key in enumerate(sections, 1)]
    commands.extend(f"create_bonds single/bond {fields(b)}" for b in bonds)
    deck = DECK.format(
        side=20,
        ntypes=1,
        nbonds=len(sections),
        points=points,
        atoms="\n".join(f"create_atoms 1 single {fields(p)}" for p in xyz),
        interaction="\n".join(commands),
    )
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        case = {
            "id": name,
            "version": sim.version(),
            "package": version("lammps"),
            "positions": xyz,
            "bonds": bonds,
            "points": points,
            "sections": sections,
            "units": "metal",
            "side": 20,
            "tags": list(range(1, len(xyz) + 1)),
        }
        try:
            sim.commands_string(deck)
        except Exception as exc:
            if not error:
                raise
            case.update(
                error=error,
                message=str(exc).splitlines()[0].replace(str(TABLE), TABLE.name),
            )
        else:
            if error:
                raise RuntimeError(f"{name} accepted")
            energy, *values = observables(sim)
            case.update(
                energy=energy,
                ebond=sim.get_thermo("ebond"),
                forces=[values[i : i + 3] for i in range(0, 3 * len(xyz), 3)],
                virial=values[-6:],
            )
        print(json.dumps(case, allow_nan=False), flush=True)


if __name__ == "__main__":
    for name, r in {
        "lo": 1,
        "hi": 3,
        "knot": 1.5,
        "fraction": 1.75,
        "below": 0.875,
        "above": 3.125,
        "short": 0.375,
        "long": 3.625,
    }.items():
        pin(
            name,
            [(4, 4, 4), (4 + r, 4, 4)],
            error="range" if name in ("short", "long") else None,
        )
    for section in ("IRREGULAR", "INFERRED"):
        pin(section, [(4, 4, 4), (5.25, 4.5, 4.25)], (section,), 8)
    pin(
        "mixed",
        [(0.25, 4, 4), (19, 4.5, 3.75), (17, 4, 5)],
        ("UNIFORM", "IRREGULAR"),
        8,
    )
    for section in ("MALFORMED", "MISSING", "REVERSED"):
        pin(section, [(4, 4, 4), (6, 4, 4)], (section,), error="input")
