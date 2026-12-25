"""Print LAMMPS energies and tag-ordered force vectors as JSON lines."""

import json
from contextlib import chdir
from pathlib import Path

from lammps import lammps

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"


def decks():
    gaff = (INPUT / "gaff_fourier_cvff/in.torsion").read_text()
    yield "gaff_fourier_cvff", None, gaff.partition("write_dump")[0]

    template = (INPUT / "four_atom/in.four_atom").read_text()
    for z in (1, -1):
        for case, kind, style, coeff in (
            ("fourier", "dihedral", "fourier", "2 4 1 37 3 3 112"),
            ("charmm", "dihedral", "charmm", "1.5 3 37 0"),
            ("cvff_plus", "improper", "cvff", "5 1 3"),
            ("cvff_minus", "improper", "cvff", "5 -1 3"),
            # LAMMPS uses acos. The signed angle has sign -z on these branches.
            ("harmonic_25", "improper", "harmonic", f"10 {-z * 25}"),
            ("harmonic_minus25", "improper", "harmonic", f"10 {z * 25}"),
            ("harmonic_0", "improper", "harmonic", "10 0"),
        ):
            yield (
                case,
                z,
                template.format(
                    z=z,
                    three_z=3 * z,
                    minus_z=-z,
                    kind=kind,
                    style=style,
                    coeff=coeff,
                    types=1,
                    order="1 2 3 4",
                    extra="",
                ),
            )

    for z in (1, -1):
        for case, order, overlap in (
            ("harmonic_reverse", "4 3 2 1", False),
            ("harmonic_exchange", "4 2 3 1", False),
            ("harmonic_overlap", "1 2 3 4", True),
        ):
            yield (
                case,
                z,
                template.format(
                    z=z,
                    three_z=3 * z,
                    minus_z=-z,
                    kind="improper",
                    style="harmonic",
                    coeff=f"10 {z * 25 if case == 'harmonic_exchange' else -z * 25}",
                    types=2 if overlap else 1,
                    order=order,
                    extra=(
                        f"improper_coeff 2 4 {z * 25}\ncreate_bonds single/improper 2 4 2 3 1"
                        if overlap
                        else ""
                    ),
                ),
            )


if __name__ == "__main__":
    with (
        chdir(HERE.parents[1] / "tests/data/gaff_fourier_cvff"),
        lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim,
    ):
        assert sim.version() == 20250722
        for case, z, deck in decks():
            sim.command("clear")
            sim.commands_string(deck)
            forces = sim.gather_atoms("f", 1, 3)
            record = {
                "lammps_version": sim.version(),
                "case": case,
                "z": z,
                "energy": sim.get_thermo("pe"),
                "edihed": sim.get_thermo("edihed"),
                "eimp": sim.get_thermo("eimp"),
                "forces": [forces[i : i + 3] for i in range(0, len(forces), 3)],
            }
            print(json.dumps(record, allow_nan=False))
