"""Pin the obtuse angle, GAFF torsions and near-planar CVFF controls with serial LAMMPS."""

import json
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from lammps import lammps

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
GAFF = HERE.parents[1] / "tests/data/gaff_fourier_cvff"


def decks():
    yield (
        "cosine-obtuse",
        "metal",
        3,
        (INPUT / "small_force_resolution/in.cosine").read_text(),
    )
    deck = (
        (INPUT / "gaff_fourier_cvff/in.torsion")
        .read_text()
        .partition("thermo_style")[0]
    )
    data = (GAFF / "system.data").read_text()
    Path("torsion.ff").write_text((GAFF / "torsion.ff").read_text())
    head, tuples = data.split("\nDihedrals\n")
    proper, improper = (
        part.strip().splitlines() for part in tuples.split("\nImpropers\n")
    )
    for name, ds, ids in [
        ("fourier-56", proper[55:56], []),
        ("fourier-57", proper[56:57], []),
        ("cvff-8", [], improper[7:8]),
        ("fourier", proper, []),
        ("cvff", [], improper),
        ("gaff_fourier_cvff", proper, improper),
    ]:
        text = head.replace("65 dihedrals", f"{len(ds)} dihedrals").replace(
            "9 impropers", f"{len(ids)} impropers"
        )
        for section, rows in (("Dihedrals", ds), ("Impropers", ids)):
            if rows:
                text += f"\n{section}\n\n" + "\n".join(rows) + "\n"
        Path("system.data").write_text(text)
        yield name, "real", 37, deck

    controls = INPUT / "small_force_resolution"
    for name, natoms in (("cvff-plane", 4), ("cvff-chains", 15)):
        for suffix in (".data", ".ff"):
            Path(name + suffix).symlink_to(controls / (name + suffix))
        yield name, "real", natoms, (controls / f"in.{name}").read_text()


def measure(sim, name, units, natoms, steps):
    """Read extensive observables in increasing LAMMPS atom ID order."""
    sim.command("compute pv all pressure NULL virial")
    sim.command(
        "thermo_style custom step pe edihed eimp vol "
        + " ".join(f"c_pv[{i}]" for i in range(1, 7))
    )
    sim.command("thermo_modify norm no")
    sim.command(f"run {steps} post no")
    tags = list(sim.gather_atoms("id", 0, 1))
    if tags != list(range(1, natoms + 1)):
        raise RuntimeError("Expected consecutive atom IDs")
    forces = sim.gather_atoms("f", 1, 3)
    pressure = sim.extract_compute("pv", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return {
        "id": name,
        "version": sim.version(),
        "units": units,
        "tags": tags,
        "energy": sim.get_thermo("pe"),
        "edihed": sim.get_thermo("edihed"),
        "eimp": sim.get_thermo("eimp"),
        "forces": [forces[i : i + 3] for i in range(0, len(forces), 3)],
        "virial": [pressure[i] * scale for i in range(6)],
    }


if __name__ == "__main__":
    with (
        TemporaryDirectory() as tmp,
        chdir(tmp),
        lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim,
    ):
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use one rank of LAMMPS 20250722")
        for name, units, natoms, deck in decks():
            sim.command("clear")
            sim.commands_string(deck)
            record = measure(sim, name, units, natoms, 0)
            print(json.dumps(record, allow_nan=False))
