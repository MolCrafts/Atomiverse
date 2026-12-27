"""Print single-rank LAMMPS fixed-wall results in metal units."""

import json
from pathlib import Path

from lammps import lammps
from pin_steele import cases

DECK = (Path(__file__).parent / "inputs/wall-lj/in.wall").read_text()


def pin(style, name, faces, xyz, coefficients="0.010338 3.6 12"):
    atoms = "\n".join(f"create_atoms 1 single {x} {y} {z} units box" for x, y, z in xyz)
    walls = " ".join(f"{face} {plane} {coefficients}" for face, plane in faces)
    run = "fix step all nve\ntimestep 0.001\nrun 1" if name == "md" else "run 0"
    sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        record = {
            "version": version,
            "style": style,
            "case": name,
            "walls": walls,
            "xyz": xyz,
        }
        invalid = name.split("/")[-1] in ("on", "behind")
        try:
            sim.commands_string(
                DECK.format(run=run, atoms=atoms, style=style, walls=walls)
            )
        except Exception as exc:
            diagnostic = "Particle on or inside fix wall surface"
            if not invalid or diagnostic not in str(exc):
                raise
            record.update(error=diagnostic)
        else:
            if invalid:
                raise RuntimeError(f"Expected contact failure for {name}")
            volume = sim.get_thermo("vol")
            tensor = sim.extract_compute("tensor", 0, 1)
            pressure = [tensor[i] for i in range(6)]
            if name == "md":
                record.update(
                    ftm2v=sim.extract_global("ftm2v"),
                    position=list(sim.gather_atoms("x", 1, 3)),
                    velocity=list(sim.gather_atoms("v", 1, 3)),
                )
            record.update(
                pe=sim.get_thermo("pe"),
                forces=list(sim.gather_atoms("f", 1, 3)),
                reaction=[
                    sim.extract_fix("surface", 0, 1, i) for i in range(len(faces))
                ],
                volume=volume,
                pressure=pressure,
                virial=[p * volume / 1.6021765e6 for p in pressure],
            )
        print(json.dumps(record, allow_nan=False))
    finally:
        sim.close()


if __name__ == "__main__":
    for style in ("lj93", "lj126"):
        for name, face, plane, xyz in cases():
            pin(style, name, [(face, plane)], xyz)
        pin(style, "corner", [("xlo", 4), ("zhi", 28)], [[7, 8, 23], [9, 7, 25]])
        pin(style, "md", [("zlo", 4)], [[10, 10, 7]])
