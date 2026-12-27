"""Print ID-ordered LAMMPS checkpoints for independent Verlet trajectories."""

import json
from pathlib import Path

from lammps import lammps

DECK = (
    Path(__file__).parent / "inputs/force_projection/in.force_projection"
).read_text()
STYLES = ("lineforce", "planeforce")


def pins(sim, style, direction, type_id):
    group = "all" if type_id is None else "selected"
    projection = ""
    if style:
        vector = " ".join(map(str, direction))
        projection = f"fix project {group} {style} {vector}"
    sim.commands_string(DECK.format(projection=projection))
    for step in range(2):
        if step:
            sim.command("run 1 pre no post no")
        p = sim.extract_compute("p", 0, 1)
        yield {
            "version": sim.version(),
            "style": style,
            "direction": direction,
            "type_id": type_id,
            "units": "lj",
            "dt": sim.extract_global("dt"),
            "step": int(sim.get_thermo("step")),
            "tags": list(sim.gather_atoms("id", 0, 1)),
            "types": list(sim.gather_atoms("type", 0, 1)),
            "masses": [sim.extract_atom("mass")[i] for i in range(1, 4)],
            "pe": sim.get_thermo("pe"),
            "virial": [p[i] * sim.get_thermo("vol") for i in range(6)],
            **{key: list(sim.gather_atoms(key, 1, 3)) for key in "xvf"},
        }


if __name__ == "__main__":
    options = ["-log", "none", "-screen", "none"]
    with lammps(cmdargs=options) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        cases = [(None, None, None)]
        cases.extend(
            (style, direction, type_id)
            for type_id in (None, 1)
            for direction in ((2, -3, 5), (-4, 6, -10), (0, 1, 0))
            for style in STYLES
        )
        for case in cases:
            for record in pins(sim, *case):
                print(json.dumps(record, allow_nan=False))
    for style in STYLES:
        with lammps(cmdargs=options) as sim:
            try:
                sim.commands_string(
                    DECK.format(projection=f"fix project all {style} 0 0 0")
                )
            except Exception as exc:
                print(
                    json.dumps(
                        dict(
                            version=sim.version(),
                            style=style,
                            direction=[0, 0, 0],
                            error=str(exc),
                        )
                    )
                )
            else:
                raise RuntimeError(f"{style} accepted zero direction")
