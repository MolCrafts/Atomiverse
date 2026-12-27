"""Print completed LAMMPS RATTLE states, in atom ID order."""

import json
from pathlib import Path

from lammps import lammps
from inputs.rattle.state import CASES, state

DECK = (Path(__file__).parent / "inputs/rattle/in.rattle").read_text()


def replay(sim, case, mode, chunks):
    commands = []
    for i, (kind, x, y, z, vx, vy, vz) in enumerate(state(case), 1):
        commands.extend(
            [
                f"create_atoms {kind} single {x % 12} {y} {z}",
                f"set atom {i} image {int(x // 12)} 0 0",
                f"set atom {i} vx {vx} vy {vy} vz {vz}",
            ]
        )
    _, _, trimer, rigid = CASES[case]
    extra = "create_bonds single/bond 1 1 4" if trimer else ""
    if rigid:
        extra += "\ncreate_bonds single/angle 1 2 1 4"
    sim.commands_string(
        DECK.format(
            atoms="\n".join(commands), extra=extra, angle="a 1" if rigid else ""
        )
    )
    step = 0
    for n in chunks:
        if n:
            sim.command(f"run {n} pre no post no")
        step += n
        assert sim.get_thermo("step") == step
        record = dict(
            version=sim.version(),
            case=case,
            mode=mode,
            step=step,
            box=sim.extract_box()[:2],
        )
        for key, dtype, count in [
            ("id", 0, 1),
            ("image", 0, 3),
            ("x", 1, 3),
            ("v", 1, 3),
        ]:
            record[key] = list(sim.gather_atoms(key, dtype, count))
        if sim.extract_setting("world_rank") == 0:
            print(json.dumps(record, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 2:
            raise RuntimeError("requires two-rank LAMMPS 22 July 2025")
        for name in CASES:
            if name == "startup":
                replay(sim, name, "samples", [0])
            else:
                replay(sim, name, "samples", [0] + [1] * 100)
                replay(sim, name, "whole", [100])
                replay(sim, name, "split", [17, 23, 60])
