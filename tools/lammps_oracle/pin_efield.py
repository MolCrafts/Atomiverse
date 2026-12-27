"""Print tag-ordered single-rank LAMMPS fix efield records."""

import argparse
import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/efield/in.efield").read_text()
AC = """compute pos all property/atom xu yu zu
variable wave equal cos(2*PI*step*dt/{period}+{phase})
variable ex equal {x}*v_wave
variable ey equal {y}*v_wave
variable ez equal {z}*v_wave
variable phi atom -(v_ex*c_pos[1]+v_ey*c_pos[2]+v_ez*c_pos[3])
fix field all efield v_ex v_ey v_ez potential v_phi"""


def snapshot(sim, case):
    pressure = sim.extract_compute("pv", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return {
        "version": sim.version(),
        "case": case,
        "field": sim.extract_fix("field", 0, 0),
        "pe": sim.get_thermo("pe"),
        "force": list(sim.gather_atoms("f", 1, 3)),
        "position": list(sim.gather_atoms("x", 1, 3)),
        "image": list(sim.gather_atoms("image", 0, 3)),
        "virial": [pressure[i] * scale for i in range(6)],
    }


def continuation(sim):
    initial = dict(x=0.1, y=-0.05, z=0.2, period=0.008, phase=0.37, dt=0.001)
    edits = dict(x=-0.15, y=0.12, z=-0.07, period=0.013, phase=-0.21, dt=0.002)
    deck = DECK.format(
        units="metal",
        box="block 0 16 0 18 0 20",
        integrator="fix integrate all nve",
        field=AC.format(**initial),
    )

    def capture(name, mode, schedule):
        step = int(sim.get_thermo("step"))
        return dict(
            snapshot(sim, f"{name}/{step}"),
            observation=mode,
            step=step,
            schedule=schedule,
            velocity=list(sim.gather_atoms("v", 1, 3)),
        )

    sim.commands_string(deck)
    sim.command("run 4 pre no post no")
    yield capture("unchanged", "continuous", initial)
    for name in [*edits, "combined", "unchanged"]:
        schedule = initial.copy()
        if name == "combined":
            schedule.update(edits)
        elif name in edits:
            schedule[name] = edits[name]
        for mode in ("split", "direct"):
            sim.commands_string(deck)
            sim.command("run 3 pre no post no")
            if schedule["dt"] != initial["dt"]:
                sim.command(f"timestep {schedule['dt']}")
            for line in AC.format(**schedule).splitlines():
                if " equal " in line:
                    sim.command(line)
            if mode == "split":
                sim.command("run 0 pre yes post no")
                yield capture(name, "boundary", schedule)
                sim.command("run 1 pre no post no")
            else:
                sim.command("run 1 pre yes post no")
            yield capture(name, mode, schedule)


def pins(sim):
    for name in ("ac", "reverse", "limit", "change", "static", "tilt", "real", "static-real"):
        field = "fix field all efield 0.1 -0.05 0.2"
        if name not in ("static", "tilt", "static-real"):
            x, y, z = (-0.1, 0.05, -0.2) if name == "reverse" else (0.1, -0.05, 0.2)
            field = AC.format(
                period=0.001 if name == "limit" else 0.008,
                phase=0 if name == "limit" else 0.37,
                x=x,
                y=y,
                z=z,
            )
        sim.commands_string(
            DECK.format(
                units="real" if name.endswith("real") else "metal",
                box="prism 0 16 0 18 0 20 1 -0.875 0.5"
                if name == "tilt"
                else "block 0 16 0 18 0 20",
                integrator="" if name == "change" else "fix integrate all nve",
                field=field,
            )
        )
        assert sim.get_natoms() == 3
        previous = 0
        steps = (0, 1, 1, 2) if name == "change" else (0, 1, 2, 4, 8, 17)
        for step in steps:
            label = name
            if step == previous == 1:
                sim.commands_string("timestep 0.002\nrun 0 post no")
                label = "updated"
            elif step:
                sim.command(f"run {step - previous} pre no post no")
            previous = step
            yield snapshot(sim, f"{label}/{step}")
            if name == "tilt" or (step == 2 and name != "ac"):
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuation", action="store_true")
    records = continuation if parser.parse_args().continuation else pins
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        for record in records(sim):
            print(json.dumps(record, allow_nan=False))
