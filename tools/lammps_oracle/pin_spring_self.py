"""Print LAMMPS metal spring/self observations in atom ID order."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/spring-self/in.spring-self").read_text()


def pins(sim):
    for case in ("xyz", "xy", "xz", "yz", "x", "y", "z", "tilt", "lj", "split"):
        lj = case == "lj"
        sim.commands_string(
            DECK.format(
                shape="prism 0 16 0 16 0 16 2 1 -1"
                if case == "tilt"
                else "block 0 16 0 16 0 16",
                interaction="pair_style lj/cut 3\npair_coeff * * 0.2 1"
                if lj
                else "pair_style zero 3\npair_coeff * *",
                group="all" if case == "split" else "selected",
                direction="xyz" if case in ("tilt", "lj", "split") else case,
            )
        )
        for stage in ("initial", "displaced", "first", "second"):
            if stage == "displaced":
                if case == "split":
                    shift = "3.99 0.5 -1"
                elif lj:
                    shift = "0.125 -0.25 0.5"
                else:
                    shift = "10 13 -6"
                sim.command(f"displace_atoms right move {shift} units box")
                sim.command("displace_atoms left move -3.99 -1 2 units box")
                sim.command("displace_atoms other move 0.125 0 0 units box")
                sim.command("run 0 post no")
            elif stage in ("first", "second"):
                if case != "split":
                    break
                sim.command("run 1 post no")
            yield {
                "version": sim.version(),
                "case": case,
                "stage": stage,
                "step": int(sim.get_thermo("step")),
                "units": "metal",
                "K": 2.5,
                "ftm2v": sim.extract_global("ftm2v"),
                "spring": sim.extract_fix("tether", 0, 0),
                "pe": sim.get_thermo("pe"),
                "force": list(sim.gather_atoms("f", 1, 3)),
                "x": list(sim.gather_atoms("x", 1, 3)),
                "v": list(sim.gather_atoms("v", 1, 3)),
                "image": list(sim.gather_atoms("image", 0, 3)),
            }


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        for record in pins(sim):
            print(json.dumps(record, allow_nan=False))
