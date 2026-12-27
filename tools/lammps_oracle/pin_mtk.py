"""Print single-rank FixNH trajectories in atom ID order, one sample per line."""

import json
from itertools import product
from pathlib import Path

from lammps import LMP_SIZE_VECTOR, LMP_STYLE_GLOBAL, LMP_TYPE_VECTOR, lammps

DECK = (Path(__file__).parent / "inputs/mtk/in.lj").read_text()
THERMO = "step temp pe ke etotal econserve vol pxx pyy pzz pxy pxz pyz".split()


def sample(sim):
    size = sim.extract_fix("nh", LMP_STYLE_GLOBAL, LMP_SIZE_VECTOR)
    return dict(
        version=sim.version(),
        bounds=sim.extract_box()[:2],
        ids=list(sim.gather_atoms("id", 0, 1)),
        nh=[
            sim.extract_fix("nh", LMP_STYLE_GLOBAL, LMP_TYPE_VECTOR, i)
            for i in range(size)
        ],
        **{key: sim.get_thermo(key) for key in THERMO},
        **{key: list(sim.gather_atoms(key, 1, 3)) for key in "xvf"},
    )


if __name__ == "__main__":
    sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
    assert sim.version() == 20250722
    for axes, mt, mp in product(("iso", "xz"), (1, 3), (1, 3)):
        pressure = " ".join(
            f"{axis} 0.005 0.005 0.1" for axis in (["iso"] if axes == "iso" else axes)
        )
        deck = DECK.format(pressure=pressure, mt=mt, mp=mp)
        sim.commands_string("clear\n" + deck)
        for step in range(21):
            sim.command("run 1 pre no post no" if step else "run 0 post no")
            row = sample(sim)
            assert row["step"] == step
            print(json.dumps(dict(axes=axes, mt=mt, mp=mp, **row), allow_nan=False))
        sim.commands_string("clear\n" + deck + "run 20 post no")
        assert sample(sim) == row
    sim.close()
