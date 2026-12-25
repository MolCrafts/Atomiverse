"""Print uninterrupted single-rank SLLOD trajectories from LAMMPS."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/sllod/in.flip").read_text()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--deferred", action="store_true", help="enable displacement checks"
    )
    mode.add_argument(
        "--adjacent", action="store_true", help="pin only the step-3 crossing"
    )
    args = parser.parse_args()
    for shifted in (True,) if args.deferred else (False, True):
        for name, xy, dt, rate, length, x, y in [
            ("forward", 4.955, 0.002, 1, 1, 8.55, 8.998),
            ("reverse", -4.955, 0.002, -1, 3, -1.36, 8.998),
            ("tie", 5 - 18 / 512, 1 / 512, 1, 3, 8.55, 8.998),
            ("coincident", 4.955, 0.002, 1, 1, 8.55, 8.996),
            ("adjacent", 4.955, 0.002, 1, 1, 8.55, 8.997),
        ]:
            if not args.deferred and (name == "adjacent") != args.adjacent:
                continue
            with TemporaryDirectory() as tmp:
                screen, dump = Path(tmp) / "screen", Path(tmp) / "atoms"
                with lammps(cmdargs=["-log", "none", "-screen", str(screen)]) as sim:
                    assert sim.version() == 20250722
                    chain = " ".join(f"f_bath[{i + 1}]" for i in range(2 * length))
                    sim.commands_string(
                        DECK.format(
                            check="yes" if args.deferred else "no",
                            xy=xy,
                            x=x,
                            y=y,
                            dt=dt,
                            rate=rate,
                            length=length,
                            vx1=0.17 + rate * y,
                            vx2=-0.21 + rate * 0.95,
                            vx3=0.32 + rate * 1.27,
                            chain=chain,
                            dump=dump,
                            shift="yes" if shifted else "no",
                        )
                    )
                rows = screen.read_text().splitlines()
                start = (
                    next(
                        i
                        for i, row in enumerate(rows)
                        if row.strip().startswith("Step ")
                    )
                    + 1
                )
                blocks = dump.read_text().split("ITEM: TIMESTEP\n")[1:]
                assert len(blocks) == 8
                for step, block in enumerate(blocks):
                    fields = rows[start + step].split()
                    assert int(fields[0]) == int(block.splitlines()[0]) == step
                    atoms = [
                        list(map(float, line.split()))
                        for line in block.splitlines()[-3:]
                    ]
                    print(
                        json.dumps(
                            {
                                "case": name,
                                "shift": shifted,
                                "step": step,
                                "version": version("lammps"),
                                "thermo": list(map(float, fields[1:])),
                                "atoms": atoms,
                            },
                            allow_nan=False,
                        )
                    )
