"""Single-rank, double FFT LAMMPS PPPM records in LJ units."""

import json
import re
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

DECK = (Path(__file__).parent / "inputs/pppm/in.pppm").read_text()
SITES = [
    (0, 0.125, 0.193),
    (0.5, 0.357, 0.223),
    (0.223, 0.719, 0.517),
    (0.793, 0.811, 0.932),
]
MESHES = {"odd": [15, 25, 27], "even": [16, 20, 24], "auto": [0] * 3}


def cases():
    for p, skew, charged in product(range(3, 8), range(2), range(2)):
        xy, xz, yz = (2.1, -1.7, 1.3) if skew else (0, 0, 0)
        cell = [12, xy, xz, 0, 13, yz, 0, 0, 14]
        atoms = [
            [12 * x + xy * y + xz * z, 13 * y + yz * z, 14 * z, q]
            for (x, y, z), q in zip(
                SITES, [1, -0.75, 0.625, -0.5 if charged else -0.875]
            )
        ]
        modes = dict(MESHES)
        if p == 5 and not charged:
            modes.update(
                smooth=[20, 21, 22],
                fixed=[0] * 3,
                ordinary=[0] * 3,
                boundary=[5] * 3,
                effective=[6] * 3,
            )
        for mode, mesh in modes.items():
            yield {
                "name": f"p{p}-{skew}-{charged}-{mode}",
                "cell": cell,
                "atoms": atoms,
                "order": p,
                "mesh": mesh,
                "alpha": 0 if mode in ("auto", "ordinary") else 0.62,
                "cutoff": 5.5 if mode == "ordinary" else 3.4,
                "accuracy": 1e-4,
            }


def pin(case):
    from lammps import lammps

    x, xy, xz, _, y, yz, _, _, z = case["cell"]
    bounds = f"0 {x} 0 {y} 0 {z}"
    region = (
        f"prism {bounds} {xy} {xz} {yz}" if any((xy, xz, yz)) else f"block {bounds}"
    )
    atoms = "\n".join(
        f"create_atoms 1 single {a} {b} {c} units box remap yes\n"
        f"set atom {i} charge {q}"
        for i, (a, b, c, q) in enumerate(case["atoms"], 1)
    )
    options = f"gewald {case['alpha']}" if case["alpha"] else ""
    if any(case["mesh"]):
        options += " mesh " + " ".join(map(str, case["mesh"]))
    with TemporaryDirectory() as directory:
        log = Path(directory) / "log"
        dump = Path(directory) / "forces"
        sim = lammps(cmdargs=["-screen", "none", "-log", str(log)])
        try:
            if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
                raise RuntimeError("Requires LAMMPS 20250722 on one rank")
            sim.commands_string(
                DECK.format(
                    dump=dump,
                    region=region,
                    options=options,
                    **(case | {"atoms": atoms}),
                )
            )
            rows = dump.read_text().split("ITEM: ATOMS id fx fy fz\n")[1].splitlines()
            forces = []
            for i, row in enumerate(rows, 1):
                tag, *xyz = row.split()
                if int(tag) != i or len(xyz) != 3:
                    raise RuntimeError(row)
                forces.extend(map(float, xyz))
            if len(rows) != len(case["atoms"]):
                raise RuntimeError("Incomplete force dump")
            values = {
                key: sim.get_thermo(key) for key in ("vol", "pe", "ecoul", "elong")
            }
            pressure = sim.extract_compute("pv", 0, 1)
            scale = values["vol"] / sim.extract_global("nktv2p")
            virial = [pressure[i] * scale for i in range(6)]
        finally:
            sim.close()
        output = log.read_text()
        thermo = re.search(r"Step\s+Volume[^\n]+\n\s*0\s+[^\n]+", output)[0]
        setup = output.split("PPPM initialization ...")[1].split("Neighbor list info")[
            0
        ]
    grid = list(map(int, re.search(r"grid = (\d+) (\d+) (\d+)", setup).groups()))
    if (
        "double precision" not in setup
        or int(re.search(r"stencil order = (\d+)", setup)[1]) != case["order"]
    ):
        raise RuntimeError(setup)
    if not case["name"].endswith("ordinary") and values["ecoul"] != 0:
        raise RuntimeError(case["name"])
    return dict(
        version=20250722,
        **case,
        **values,
        grid=grid,
        setup=setup.strip(),
        thermo=thermo.strip(),
        forces=forces,
        virial=virial,
    )


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(pin(case), allow_nan=False))
