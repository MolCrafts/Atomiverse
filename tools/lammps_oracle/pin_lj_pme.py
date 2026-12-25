"""Pin the dispersion-only PPPM split with LAMMPS 22 Jul 2025."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/lj_pme/in.lj_pme").read_text()
PARTS = ("total", "real", "reciprocal")
SITES = [
    [1, 0.34, 2.1, 3.4],
    [2, 1.5, 2.6, 3.1],
    [2, 2.7, 2.4, 3.8],
    [1, 3.7, 3.2, 4.1],
    [2, 12.83, 2.4, 3.9],
    [1, 4.4, 4.1, 3.3],
]


# Geometry only, captured from the public MD replay after each deformation.
LIVE = [
    (
        [14.014, 15.0, 16.0],
        [
            [1, 0.3403396354051085, 2.1000000730505843, 3.400000121184233],
            [2, 1.5014999946676455, 2.6000000008816624, 3.100000002658438],
            [2, 2.702700015761369, 2.40000001662623, 3.799999995134246],
            [1, 3.7037003778598, 3.2000004863651013, 4.099999567195374],
            [2, 12.842830375137885, 2.3999999280596453, 3.8999998765093364],
            [1, 4.4043996011681905, 4.099999495016776, 3.3000004373183724],
        ],
    ),
    (
        [14.028, 15.0, 16.0],
        [
            [1, 0.3406785450381731, 2.1000002912987097, 3.400000483238629],
            [2, 1.5029999787377928, 2.6000000035168864, 3.100000010595573],
            [2, 2.705400062980321, 2.4000000663787553, 3.799999980573733],
            [1, 3.7074015121366672, 3.2000019448881205, 4.099998269296767],
            [2, 12.855661497012061, 2.3999997131264665, 3.8999995075692486],
            [1, 4.408798404094986, 4.099997980791061, 3.3000017487260487],
        ],
    ),
]


def cases():
    for step, (box, atoms) in enumerate(LIVE, 1):
        yield {
            "name": f"live-{step}",
            "mix": "geometric",
            "mesh": [24, 20, 30],
            "order": 6,
            "alpha": 0.67,
            "cutoff": 5.0,
            "box": box,
            "atoms": atoms,
        }
    yield {
        "name": "seven",
        "mix": "arithmetic",
        "mesh": [30, 30, 30],
        "order": 5,
        "alpha": 0.67,
        "cutoff": 5.0,
        "box": [14, 15, 16],
        "atoms": [[i, *site[1:]] for i, site in enumerate(SITES, 1)]
        + [[7, 5.5, 4.6, 2.8]],
    }
    for mix in ("geometric", "arithmetic", "explicit"):
        for n, mesh in enumerate(([15, 25, 27], [24, 20, 30])):
            yield {
                "name": f"{mix}-{n}",
                "mix": mix,
                "mesh": mesh,
                "order": 5 + n,
                "alpha": 0.67,
                "cutoff": 5.0,
                "box": [14, 15, 16],
                "atoms": SITES,
            }
    for cutoff, grid, alpha in [
        (5, 40, 0.72),
        (6.9, 40, 0.72),
        (6.9, 64, 0.72),
        (6.9, 64, 0.84),
        (6.9, 96, 0.72),
        (6.9, 96, 0.84),
    ]:
        yield {
            "name": f"refine-{cutoff}-{grid}-{alpha}",
            "mix": "geometric",
            "mesh": [grid] * 3,
            "order": 7,
            "alpha": alpha,
            "cutoff": cutoff,
            "box": [14, 15, 16],
            "atoms": SITES,
        }


def pin(case):
    explicit = case["mix"] == "explicit"
    sites = "\n".join(
        f"create_atoms {t} single {x} {y} {z} units box remap yes"
        for t, x, y, z in case["atoms"]
    )
    extra = ""
    if case["name"] == "seven":
        extra = "\n".join(
            f"pair_coeff {i} {i} {i / 5} {1 + i / 100}" for i in range(3, 8)
        )
    deck = DECK.format(
        ntypes=7 if extra else 2,
        x=case["box"][0],
        y=case["box"][1],
        z=case["box"][2],
        sites=sites,
        mixing="arithmetic" if explicit else case["mix"],
        cross="pair_coeff 1 2 1.6 1.05" if explicit else extra,
        rule="none eigtol 0" if explicit else "pair",
        grid=" ".join(map(str, case["mesh"])),
        pressures=" ".join(f"c_{p}[{i}]" for p in PARTS for i in range(1, 7)),
        **case,
    )
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "log"
        sim = lammps(cmdargs=["-screen", "none", "-log", str(log)])
        try:
            if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
                raise RuntimeError("Requires LAMMPS 20250722 on one rank")
            sim.commands_string(deck)
            data = {key: sim.get_thermo(key) for key in ("pe", "evdwl", "elong")}
            scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
            for part in PARTS:
                pressure = sim.extract_compute(part, 0, 1)
                data[part + "_virial"] = [pressure[i] * scale for i in range(6)]
            for part, command in zip(
                PARTS,
                (
                    "",
                    "kspace_modify compute no",
                    "kspace_modify compute yes\npair_modify compute no",
                ),
            ):
                if command:
                    sim.commands_string(command + "\nrun 0")
                data[part + "_forces"] = list(sim.gather_atoms("f", 1, 3))
        finally:
            sim.close()
        output = log.read_text()
    setup = re.search(r"Dispersion G vector.*?precision [^\n]+", output, re.DOTALL)[0]
    if (
        "double precision" not in setup
        or float(setup.split("=")[1].split()[0]) != case["alpha"]
        or list(map(int, re.search(r"grid = (\d+) (\d+) (\d+)", setup).groups()))
        != case["mesh"]
        or int(re.search(r"stencil order = (\d+)", setup)[1]) != case["order"]
    ):
        raise RuntimeError(setup)
    return dict(version=20250722, setup=setup, **case, **data)


if __name__ == "__main__":
    for case in cases():
        print(json.dumps(pin(case), allow_nan=False))
