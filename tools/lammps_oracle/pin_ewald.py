"""Print single-rank 3D Ewald pins. All tensors retain LAMMPS conventions."""

import json
import re
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/ewald/in.ewald").read_text()


def pin(skew, charged, active, k, bits=16, axis=None, strain=0):
    lengths = [12.0, 13.0, 14.0] if skew else [12.0] * 3
    xy, xz, yz = (1.5, -1, 0.75) if skew else (0, 0, 0)
    sites = [[1, 2, 3], [4, 3, 4], [8, 8, 5], [3, 9, 10]]
    if axis is not None:
        lengths[axis] *= 1 + strain
        for site in sites:
            site[axis] *= 1 + strain
    x, y, z = lengths
    bounds = f"0 {x} 0 {y} 0 {z}"
    region = f"prism {bounds} {xy} {xz} {yz}" if skew else f"block {bounds}"
    q = [1, -0.75, 0.625, -0.5 if charged else -0.875]
    atoms = "\n".join(
        f"create_atoms 1 single {a} {b} {c} units box\nset atom {i} charge {charge}"
        for i, ((a, b, c), charge) in enumerate(zip(sites, q), 1)
    )
    alpha, cutoff = (0.52, 4) if active else (0.68, 2.5)
    with TemporaryDirectory() as directory:
        log = Path(directory) / "log"
        sim = lammps(cmdargs=["-screen", "none", "-log", str(log)])
        try:
            version = sim.version()
            if version != 20250722 or sim.extract_setting("world_size") != 1:
                raise RuntimeError("Requires LAMMPS 20250722 on one rank")
            sim.commands_string(
                DECK.format(
                    region=region,
                    atoms=atoms,
                    cutoff=cutoff,
                    alpha=alpha,
                    k=k,
                    bits=bits,
                )
            )
            values = {
                key: sim.get_thermo(key) for key in ("vol", "pe", "ecoul", "elong")
            }
            scale = values["vol"] / sim.extract_global("nktv2p")
            for key in ("total", "realpart", "reciprocal"):
                pressure = sim.extract_compute(key, 0, 1)
                values[key] = [pressure[i] * scale for i in range(6)]
            values["forces"] = list(sim.gather_atoms("f", 1, 3))
        finally:
            sim.close()
        setup = (
            log.read_text()
            .split("Ewald initialization ...")[1]
            .split("Neighbor list info")[0]
        )
        modes = re.search(r"vectors:.*?=\s*(\d+)", setup, re.I)
        if not modes:
            raise ValueError(setup)
    return dict(
        version=version,
        cell=[[x, xy, xz], [0, y, yz], [0, 0, z]],
        sites=sites,
        q=q,
        alpha=alpha,
        cutoff=cutoff,
        k=k,
        bits=bits,
        axis=axis,
        strain=strain,
        modes=int(modes[1]),
        **values,
    )


if __name__ == "__main__":
    for skew, charged, active in product((False, True), repeat=3):
        for k in (19, 22):
            print(json.dumps(pin(skew, charged, active, k), allow_nan=False))
        if active:
            for bits in (0, 12):
                print(json.dumps(pin(skew, charged, active, 22, bits), allow_nan=False))
    for axis, strain in product(range(3), (-1e-4, -5e-5, 5e-5, 1e-4)):
        print(
            json.dumps(
                pin(False, True, False, 22, axis=axis, strain=strain), allow_nan=False
            )
        )
