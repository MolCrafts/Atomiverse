"""Print single-rank LAMMPS fix deform references in tag order."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/deform/in.uniaxial").read_text()

if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        for mode in ("erate", "trate"):
            for axis, tilts in zip("xyz", (("xy", "xz"), ("yz",), ())):
                for rate, distance in [(-1, 2.555), (1, 1.6)]:
                    delta = [0.25, 0.32]
                    delta.insert("xyz".index(axis), distance)
                    second = [a + b for a, b in zip((3, 4, 5), delta)]
                    # Engineering shear rates use the transverse edge as denominator.
                    controls = " ".join(
                        f"{tilt} {mode} {rate if mode == 'trate' else rate * fraction}"
                        for tilt, fraction in zip(tilts, (0.1, 0.05))
                    )
                    sim.commands_string(
                        DECK.format(
                            second=" ".join(map(str, second)),
                            axis=axis,
                            mode=mode,
                            rate=rate,
                            tilts=controls,
                        )
                    )
                    lo, hi, xy, yz, xz, *_ = sim.extract_box()
                    x, y, z = (b - a for a, b in zip(lo, hi))
                    pressure = sim.extract_compute("pv", 0, 1)
                    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
                    print(
                        json.dumps(
                            {
                                "version": version,
                                "mode": mode,
                                "axis": axis,
                                "rate": rate,
                                "second": second,
                                "lo": lo,
                                "cell": [[x, xy, xz], [0, y, yz], [0, 0, z]],
                                "ids": list(sim.gather_atoms("id", 0, 1)),
                                "positions": list(sim.gather_atoms("x", 1, 3)),
                                "energy": sim.get_thermo("pe"),
                                "forces": list(sim.gather_atoms("f", 1, 3)),
                                "virial": [pressure[i] * scale for i in range(6)],
                            },
                            allow_nan=False,
                        )
                    )
