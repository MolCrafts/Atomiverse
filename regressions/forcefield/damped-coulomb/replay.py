"""Compare public Evaluate or MD with the 68 LAMMPS 20250722 single points."""

import argparse
import json
import os
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

XYZ = [
    (15, 4, 4),
    (0.125, 4.5, 4.375),
    (0.75, 5.625, 5.25),
    (1.25, 6.25, 6.125),
    (4, 3, 5),
    (8, 4, 4),
    (6, 4, 4),
    (1, 3, 6),
]
Q = np.array([0.75, -0.5, 0.5, -0.75, 0.625, -0.625, 0.25, -0.25])
BONDS = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 7)]
WEIGHTS = {
    "ordinary": (1, 1, 1),
    "s12": (0, 1, 1),
    "s13": (1, 0, 1),
    "s14": (1, 1, 0),
    "mixed": (0.25, 0.5, 0.75),
    "zero": (0, 0, 0),
    "custom": (0.25, 0.5, 0.75),
}


def cases():
    for name, weights in WEIGHTS.items():
        yield name, weights, XYZ, BONDS
    origin = (2, 4, 4)
    yield "isolated", (1, 1, 1), [origin], []
    for name, point in {
        "interior": (3.25, 4.5, 4.75),
        "inside": (8.984375, 4, 4),
        "boundary": (9, 4, 4),
        "outside": (9.015625, 4, 4),
    }.items():
        yield name, (1, 1, 1), [origin, point], []
        yield "bonded-" + name, (0, 1, 1), [origin, point], [(0, 1)]


def replay(pair, alpha, device="cpu", driver="evaluate"):
    for name, weights, xyz, bonds in cases():
        if driver == "md":
            sim = av.MD(device=device, units="lj")
            sim.enable_profiling("off")
            sim.set_integrator(av.VelocityVerlet(0.001))
            if device == "cuda":
                sim.set_pressure_series(
                    os.devnull, every=1, epsilon_ev=1.0, direction=0
                )
        else:
            sim = av.Evaluate(device=device, units="lj")
        sim.set_neighbor(av.NeighborList(7, 0.5))
        sim.set_evaluator(
            pair(alpha, 7, *weights, coulomb=0.5 if name == "custom" else None)
        )
        frame = molpy.Frame()
        frame.box = molpy.Box.cube(16)
        frame.meta["units_style"] = "lj"
        atoms = molpy.Block()
        for key, col in zip("xyz", zip(*xyz), strict=True):
            atoms.insert(key, np.array(col, dtype=float))
        atoms.insert("tag", np.arange(len(xyz), dtype=np.int32))
        atoms.insert("mass", np.ones(len(xyz)))
        atoms.insert("charge", Q[: len(xyz)].copy())
        frame["atoms"] = atoms
        if bonds:
            block = molpy.Block()
            for key, col in zip(("atomi", "atomj"), zip(*bonds), strict=True):
                block.insert(key, np.array(col, dtype=np.uint64))
            block.insert("type_id", np.zeros(len(bonds), dtype=np.uint64))
            frame["bonds"] = block
        for case in ("mixed", "edited") if name == "mixed" else (name,):
            if case == "edited":
                tags = np.asarray(frame["atoms"]["tag"])
                # Bond endpoints in molpy are rows. Restore the same tagged
                # bonds after the neighbor list has sorted the atoms.
                rows = np.argsort(tags).astype(np.uint64)
                for key, endpoints in zip(("atomi", "atomj"), zip(*bonds), strict=True):
                    frame["bonds"].insert(key, rows[list(endpoints)])
                frame["atoms"].insert("charge", np.where(tags >= 6, 0, Q[tags]))
            sim.run(frame, *((0,) if driver == "md" else ()))
            atoms = frame["atoms"]
            order = np.argsort(atoms["tag"])
            forces = np.column_stack([atoms[key] for key in ("fx", "fy", "fz")])
            yield (
                case,
                np.r_[
                    frame.meta["energy"], forces[order].ravel(), frame.meta["stress"]
                ],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--driver", choices=("evaluate", "md"), default="evaluate")
    args = parser.parse_args()
    pins = {}
    for line in Path(__file__).with_name("lammps.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["style"], row["alpha"], row["case"]
        if key in pins or row["version"] != 20250722:
            raise ValueError(key)
        pins[key] = np.array(row["values"])
    if len(pins) != 68:
        raise ValueError("Expected 68 pins")
    for style, pair in (("dsf", av.PairCoulDSF), ("wolf", av.PairCoulWolf)):
        for alpha in (0.32, 0):
            for case, values in replay(pair, alpha, args.device, args.driver):
                key = style, alpha, case
                ref = pins.pop(key)
                np.testing.assert_equal(values.shape, ref.shape)
                error = np.abs(values - ref)
                bound = np.where(ref == 0, 1e-12, 1e-8 * np.abs(ref))
                if not (
                    np.isfinite(values) & np.isfinite(ref) & (error <= bound)
                ).all():
                    raise AssertionError((key, values, ref))
                print(
                    json.dumps(
                        dict(
                            device=args.device,
                            driver=args.driver,
                            style=style,
                            alpha=alpha,
                            case=case,
                            values=values.tolist(),
                            version=20250722,
                            max_bound_fraction=float(max(error / bound)),
                        )
                    )
                )
    if pins:
        raise ValueError(pins.keys())


if __name__ == "__main__":
    main()
