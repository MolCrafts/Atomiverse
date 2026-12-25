"""Public soft-pair coupling sweeps. See REFERENCE.md for the record layout."""

import argparse
import json
import os

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import CoulSoft, LJSoft


def dimers(units, charges, copies, separation=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    n = 2 * copies
    tags = np.arange(n, dtype=np.int32)
    atoms.insert("tag", tags)
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    atoms.insert("atomic_number", np.full(n, 6, dtype=np.uint64))
    atoms.insert("charge", np.tile(np.asarray(charges, dtype=float), copies))
    delta = (0.75, 0.5, 0.25) if separation is None else (separation, 0, 0)
    for axis, key in enumerate("xyz"):
        origin = 1.0 + 4 * (tags // 2 // 3**axis % 3) if copies > 1 else 4.0
        if axis == 0 and separation == 3:
            origin = 0.0
        atoms.insert(key, origin + (tags % 2) * delta[axis])
        atoms.insert("v" + key, np.zeros(n))
    frame["atoms"] = atoms
    return frame


def sweep(driver, device, power, charge_label, charges):
    ions = charge_label != "1"
    units = "metal" if ions else "lj"
    style = "coul-soft" if ions else "lj-soft"
    pair = CoulSoft(3, 1, p=power) if ions else LJSoft(1, 1, 3, p=power)
    sim = driver(device=device, units=units)
    sim.set_neighbor(NeighborList(3, 0.3))
    sim.set_evaluator(pair)
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.enable_profiling("off")
        if device == "cuda":
            # MD tallies virials on demand. Read the tensor from the Frame.
            sim.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)

    def sample(frame, suffix):
        if driver is MD:
            sim.run(frame, 0)
        else:
            sim.run(frame)
        atoms = frame["atoms"]
        rows = np.argsort(atoms["tag"])
        forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
        key = f"{style}/{charge_label}/p{power}/{pair.lambda_:g}{suffix}"
        values = [
            float(frame.meta["energy"]),
            *forces[rows].ravel().tolist(),
            *frame.meta["stress"],
            pair.dU_dlambda(),
        ]
        print(json.dumps({key: values}, allow_nan=False))

    for copies in (1, 17):
        frame = dimers(units, charges, copies)
        for coupling in (0, 0.25, 0.5, 0.75, 1):
            pair.lambda_ = coupling
            sample(frame, "" if copies == 1 else "/x17")
    if power == 1:
        pair.lambda_ = 0.5
        sample(dimers(units, charges, 1, 3.0), "/cut")
        sample(dimers(units, charges, 1, 3.125), "/out")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("driver", choices=("evaluate", "md"))
    args = parser.parse_args()
    for p in (1, 2):
        for label, q in (
            ("1", (0, 0)),
            ("1*(-1)", (1, -1)),
            ("0.75*(-0.5)", (0.75, -0.5)),
            ("0*(-0.5)", (0, -0.5)),
        ):
            sweep(MD if args.driver == "md" else Evaluate, args.device, p, label, q)
