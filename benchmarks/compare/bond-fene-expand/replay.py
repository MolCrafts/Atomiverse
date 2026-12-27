"""Replay the LAMMPS bond pins through local Evaluate and MD."""

import argparse
import json
import os
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.barostat import BerendsenBarostat
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import FeneExpand

PINS = (
    Path(__file__).resolve().parents[3]
    / "regressions/forcefield/bond-fene-expand/pins.jsonl"
)


def chain_frame(xyz, edge, starts):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(edge)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(len(xyz), dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    for axis, coord in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, coord.copy())
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", starts)
    bonds.insert("atomj", starts + 1)
    bonds.insert("type_id", np.zeros(len(starts), dtype=np.uint64))
    frame["bonds"] = bonds
    return frame


def evaluate(driver, device, pin, control=False):
    if pin["case"] == "two-types":
        xyz = np.array([(11.5, 4, 4), (0.5, 4, 4), (1.5, 4.5, 4.25)], dtype=float)
        frame = chain_frame(xyz, 12.0, np.arange(2, dtype=np.uint64))
        frame["bonds"].insert("type_id", np.array([0, 1], dtype=np.uint64))
        bond = FeneExpand([30, 12], [1.5, 2], [1, 0.5], [1, 0.8], [2, -0.125])
    else:
        xyz = np.array([(pin["origin"], 4, 4), pin["end"]], dtype=float)
        frame = chain_frame(xyz, 12.0, np.array([0], dtype=np.uint64))
        delta = 0 if control else pin["delta"]
        bond = FeneExpand([30], [1.5], [pin["epsilon"]], [1], [delta])
    sim = driver(device=device, units="lj")
    sim.set_neighbor(NeighborList(4.0, 0.3))
    sim.set_evaluator(bond)
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        if device == "cuda":
            sim.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
        else:
            sim.set_barostat(BerendsenBarostat(0.0, 0.5, 1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return np.r_[
        frame.meta["energy"],
        forces[np.argsort(atoms["tag"])].ravel(),
        frame.meta["stress"],
    ]


def replay(device, capture):
    pins = [json.loads(line) for line in PINS.read_text().splitlines()]
    for driver in (Evaluate, MD):
        for pin in pins:
            assert pin["lammps"] == 20250722
            record = dict(
                device=device,
                driver=driver.__name__,
                case=pin["case"],
                epsilon=pin.get("epsilon"),
                lammps=pin["lammps"],
            )
            try:
                actual = evaluate(driver, device, pin)
            except RuntimeError as exc:
                record["error"] = str(exc)
                if not capture and (
                    "error" not in pin or "overstretched" not in str(exc)
                ):
                    raise
            else:
                record["values"] = actual.tolist()
                if pin["case"] == "oblique" and pin["epsilon"] == 1:
                    wrong = evaluate(driver, device, pin, control=True)
                    record["zero_shift"] = wrong.tolist()
                    if not capture:
                        assert not np.allclose(wrong, pin["values"], rtol=1e-8, atol=0)
                if not capture:
                    assert np.isfinite(actual).all()
                    np.testing.assert_allclose(actual, pin["values"], rtol=1e-8, atol=0)
                    if device == "cuda":
                        cpu = evaluate(driver, "cpu", pin)
                        np.testing.assert_allclose(actual, cpu, rtol=1e-9, atol=0)
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--capture", action="store_true", help="Emit records for offline checks"
    )
    args = parser.parse_args()
    replay(args.device, args.capture)
