"""Replay the LAMMPS dimer pins through local Evaluate and MD."""

import json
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


def dimer(driver, pin, delta):
    xyz = np.array([(pin["origin"], 4, 4), pin["end"]], dtype=float)
    frame = chain_frame(xyz, 12.0, np.array([0], dtype=np.uint64))
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(NeighborList(4.0, 0.3))
    sim.set_evaluator(FeneExpand([30], [1.5], [pin["epsilon"]], [1], [delta]))
    if driver is MD:
        sim.set_integrator(VelocityVerlet(1e-5))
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


def replay():
    pins = [json.loads(line) for line in PINS.read_text().splitlines()]
    for driver in (Evaluate, MD):
        for pin in pins:
            assert pin["lammps"] == 20250722
            try:
                actual = dimer(driver, pin, pin["delta"])
            except RuntimeError as exc:
                if "error" not in pin or "overstretched" not in str(exc):
                    raise
                continue
            ref = np.array(pin["values"])
            np.testing.assert_allclose(actual, ref, rtol=1e-8, atol=0, equal_nan=False)
            control = pin["case"] == "oblique" and pin["epsilon"] == 1
            if control:
                wrong = dimer(driver, pin, 0)
                assert not np.allclose(wrong, ref, rtol=1e-8, atol=0)
            print(
                json.dumps(
                    dict(
                        driver=driver.__name__,
                        case=pin["case"],
                        epsilon=pin["epsilon"],
                        lammps=pin["lammps"],
                        values=actual.tolist(),
                        rejected_zero_shift=control,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    replay()
