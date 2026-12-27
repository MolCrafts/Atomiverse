"""Replay the mie/cut archive through both public drivers."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate, MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import MieCut


def evaluate(case, driver, device="cpu"):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    data = np.asarray(case["atoms"], dtype=float)
    count = len(data)
    atoms.insert("tag", np.arange(1, count + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(count))
    atoms.insert("type_id", data[:, 0].astype(np.uint64))
    atoms.insert("atomic_number", np.full(count, 6, dtype=np.uint64))
    for axis, values in zip("xyz", data[:, 1:].T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms

    if "bonds" in case:
        bonds = molpy.Block()
        indices = np.asarray(case["bonds"], dtype=np.uint64)
        bonds.insert("atomi", indices[:, 0].copy())
        bonds.insert("atomj", indices[:, 1].copy())
        bonds.insert("type_id", np.zeros(len(indices), dtype=np.uint64))
        frame["bonds"] = bonds

    rows = case["coeffs"]
    if isinstance(rows[0], list):
        params = {(i, j): values for i, j, *values in rows}
        pair = MieCut(
            params,
            case["cutoff"],
            case["mix"],
            case["shift"],
            special=case.get("special", (1, 1, 1)),
        )
    else:
        pair = MieCut(*rows, case["cutoff"], shift=case["shift"])
    sim = driver(device=device, units="lj")
    sim.set_evaluator(pair)
    sim.set_neighbor(NeighborList(pair.cutoff, 0.3))
    if driver is MD:
        sim.enable_profiling("off")
        if device == "cuda":
            sim.set_thermo(1, keywords=["step", "pe", "press"])
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], np.arange(1, count + 1))
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return np.array(
        [frame.meta["energy"], *forces[order].ravel(), *frame.meta["stress"]]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    pins = (
        Path(__file__).resolve().parents[3]
        / "regressions/forcefield/mie-cut/lammps.jsonl"
    )
    for line in pins.read_text().splitlines():
        case = json.loads(line)
        ref = np.asarray(case["values"])
        bounds = np.where(ref == 0, 1e-12, 1e-8 * abs(ref))
        if case["case"] in (
            "cut",
            "outside",
            "cross-cut",
            "chain-excluded",
            "chain-excluded-shift",
        ):
            np.testing.assert_array_equal(ref, 0)
            bounds.fill(0)
        for driver in (MD, Evaluate):
            cpu = evaluate(case, driver)
            result = evaluate(case, driver, "cuda") if args.cuda else cpu
            error = abs(result - ref)
            print(
                json.dumps(
                    dict(
                        case=case["case"],
                        driver=driver.__name__,
                        lammps=case["version"],
                        device="cuda" if args.cuda else "cpu",
                        cpu=cpu.tolist(),
                        values=result.tolist(),
                        max_relative=max(
                            error[ref != 0] / abs(ref[ref != 0]), default=0
                        ),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
            np.testing.assert_allclose(result, cpu, rtol=1e-9, atol=0)
            np.testing.assert_array_less(error, np.nextafter(bounds, np.inf))
