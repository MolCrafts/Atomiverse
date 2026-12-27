"""Compare public Verlet startup and continuation with ID-ordered LAMMPS pins."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import MD, FixLineForce, FixPlaneForce
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

PINS = (
    Path(__file__).resolve().parents[3] / "regressions/md/force-projection/lammps.jsonl"
)
FIXES = {"lineforce": FixLineForce, "planeforce": FixPlaneForce}


def trajectory(start, end, direct, swap):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    types = np.array(start["types"], dtype=np.uint64)
    atoms.insert("tag", np.array(start["tags"], dtype=np.int32))
    atoms.insert("type_id", types)
    atoms.insert("mass", np.array(start["masses"])[types - 1])
    for d, axis in enumerate("xyz"):
        atoms.insert(axis, np.array(start["x"][d::3]))
        atoms.insert("v" + axis, np.array(start["v"][d::3]))
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="lj")
    sim.set_integrator(VelocityVerlet(start["dt"]))
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(LJCut(1, 1, 2.5, energy_shift=False))
    style = start["style"]
    if style:
        fix = FIXES[style]
        if swap:
            fix = FixPlaneForce if fix is FixLineForce else FixLineForce
        sim.set_evaluator(fix(*start["direction"], type_id=start["type_id"]))
    initial = None
    for pin in [end] if direct else [start, end]:
        step = pin["step"]
        sim.run(frame, step)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], pin["tags"])
        values = {"pe": frame.meta["energy"], "virial": list(frame.meta["stress"])}
        for key, prefix in (("x", ""), ("v", "v"), ("f", "f")):
            xyz = np.column_stack([atoms[prefix + d] for d in "xyz"])
            values[key] = xyz[order].ravel().tolist()
        errors = {}
        for key, value in values.items():
            ref = np.asarray(pin[key])
            np.testing.assert_allclose(
                value,
                ref,
                rtol=1e-8,
                atol=0,
                equal_nan=False,
                err_msg=f"{style}/{step}/{key}",
            )
            errors[key] = float(
                np.max(np.abs(value - ref) / np.where(ref == 0, 1, np.abs(ref)))
            )
        print(
            json.dumps(
                dict(
                    style=style,
                    step=step,
                    direct=direct,
                    direction=start["direction"],
                    type_id=start["type_id"],
                    lammps=pin["version"],
                    errors=errors,
                    **values,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        if step == 0:
            initial = np.reshape(values["f"], (-1, 3))
    return initial


def replay(swap=False):
    records = list(map(json.loads, PINS.read_text().splitlines()))
    if len(records) != 28 or any(p["version"] != 20250722 for p in records):
        raise ValueError(
            "Expected 26 checkpoints and two failures from LAMMPS 20250722"
        )
    for pin in records[-2:]:
        if f"Illegal fix {pin['style']} command" not in pin["error"]:
            raise ValueError(pin)
        try:
            FIXES[pin["style"]](*pin["direction"])
        except ValueError:
            continue
        raise AssertionError("accepted zero direction")
    initial = {}
    for start, end in zip(records[:-2:2], records[1:-2:2], strict=True):
        if [start["step"], end["step"]] != [0, 1] or start["units"] != "lj":
            raise ValueError("Expected steps zero and one in LJ units")
        force = trajectory(start, end, False, swap)
        trajectory(start, end, True, swap)
        style = start["style"]
        if style is None:
            control = force
            continue
        selection = start["type_id"]
        selected = (
            np.array(start["types"]) == selection
            if selection
            else np.ones(len(force), dtype=bool)
        )
        np.testing.assert_array_equal(force[~selected], control[~selected])
        key = (tuple(start["direction"]), selection)
        if style == "lineforce":
            initial[key] = force
        else:
            np.testing.assert_allclose(
                (initial.pop(key) + force)[selected],
                control[selected],
                rtol=1e-8,
                atol=0,
            )
    if initial:
        raise ValueError("Unpaired projections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swap", action="store_true")
    replay(**vars(parser.parse_args()))
