"""Replay LAMMPS viscous checkpoints through public MD in tag order."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import MD, FixViscous
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

PINS = Path(__file__).resolve().parents[3] / "regressions/md/viscous/lammps.jsonl"


def replay(wrong_scale=False):
    records = list(map(json.loads, PINS.read_text().splitlines()))
    if [(p["case"], p["step"]) for p in records] != [
        (case, step) for case in ("drag", "lj-drag", "lj-control") for step in range(5)
    ]:
        raise ValueError("Expected steps 0 through 4 for each viscous case")
    for pin in records:
        case, step = pin["case"], pin["step"]
        if pin["version"] != 20250722 or pin["units"] != "lj":
            raise ValueError("Expected LAMMPS 20250722 checkpoints in LJ units")
        if step == 0:
            frame = molpy.Frame()
            frame.meta["units_style"] = "lj"
            frame.box = molpy.Box.cube(12)
            atoms = molpy.Block()
            types = np.array(pin["types"], dtype=np.uint64)
            tags = np.arange(1, len(types) + 1, dtype=np.int32)
            atoms.insert("tag", tags)
            atoms.insert("type_id", types)
            atoms.insert("mass", np.array(pin["masses"])[types - 1])
            for d, axis in enumerate("xyz"):
                atoms.insert(axis, np.array(pin["x"][d::3]))
                atoms.insert("v" + axis, np.array(pin["v"][d::3]))
            frame["atoms"] = atoms
            sim = MD(device="cpu", units="lj")
            sim.set_integrator(VelocityVerlet(pin["dt"]))
            sim.set_neighbor(NeighborList(2.5, 0.3))
            if case.startswith("lj"):
                sim.set_evaluator(LJCut(1, 1, 2.5, energy_shift=False))
            if pin["gamma"] is not None:
                scales = {int(k): v for k, v in pin["scales"].items()}
                if wrong_scale:
                    scales[2] = 2
                sim.set_evaluator(FixViscous(pin["gamma"], scales))
        sim.run(frame, int(step > 0))
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], tags)
        values = {"pe": frame.meta["energy"], "virial": list(frame.meta["stress"])}
        for key, prefix in (("x", ""), ("v", "v"), ("f", "f")):
            xyz = np.column_stack([atoms[prefix + d] for d in "xyz"])
            values[key] = xyz[order].ravel().tolist()
        for key, value in values.items():
            np.testing.assert_allclose(
                value,
                pin[key],
                rtol=1e-8,
                atol=0,
                equal_nan=False,
                err_msg=f"{case}/{step}/{key}",
            )
        print(json.dumps(dict(case=case, step=step, lammps=pin["version"], **values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrong-scale", action="store_true")
    replay(**vars(parser.parse_args()))
