"""Replay tag-ordered metal-unit LAMMPS spring/self pins through MD."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import FixSpringSelf, MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

PINS = Path(__file__).resolve().parents[3] / "regressions/md/spring-self/lammps.jsonl"


def driver(case, k, device):
    sim = MD(device=device, units="metal")
    sim.set_integrator(VelocityVerlet(0.001))
    # Force a rebuild on each crossing, as in the LAMMPS deck.
    if device == "cpu" or case == "lj":
        sim.set_neighbor(NeighborList(3, 0.01))
    if case == "lj":
        sim.set_evaluator(LJCut(0.2, 1, 3, energy_shift=False))
    direction = "xyz" if case in ("tilt", "lj", "split") else case
    spring = FixSpringSelf(k, direction, None if case == "split" else 1, device=device)
    sim.set_evaluator(spring)
    return sim, spring


def replay(device, reference=None):
    observations = []
    for line in PINS.read_text().splitlines():
        pin = json.loads(line)
        case, stage = pin["case"], pin["stage"]
        assert pin["version"] == 20250722 and pin["units"] == "metal"
        assert pin["ftm2v"] == 1 / 1.0364269e-4
        if stage == "initial":
            sim, spring = driver(case, pin["K"], device)
            frame = molpy.Frame()
            frame.meta["units_style"] = "metal"
            frame.box = (
                molpy.Box(molpy.core.Cell.matrix([[16, 2, 1], [0, 16, -1], [0, 0, 16]]))
                if case == "tilt"
                else molpy.Box.cube(16)
            )
        if stage in ("initial", "displaced"):
            atoms = molpy.Block()
            atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
            # Match ftm2v/m in Verlet. Atomiverse uses SI definitions
            # (core/physical_units.h), LAMMPS a rounded metal mvv2e.
            ftm2v = 1.602176634e-19 / ((1e-3 / 6.02214076e23) * (1e-10 / 1e-12) ** 2)
            atoms.insert("mass", np.full(3, 40.0 * ftm2v / pin["ftm2v"]))
            atoms.insert("type_id", np.array([1, 2, 1], dtype=np.uint64))
            for d, axis in enumerate("xyz"):
                atoms.insert(axis, np.array(pin["x"][d::3]))
                atoms.insert("v" + axis, np.array(pin["v"][d::3]))
                atoms.insert("i" + axis, np.array(pin["image"][d::3], dtype=np.int32))
            if stage == "displaced" and (device == "cpu" or case != "lj"):
                # Move every tag, including the unselected atom.
                for key in atoms.keys():
                    atoms[key][:] = atoms[key][[2, 0, 1]]
            frame["atoms"] = atoms
        sim.run(frame, int(stage in ("first", "second")))
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
        actual = [spring.last_energy, frame.meta["energy"]]
        expected = [pin["spring"], pin["pe"]]
        for prefix, key in (("f", "force"), ("", "x"), ("i", "image")):
            values = np.column_stack([atoms[prefix + d] for d in "xyz"])[order].ravel()
            if key == "image":
                np.testing.assert_array_equal(values, pin[key])
            else:
                actual.extend(values)
                expected.extend(pin[key])
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-8,
            atol=0,
            equal_nan=False,
            err_msg=f"{case}/{stage}",
        )
        if reference is not None:
            np.testing.assert_allclose(
                actual, reference[len(observations)], rtol=1e-9, atol=0, equal_nan=False
            )
        observations.append(actual)
        if case == "split" and stage == "first":
            other, reset = driver(case, pin["K"], device)
            other.run(frame.copy(), 0)
            assert reset.last_energy == 0 and pin["spring"] > 0
        print(
            json.dumps(
                dict(
                    case=case,
                    stage=stage,
                    device=device,
                    lammps=pin["version"],
                    spring=spring.last_energy,
                    pe=frame.meta["energy"],
                )
            )
        )

    return observations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    cpu = replay("cpu")
    if parser.parse_args().cuda:
        replay("cuda", cpu)
