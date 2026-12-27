"""Check the last evaluated band through the public Frame API."""

import argparse
import json
import time
from pathlib import Path

import molpy
import numpy as np
from atomiverse import BondClass2, BondClass2Coeff
from atomiverse.path import NEB

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cpu")
device = parser.parse_args().device

root = Path(__file__).parent
deck = json.loads((root / "double_well.json").read_text())
pin = json.loads((root / "double_well.jsonl").read_text())


def endpoint(xs):
    frame = molpy.Frame()
    frame.meta["units_style"] = deck["units"]
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array(deck["tags"], dtype=np.int32))
    atoms.insert("x", np.array(xs, dtype=float))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    atoms.insert("mass", np.ones(2))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", deck["bond"][0])):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def replay(case, climb, budget, backend):
    projection = case == "projection"
    start, end = map(endpoint, deck[case])
    count = 3 if projection else deck["images"]
    band = NEB(
        end,
        count,
        deck["spring_k"],
        climbing=climb,
        climb_after=0 if projection else deck["climb_after"],
        ftol=deck["ftol"],
        device=backend,
    )
    band.set_evaluator(BondClass2([BondClass2Coeff(*deck["bond"])]))
    t0 = time.perf_counter()
    steps = band.run(start, budget)
    elapsed = time.perf_counter() - t0
    images = band.images
    assert len(images) == count and steps == band.iterations
    for f in images:
        np.testing.assert_array_equal(f["atoms"]["tag"], pin["tags"])
    for i, frame in ((0, start), (-1, end)):
        for f in (frame, images[i]):
            np.testing.assert_array_equal(f["atoms"]["x"], deck[case][i])
    energy = np.array([f.meta["energy"] for f in images])
    xyz, force = (
        np.array([[f["atoms"][prefix + d] for d in "xyz"] for f in images]).transpose(
            0, 2, 1
        )
        for prefix in ("", "f")
    )
    assert all(np.isfinite(values).all() for values in (xyz, force, energy))
    np.testing.assert_array_equal(force[[0, -1]], 0.0)
    peak = np.linalg.norm(force[1:-1], axis=2).max()
    ci = band.climbing_image
    stress = np.array([f.meta["stress"] for f in images])
    print(
        json.dumps(
            {
                "case": case,
                "device": backend,
                "budget": budget,
                "stress": stress.tolist(),
                "climbing": climb,
                "iterations": steps,
                "converged": band.converged,
                "ci": ci,
                "energy": energy.tolist(),
                "max_force": peak,
                "t_s": elapsed,
                "xyz": xyz.tolist(),
                "force": force.tolist(),
            }
        ),
        flush=True,
    )
    if projection:
        assert not band.converged and ci == (1 if climb else -1)
        np.testing.assert_array_equal(xyz[1, :, 0], pin["midpoint"])
        assert energy[1] == pin["energy"]
        expected = np.array(pin["climbing" if climb else "ordinary"])
        nonzero = expected != 0
        np.testing.assert_allclose(
            force[1][nonzero], expected[nonzero], rtol=1e-9, atol=0
        )
        np.testing.assert_allclose(
            force[1][~nonzero], 0.0, atol=16 * np.finfo(float).eps
        )
    elif budget == 1 or not climb:
        assert ci == -1 and band.converged == (not climb)
        assert max(energy) - energy[0] < pin["barrier"] - 1e-6
    elif budget < 23:
        assert steps == budget and not band.converged
        assert ci == (-1 if budget <= deck["climb_after"] else 2)
        if budget == 22:
            assert peak >= deck["ftol"]
    else:
        assert steps == 23 and ci == 2
        assert band.converged and 0 < ci < count - 1 and steps > deck["climb_after"]
        assert peak < deck["ftol"]
        assert abs(energy[ci] - energy[0] - pin["barrier"]) <= 1e-6
        np.testing.assert_allclose(
            energy[[0, ci, -1]], pin["stationary_energy"], atol=1e-6, rtol=0
        )

    return (steps, ci, band.converged), (xyz, energy, force, stress)


def check(case, climb, budget):
    status, values = replay(case, climb, budget, device)
    if device == "cuda":
        reference, expected = replay(case, climb, budget, "cpu")
        assert status == reference
        for actual, target in zip(values, expected, strict=True):
            np.testing.assert_allclose(actual, target, rtol=1e-9, atol=0)


check("projection", False, 1)
check("projection", True, 1)
check("barrier", False, 250)
check("barrier", True, 250)
for budget in range(1, 25):
    check("barrier", True, budget)
