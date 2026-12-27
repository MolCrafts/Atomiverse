"""Compare the physical bond pins to public NEB images, including virials."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import BondClass2, BondClass2Coeff, BondHarmonic
from atomiverse.path import NEB

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cpu")
device = parser.parse_args().device
root = Path(__file__).parent
deck = json.loads((root / "openmm_bonds.json").read_text())
pins = [
    json.loads(line) for line in (root / "openmm_bonds.jsonl").read_text().splitlines()
]


def endpoint(final):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    order = slice(None, None, -1 if final else 1)
    atoms = molpy.Block()
    tags = np.array(deck["tags"], dtype=np.int32)
    atoms.insert("tag", tags[order].copy())
    atoms.insert("mass", np.ones(len(tags)))
    xyz = np.array(deck["final_A" if final else "initial_A"], dtype=float)
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values[order].copy())
    frame["atoms"] = atoms
    bonds = molpy.Block()
    rows = np.array(deck["bonds"], dtype=np.uint32)
    if final:
        rows[:, :2] = len(tags) - 1 - rows[:, :2]
    for key, values in zip(("atomi", "atomj", "type_id"), rows.T, strict=True):
        bonds.insert(key, values.copy())
    frame["bonds"] = bonds
    return frame


def check(actual, expected):
    expected = np.asarray(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0)


rows = deck["coefficients"]
evaluators = {
    "harmonic": BondHarmonic(
        [0.0] + [r[2] for r in rows], [0.0] + [r[1] for r in rows]
    ),
    "class2": BondClass2([BondClass2Coeff(*r) for r in rows]),
}
for style, evaluator in evaluators.items():
    records = [p for p in pins if p["style"] == style]
    assert len(records) == 3
    for climb in (False, True):
        band = NEB(endpoint(True), 3, 2.0, climbing=climb, climb_after=0, device=device)
        band.set_evaluator(evaluator)
        assert band.run(endpoint(False), 1) == 1
        assert band.climbing_image == (1 if climb else -1)
        for i, (frame, pin) in enumerate(zip(band.images, records, strict=True)):
            atoms = frame["atoms"]
            np.testing.assert_array_equal(atoms["tag"], deck["tags"])
            xyz, force = (
                np.column_stack([atoms[prefix + d] for d in "xyz"])
                for prefix in ("", "f")
            )
            np.testing.assert_array_equal(xyz, pin["xyz_A"])
            check(frame.meta["energy"], pin["energy_eV"])
            physical = np.array(pin["force_eV_A"])
            virial = xyz.T @ physical
            check(frame.meta["stress"], virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
            if i != 1:
                np.testing.assert_array_equal(force, 0)
                continue
            # Only the last x coordinate changes, and both segments are equal.
            physical[-1, 0] *= -1 if climb else 0
            nz = physical != 0
            check(force[nz], physical[nz])
            np.testing.assert_allclose(force[~nz], 0, atol=16 * np.finfo(float).eps)
        print(json.dumps(dict(style=style, climb=climb, openmm=records[0]["openmm"])))
