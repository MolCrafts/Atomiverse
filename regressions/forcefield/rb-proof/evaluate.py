"""Replay the mixed-type LAMMPS pins through public Python Evaluate."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.potentials import dihedral

XYZ = np.array(
    [
        [4, 4, 4],
        [5.125, 4.5, 4.375],
        [5.75, 5.625, 5.25],
        [6.25, 6.25, 6.125],
        [2, 8, 2],
        [3, 8.5, 2.125],
        [3.5, 9.125, 3.25],
        [4.5, 9.5, 2.75],
        [7, 2, 7],
        [8, 2.5, 7.125],
        [8.5, 3.125, 8.25],
        [9.5, 3.5, 7.75],
    ]
)
ROWS = [[0.5, -1.3, 0.8, 0.4, -0.2], [-0.7, 0.2, -0.6, 1.1, 0.3], [0] * 5]


def evaluate(xyz, types, rows, device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    for key, col in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, col.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, key in enumerate("ijkl"):
        torsions.insert("atom" + key, np.arange(i, len(xyz), 4, dtype=np.uint64))
    torsions.insert("type_id", np.array(types, dtype=np.uint64))
    frame["dihedrals"] = torsions
    Evaluate(device=device, units="lj").set_evaluator(dihedral.MultiHarmonic(rows)).run(
        frame
    )
    forces = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
    values = np.array([frame.meta["energy"], *forces.ravel(), *frame.meta["stress"]])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite torsion result")
    return values


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    pins = json.loads(Path(__file__).with_name("pins.json").read_text())
    if pins["version"] != 20250722:
        raise ValueError("Expected LAMMPS 20250722")
    padded = [[0] * 5, *ROWS]
    for name, xyz in (("interior", XYZ), ("wrapped", (XYZ + [7, 0, 0]) % 12)):
        for base, rows in enumerate((ROWS, padded)):
            actual = evaluate(xyz, np.arange(3) + base, rows, device)
            np.testing.assert_allclose(actual, pins[name], rtol=1e-8, atol=0)
            print(json.dumps({"case": name, "base": base, "values": actual.tolist()}))

    wrong = evaluate(XYZ, [2, 2, 3], padded, device)
    if np.allclose(wrong, pins["interior"], rtol=1e-8, atol=0):
        raise AssertionError("Wrong active type reproduced the pin")
    try:
        evaluate(XYZ, [1, 2, 3], ROWS, device)
    except (ValueError if device == "cpu" else RuntimeError) as exc:
        expected = "raw type_id 3" if device == "cpu" else "topology type 3"
        if expected not in str(exc):
            raise
    else:
        raise AssertionError("Uncovered type 3 accepted")
