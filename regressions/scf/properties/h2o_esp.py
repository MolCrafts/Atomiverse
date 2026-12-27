"""Replay both molecular fits against the tight PySCF 2.15.1 water records."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = scf.RHF("6-31G*", tol=1e-12, max_iter=200)
rhf.conv_tol_grad = 1e-11
rhf.run(frame)
assert rhf.converged()
state = rhf.energy(), rhf.iterations()

for name, model, count in (
    ("mk", scf.MKCharges(), 364),
    ("chelpg", scf.ChelpgCharges(), 8485),
):
    base = Path(__file__).parent / f"h2o_{name}_tight_pyscf_2.15.1"
    points = np.loadtxt(f"{base}.dat", usecols=(0, 1, 2))
    with open(f"{base}.residual", encoding="utf-8") as record:
        expected = np.array(record.readline().split()[-3:], dtype=float)
    grid = np.asarray(model.grid(frame))
    assert grid.shape == (count, 3)
    np.testing.assert_allclose(grid, points, rtol=0, atol=1e-12, equal_nan=False)
    q = np.asarray(model.fit(rhf, frame))
    assert q.shape == (3,) and np.isfinite(q).all()
    np.testing.assert_allclose(q, expected, rtol=0, atol=1e-3)
    assert abs(q.sum()) <= 1e-10 and abs(q[1] - q[2]) <= 2e-3
    assert state == (rhf.energy(), rhf.iterations())
    print(
        json.dumps(
            dict(
                model=name,
                probes=count,
                charges_e=q.tolist(),
                max_error_e=float(max(abs(q - expected))),
                max_error_angstrom=float(np.max(abs(grid - points))),
            )
        )
    )
