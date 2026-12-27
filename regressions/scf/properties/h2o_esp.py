"""Replay supplied and molecular water fits against PySCF 2.15.1."""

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


def compare(actual, reference, floor=0.0):
    bound = np.maximum(1e-9 * np.abs(reference), floor)
    assert np.all(np.abs(actual - reference) <= np.where(reference == 0, 1e-12, bound))


sites = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
for name, family, count in (
    ("mk", "MKCharges", 364),
    ("chelpg", "ChelpgCharges", 8485),
):
    host = {}
    for prefix in ["", "Cuda"] if hasattr(scf, "CudaRHF") else [""]:
        model = getattr(scf, prefix + family)()
        grid = np.asarray(model.grid(frame))
        assert grid.shape == (count, 3)
        design = 1 / (
            1.8897261245650618 * np.linalg.norm(grid[:, None] - sites, axis=2)
        )
        for path in ("supplied", "supplied_tight", "molecular"):
            molecular = path == "molecular"
            suffix = "" if path == "supplied" else "_tight"
            base = Path(__file__).parent / f"h2o_{name}{suffix}_pyscf_2.15.1"
            data = np.loadtxt(f"{base}.dat")
            np.testing.assert_allclose(
                grid, data[:, :3], rtol=0, atol=1e-12, equal_nan=False
            )
            with open(f"{base}.residual", encoding="utf-8") as record:
                expected = np.array(record.readline().split()[-3:], dtype=float)
                residual = np.loadtxt(record)
            if molecular:
                method = (
                    scf.CudaRHF("6-31G*", tol=1e-12, max_iter=200) if prefix else rhf
                )
                q = np.asarray(model.fit(method, frame))
                assert method.converged() and np.isfinite(method.energy())
                assert state == (rhf.energy(), rhf.iterations())
            else:
                q = np.asarray(
                    model.fit_potential(data[:, 3] * 27.211386245988, grid, frame, 0)
                )
            assert q.shape == (3,) and np.isfinite(q).all()
            np.testing.assert_allclose(q, expected, rtol=0, atol=1e-3)
            assert abs(q.sum()) <= 1e-10 and abs(q[1] - q[2]) <= 2e-3
            compare(q, expected)
            r = design @ q - data[:, 3]
            compare(r, residual, 1e-12 if molecular else 0)
            if prefix:
                compare(q, host[path][0])
                compare(r, host[path][1], 1e-12 if molecular else 0)
            else:
                host[path] = q, r
            # Molecular stationarity uses the actual samples in h2o_esp.cpp.
            if not molecular:
                g = design.T @ r
                assert np.max(np.abs(g - g.mean())) <= 1e-10
            print(
                json.dumps(
                    {
                        "model": prefix + family,
                        "path": path,
                        "probes": count,
                        "charges_e": q.tolist(),
                        "max_error_e": float(max(abs(q - expected))),
                        "max_error_angstrom": float(np.max(abs(grid - data[:, :3]))),
                    }
                ),
                flush=True,
            )
