"""Dimer midpoint and search contracts in metal units."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

import atomiverse as atv

# Closed form H = Q diag(-2, 1, 3) Qᵀ. Columns of Q are
# (1,2,2)/3, (2,1,-2)/3 and (-2,2,-1)/3. Start at q=(.06,.16,.05).
H = np.array([[14, -14, -2], [-14, 5, -16], [-2, -16, -1]]) / 9
START = np.array([0.28, 0.38, -0.25]) / 3


def frame(positions):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(positions) + 1, dtype=np.int32))
    for axis, column in zip("xyz", np.asarray(positions).T, strict=True):
        atoms.insert(axis, column.copy())
    f["atoms"] = atoms
    return f


def vector(f, prefix=""):
    return np.array([f["atoms"][prefix + axis][0] for axis in "xyz"])


def saddle(f):
    r = vector(f)
    force = -H @ r
    f.meta["energy"] = float(-0.5 * r @ force)
    for axis, value in zip("xyz", force, strict=True):
        f["atoms"]["f" + axis] = np.array([value])


@pytest.fixture
def search():
    method = atv.path.Dimer(delta=0.01, dR=0.025, max_rotations=64, rot_tol=1e-12, f_tol=1e-13, seed=42)
    method.set_evaluator(saddle)
    return method


def test_run_capped_step_preserves_physical_force(search):
    # ||F0||=.25. Reflecting the unstable component and taking a .025
    # step gives q=(.048,.144,.035). Transform back to lab coordinates.
    f = frame([START])
    assert search.run(f, max_iter=1) == 1
    assert not search.converged and search.stop_reason == ""
    r = vector(f)
    np.testing.assert_allclose(r, np.array([0.266, 0.310, -0.227]) / 3, rtol=1e-8)
    mode = np.array([0.10, -0.22, 0.71]) / 3 - 0.25 * (r - START) / 0.025
    mode /= np.linalg.norm(mode)
    u = np.array([1, 2, 2]) / 3
    assert min(np.linalg.norm(mode - u), np.linalg.norm(mode + u)) <= 1e-8
    assert f.meta["energy"] == pytest.approx(0.0099015, rel=1e-8)
    force = vector(f, "f")
    np.testing.assert_allclose(force, [0.006, -0.054, 0.195], rtol=1e-8)
    assert search.max_force == pytest.approx(np.linalg.norm(force), rel=1e-12)


def test_run_restarts_at_supplied_midpoint(search):
    f = frame([START])
    assert 1 < search.run(f, 200) < 200
    assert search.converged and search.stop_reason == "dimer_saddle"
    assert np.linalg.norm(vector(f)) <= 1e-8
    assert search.max_force < search.f_tol
    assert abs(f.meta["energy"]) <= 1e-12
    np.testing.assert_allclose(vector(f, "f"), 0, atol=1e-12)
    assert search.run(f, 1) == 1
    assert search.converged
    assert search.run(frame([START]), 1) == 1
    assert not search.converged and search.stop_reason == ""


def test_run_native_harmonic_bond():
    # V = r²/8 has a translation null space orthogonal to the force.
    # Half a force step shortens the unit bond to 3/4.
    f = frame([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    bonds = molpy.Block()
    for key, value in {"atomi": 0, "atomj": 1, "type_id": 0}.items():
        bonds.insert(key, np.array([value], dtype=np.uint64))
    f["bonds"] = bonds
    method = atv.path.Dimer(dR=0.5, rot_tol=1e-12)
    method.set_evaluator(atv.potentials.bond.Harmonic([0.125], [0.0]))
    assert method.run(f, 1) == 1
    assert not method.converged
    assert f.meta["energy"] == pytest.approx(0.0703125, rel=1e-8)
    np.testing.assert_allclose(f["atoms"]["x"], [0.125, 0.875], rtol=1e-8)
    np.testing.assert_allclose(f["atoms"]["fx"], [0.1875, -0.1875], rtol=1e-8)
    for k in ("y", "z", "fy", "fz"):
        np.testing.assert_allclose(f["atoms"][k], 0, atol=1e-12)
