"""Dimer midpoint and search contracts in metal units."""

import gc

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


def test_run_restarts_at_supplied_midpoint(search):
    f = frame([START])
    assert 1 < search.run(f, 200) < 200
    assert search.converged and search.stop_reason == "dimer_saddle"
    assert not any(isinstance(obj, molpy.Frame) for obj in gc.get_referents(search))
    assert np.linalg.norm(vector(f)) <= 1e-8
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


def test_parameters_and_convergence():
    method = atv.path.Dimer()
    assert (method.delta, method.dR, method.max_rotations, method.seed) == (0.01, 0.05, 8, 1)
    assert (method.f_tol, method.rot_tol) == (0.05, 0.001)
    method.set_convergence(f_tol=0.02, rot_tol=1e-5)
    with pytest.raises(ValueError, match="positive"):
        method.set_convergence(0.1, 0)
    assert (method.f_tol, method.rot_tol) == (0.02, 1e-5)
    with pytest.raises(AttributeError):
        method.f_tol = 0.1
    with pytest.raises(ValueError, match="delta"):
        atv.path.Dimer(delta=0)
    with pytest.raises(RuntimeError, match="run first"):
        _ = method.converged


@pytest.mark.parametrize("budget", [0, -1])
def test_run_requires_positive_budget(search, budget):
    with pytest.raises(ValueError, match="positive iteration budget"):
        search.run(frame([START]), budget)


def test_run_requires_evaluator():
    with pytest.raises(RuntimeError, match="force source"):
        atv.path.Dimer().run(frame([START]), 1)


def test_run_rejects_invalid_frame_and_constraints(search):
    with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
        search.run(object(), 1)
    with pytest.raises(RuntimeError, match="missing or empty"):
        search.run(frame(np.empty((0, 3))), 1)
    f = frame([START])
    f["atoms"].insert("fixed", np.ones(1, dtype=np.int32))
    with pytest.raises(ValueError, match=r"release at least one coordinate in atoms\.fixed"):
        search.run(f, 1)
    f = frame([START])
    axes = molpy.Block()
    axes.insert("tag", np.ones(1, dtype=np.int32))
    f["fixed_axes"] = axes
    with pytest.raises(RuntimeError, match="fixed_axes"):
        search.run(f, 1)


def test_run_rejects_missing_callback_force():
    def incomplete(f):
        f.meta["energy"] = 0.0

    method = atv.path.Dimer()
    method.set_evaluator(incomplete)
    with pytest.raises(ValueError, match="finite forces"):
        method.run(frame([START]), 1)


def test_run_failed_probe_keeps_input_and_invalidates_result():
    fail = False

    def callback(f):
        if fail and not np.array_equal(vector(f), START):
            raise LookupError("endpoint")
        saddle(f)

    method = atv.path.Dimer()
    method.set_evaluator(callback)
    method.run(frame([START]), 1)
    assert method.max_force > 0
    f = frame([START])
    f.meta["energy"] = 25.0
    fail = True
    with pytest.raises(LookupError, match="endpoint"):
        method.run(f, 1)
    np.testing.assert_array_equal(vector(f), START)
    assert f.meta["energy"] == 25.0
    assert not any(isinstance(obj, molpy.Frame) for obj in gc.get_referents(method))
    with pytest.raises(RuntimeError, match="run first"):
        _ = method.max_force
    fail = False
    assert method.run(f, 1) == 1


def test_run_guards_against_reentry():
    method = atv.path.Dimer()

    def callback(f):
        with pytest.raises(RuntimeError, match="already running"):
            method.run(f, 1)
        with pytest.raises(RuntimeError, match="already running"):
            method.set_convergence(0.02)
        with pytest.raises(RuntimeError, match="already running"):
            method.set_evaluator(saddle)
        with pytest.raises(RuntimeError, match="already running"):
            _ = method.seed
        with pytest.raises(RuntimeError, match="already running"):
            _ = method.stop_reason
        saddle(f)

    method.set_evaluator(callback)
    assert method.run(frame([START]), 1) == 1


def geometry(x=0.0, y=0.0, fixed_x=0, fixed_z=1, tags=(2,)):
    """Frozen spectator and one site on V = -x² + y² - 3z² + 3z."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", np.array([7, 2], dtype=np.int32))
    atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
    for key, value in zip("xyz", (x, y, 0.0), strict=True):
        atoms.insert(key, np.array([1.0, value]))
    frame["atoms"] = atoms
    axes = molpy.Block()
    axes.insert("tag", np.array(tags, dtype=np.int32))
    for key, flag in zip("xyz", (fixed_x, 0, fixed_z), strict=True):
        axes.insert("fixed_" + key, np.full(len(tags), flag, dtype=np.int32))
    frame["fixed_axes"] = axes
    return frame


def evaluate(image):
    atoms = image["atoms"]
    x, y, z = (atoms[k] for k in "xyz")
    assert (x[0], y[0], z[0], z[1]) == (1, 1, 1, 0)
    # Spectator contributes exactly zero energy at (1,1,1).
    image.meta["energy"] = float(np.sum(-x * x + y * y - 3 * z * z + 3 * z))
    atoms["fx"] = 2 * x
    atoms["fy"] = -2 * y
    atoms["fz"] = 6 * z - 3


def check_point(frame, xyz, energy, force):
    atoms = frame["atoms"]
    assert atoms["z"][1] == 0
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0 if energy else 1e-8)
    for axis, position, component in zip("xyz", xyz, force, strict=True):
        assert atoms[axis][1] == pytest.approx(position, rel=1e-8, abs=0 if position else 1e-8)
        assert atoms["f" + axis][1] == pytest.approx(component, rel=1e-8, abs=0 if component else 1e-8)
    np.testing.assert_array_equal([atoms["f" + k][0] for k in "xyz"], [2, -2, 3])


def test_run_exports_capped_step_and_reactions():
    frame = geometry(0.15, 0.20)
    search = atv.path.Dimer(seed=42)
    search.set_convergence(f_tol=1e-10, rot_tol=1e-10)
    search.set_evaluator(evaluate)
    assert search.run(frame, max_iter=1) == 1
    assert not search.converged
    # Restricted Hessian diag(-2,2) gives w=(-.3,-.4) and a step of length .05.
    check_point(frame, (0.12, 0.16, 0), 0.0112, (0.24, -0.32, -3))
    assert search.max_force == pytest.approx(0.4, rel=1e-8)
    np.testing.assert_array_equal(frame["atoms"]["fixed"], [1, 0])
    np.testing.assert_array_equal(frame["fixed_axes"]["tag"], [2])


@pytest.mark.parametrize("options", [{"tags": (7, 7)}, {"tags": (9,)}, {"fixed_z": 2}, {"fixed_x": -1}])
def test_run_rejects_invalid_axes_before_calling_evaluator(options):
    search = atv.path.Dimer()
    search.set_evaluator(lambda image: pytest.fail("invalid mask reached evaluator"))
    with pytest.raises(ValueError, match="fixed_axes"):
        search.run(geometry(**options), 1)
