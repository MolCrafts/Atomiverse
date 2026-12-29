"""Dimer on V = -x² + y² - 3z² + 3z, with a frozen spectator."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH")


def geometry(x=0.0, y=0.0, fixed_x=0, fixed_z=1, tags=(2,)):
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


def test_run_rechecks_stationary_probes_along_the_free_negative_mode():
    frame = geometry()
    search = atv.path.Dimer(seed=42, f_tol=1e-10, rot_tol=1e-10)
    calls = []

    def capture(image):
        evaluate(image)
        calls.append(image)

    search.set_evaluator(capture)
    assert search.run(frame, 1) == 1
    assert search.converged and search.stop_reason == "dimer_saddle"
    check_point(frame, (0, 0, 0), 0, (0, 0, -3))
    # Midpoint, initial pair, angular trial and accepted pair (either sign).
    assert len(calls) == 7
    for image, sign in zip(sorted(calls[-2:], key=lambda p: p["atoms"]["x"][1]), (-1, 1), strict=True):
        check_point(image, (sign * 0.01, 0, 0), -0.0001, (sign * 0.02, 0, -3))


def test_run_requires_negative_curvature_and_refreshes_masks():
    frame = geometry(0.15, fixed_x=1)
    search = atv.path.Dimer(seed=42, f_tol=1e-10, rot_tol=1e-10)

    def force(image):
        if image["fixed_axes"]["fixed_x"][0]:
            assert image["atoms"]["x"][1] == 0.15
        evaluate(image)

    search.set_evaluator(force)
    assert search.run(frame, 1) == 1
    assert not search.converged and search.max_force == 0
    check_point(frame, (0.15, 0, 0), -0.0225, (0.3, 0, -3))
    assert search.run(geometry(), 1) == 1
    assert search.converged


@pytest.mark.parametrize("options", [{"tags": (7, 7)}, {"tags": (9,)}, {"fixed_z": 2}, {"fixed_x": -1}])
def test_run_rejects_invalid_axes_before_calling_evaluator(options):
    search = atv.path.Dimer()
    search.set_evaluator(lambda image: pytest.fail("invalid mask reached evaluator"))
    with pytest.raises(ValueError, match="fixed_axes"):
        search.run(geometry(**options), 1)


def test_run_rejects_empty_free_space_before_calling_evaluator():
    frame = geometry()
    frame["atoms"]["fixed"] = np.ones(2, dtype=np.int32)
    search = atv.path.Dimer()
    search.set_evaluator(lambda image: pytest.fail("no free coordinates"))
    with pytest.raises(ValueError, match="release"):
        search.run(frame, 1)


def test_settings_are_read_only_and_guarded_during_run():
    search = atv.path.Dimer()
    assert (search.delta, search.dR, search.max_rotations, search.rot_tol, search.f_tol, search.seed) == (
        0.01,
        0.05,
        8,
        0.001,
        0.05,
        1,
    )
    with pytest.raises(AttributeError):
        search.delta = 0
    with pytest.raises(ValueError, match="positive and finite"):
        search.set_convergence(0)

    def guarded(image):
        with pytest.raises(RuntimeError, match="running"):
            _ = search.max_force
        with pytest.raises(RuntimeError, match="running"):
            search.set_convergence(0.02)
        evaluate(image)

    search.set_evaluator(guarded)
    search.run(geometry(), 1)
