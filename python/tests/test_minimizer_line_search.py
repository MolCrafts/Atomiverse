"""Independent formula and step choices on two harmonic dimers in metal units."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as atv

m = atv.minimizer
mode = m.LineSearchMode
pr = m.CGFormula.polak_ribiere_plus
fr = m.CGFormula.fletcher_reeves


def dimers(optimizer, u=(1 / 16, 1 / 64), scale=1):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(64)
    atoms = molpy.Block()
    atoms.insert("x", np.array([6 - u[0], 14 + u[0], 26 - u[1], 34 + u[1]]))
    for key in "yz":
        atoms.insert(key, np.zeros(4))
    atoms.insert("mass", np.ones(4))
    atoms.insert("atomic_number", np.ones(4, dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, values in (("atomi", [0, 2]), ("atomj", [1, 3]), ("type_id", [0, 1])):
        bonds.insert(key, np.array(values, dtype=np.uint32))
    frame["bonds"] = bonds
    driver = m.Minimize(device="cpu", units="metal").set_optimizer(optimizer)
    driver.set_evaluator(atv.potentials.bond.Harmonic([scale / 4, scale], [8.0, 8.0]))
    driver.add_criterion(m.ForceConverged(1e-14, 1e-14, 1e-14, 1e-14, 1e-14))
    return driver, frame


def check_frame(start, frame, u, energy, scale=1):
    # K(r-8)^2 gives E = u^T A u, A = scale diag(1,4), forces ±Au.
    a, b = u
    expected = np.array([6 - a, 14 + a, 26 - b, 34 + b])
    initial = np.asarray(start["atoms"]["x"])
    atoms = frame["atoms"]
    x = np.asarray(atoms["x"])
    np.testing.assert_allclose(x, expected, rtol=1e-8, atol=0)
    np.testing.assert_allclose(x - initial, expected - initial, rtol=1e-8, atol=0)
    np.testing.assert_allclose(atoms["fx"], scale * np.array([a, -a, 4 * b, -4 * b]), rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["energy"], energy, rtol=1e-8, atol=0)
    for key in ("y", "z", "fy", "fz"):
        np.testing.assert_array_equal(atoms[key], np.zeros(4))


# Nocedal & Wright, Numerical Optimization 2e §5.2 and eqs. 6.17, 7.20.
# p0 = -(1,1)/16. For step two, use the CG beta or the dense inverse
# H = gamma V V^T + rho s s^T, V = I - rho s y^T, gamma = s^T y / y^T y.
@pytest.mark.parametrize(
    "optimizer,u2,e2",
    [
        (m.CG(3 / 8, formula=fr, line_search=mode.fixed), (277 / 16384, -59 / 16384), 90653 / 268435456),
        (m.CG(3 / 8, formula=pr, line_search=mode.fixed), (301 / 16384, -35 / 16384), 95501 / 268435456),
        (m.LBFGS(3, 3 / 8, 4, line_search=mode.fixed), (2773 / 87040, -587 / 87040), 1813561 / 1515192320),
    ],
)
def test_fixed_direction_and_history_reset(optimizer, u2, e2):
    driver, start = dimers(optimizer)
    for steps in (1, 2, 1):
        frame = start.copy()
        assert driver.run(frame, steps).iterations == steps
        if steps == 1:
            check_frame(start, frame, (5 / 128, -1 / 128), 29 / 16384)
        else:
            check_frame(start, frame, u2, e2)


def test_lbfgs_fixed_displacement_cap():
    driver, start = dimers(m.LBFGS(alpha0=1, line_search=mode.fixed), (1 / 2, 1 / 8))
    frame = start.copy()
    driver.run(frame, 1)
    check_frame(start, frame, (2 / 5, 1 / 40), 13 / 80)


# Nocedal & Wright 2e eqs. 3.6–3.7. The minimizer along p0 is 2/5.
# Armijo accepts alpha <= 2(1-c1)*2/5, Wolfe needs |alpha-2/5| <= c2*2/5.
@pytest.mark.parametrize("cls,kwargs", [(m.CG, {"formula": fr}), (m.CG, {"formula": pr}), (m.LBFGS, {})])
@pytest.mark.parametrize(
    "settings,u,energy",
    [
        ({"line_search": mode.armijo}, (1 / 32, -1 / 64), 1 / 512),
        ({"line_search": mode.armijo, "c1": 0.5}, (3 / 64, 0), 9 / 4096),
        ({"line_search": mode.armijo, "max_step": 1 / 64}, (3 / 64, 0), 9 / 4096),
        ({"line_search": mode.strong_wolfe, "c2": 0.1}, (5 / 128, -1 / 128), 29 / 16384),
        ({"line_search": mode.strong_wolfe, "c2": 0.9}, (1 / 32, -1 / 64), 1 / 512),
        # Cap at alpha=1/4. Curvature is unreachable, so accept the safe endpoint.
        ({"line_search": mode.strong_wolfe, "c2": 0.1, "max_step": 1 / 64}, (3 / 64, 0), 9 / 4096),
    ],
)
def test_trial_selection(cls, kwargs, settings, u, energy):
    driver, start = dimers(cls(**kwargs, **settings))
    frame = start.copy()
    assert driver.run(frame, 1).iterations == 1
    check_frame(start, frame, u, energy)
