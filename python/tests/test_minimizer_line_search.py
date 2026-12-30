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


# g0=(1,1/4)/32. After alpha=1/scale, every second-step direction
# (including steepest descent) has Armijo upper bound below 1/scale.
# With scale=2^19, Wolfe reaches that step on trial 20 by bisection.
@pytest.mark.parametrize(
    "optimizer,scale,reason",
    [
        (m.CG(formula=fr, line_search=mode.armijo, min_alpha=1), 1, "cg_line_search_failed"),
        (m.CG(formula=pr, line_search=mode.armijo, min_alpha=1), 1, "cg_line_search_failed"),
        (m.LBFGS(line_search=mode.armijo, min_alpha=1), 1, "lbfgs_line_search_failed"),
        (m.CG(formula=fr, c2=0.25), 2**19, "cg_line_search_failed"),
        (m.CG(formula=pr, c2=0.25), 2**19, "cg_line_search_failed"),
        (m.LBFGS(max_ls=1), 1, "lbfgs_line_search_failed"),
    ],
)
def test_exhausted_search_restores_first_step(optimizer, scale, reason):
    driver, start = dimers(optimizer, (1 / (32 * scale), 1 / (512 * scale)), scale)
    first = start.copy()
    assert driver.run(first, 1).iterations == 1
    check_frame(start, first, (0, -3 / (512 * scale)), 9 / (65536 * scale), scale)
    frame = start.copy()
    result = driver.run(frame, 2)
    assert result.iterations == 2 and not result.converged
    assert result.stop_reason == reason
    for key in ("x", "y", "z", "fx", "fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], first["atoms"][key])
    assert frame.meta["energy"] == first.meta["energy"]


@pytest.mark.parametrize("cls,c2", [(m.CG, 0.1), (m.LBFGS, 0.9)])
def test_default_search_and_replacement(cls, c2):
    default = cls()
    assert default.alpha0 == 0.01
    assert default.line_search == mode.strong_wolfe
    assert (default.c1, default.c2, default.max_step, default.min_alpha) == (1e-4, c2, 0.2, 1e-8)
    if cls is m.CG:
        assert default.formula == pr
        with pytest.raises(AttributeError):
            default.formula = fr
    else:
        assert (default.memory, default.max_ls) == (5, 10)
        custom = cls(2, 0.7, 4)
        assert (custom.memory, custom.alpha0, custom.max_ls) == (2, 0.7, 4)
    for name in ("line_search", "c1", "c2", "max_step", "min_alpha", "alpha0"):
        with pytest.raises(AttributeError):
            setattr(default, name, getattr(default, name))
    driver, start = dimers(default)
    driver.set_optimizer(cls(line_search=mode.armijo, c1=0.5))
    frame = start.copy()
    driver.run(frame, 1)
    check_frame(start, frame, (3 / 64, 0), 9 / 4096)
    driver, start = dimers(cls(line_search=mode.fixed))
    driver.set_optimizer(cls(line_search=mode.strong_wolfe, c1=1e-4, c2=c2, max_step=0.2, min_alpha=1e-8))
    other = m.CG if cls is m.LBFGS else m.LBFGS
    with pytest.raises(ValueError, match="set_optimizer already configured"):
        driver.set_optimizer(other(line_search=mode.armijo))
    frame = start.copy()
    driver.run(frame, 1)
    if cls is m.CG:
        check_frame(start, frame, (5 / 128, -1 / 128), 29 / 16384)
    else:
        check_frame(start, frame, (1 / 32, -1 / 64), 1 / 512)


@pytest.mark.parametrize("cls", [m.CG, m.LBFGS])
@pytest.mark.parametrize("name", ["alpha0", "max_step", "min_alpha", "c1", "c2"])
@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_reject_invalid_search_value(cls, name, bad):
    with pytest.raises(ValueError, match="atom_step" if name == "alpha0" else name):
        cls(**{name: bad})


@pytest.mark.parametrize("cls", [m.CG, m.LBFGS])
def test_reject_unused_and_inconsistent_search_arguments(cls):
    for name in ("c1", "c2", "max_step", "min_alpha"):
        with pytest.raises(ValueError, match="fixed"):
            cls(line_search=mode.fixed, **{name: 0.1})
    with pytest.raises(ValueError, match="c2"):
        cls(line_search=mode.armijo, c2=0.9)
    for c1, c2 in ((0.1, 0.1), (0.3, 0.2), (0.5, 1), (1, 2)):
        with pytest.raises(ValueError, match=r"c1|c2"):
            cls(c1=c1, c2=c2)
    for choice in ("fixed", 0, pr):
        with pytest.raises(TypeError):
            cls(line_search=choice)


def test_reject_invalid_formula_or_positional_options():
    for choice in ("fletcher_reeves", 1, mode.armijo):
        with pytest.raises(TypeError):
            m.CG(formula=choice)
    with pytest.raises(TypeError):
        m.CG(0.1, fr)
    with pytest.raises(TypeError):
        m.LBFGS(5, 0.1, 10, mode.fixed)


@pytest.mark.parametrize("options", [{}, {"line_search": mode.fixed}, {"line_search": mode.armijo}])
def test_reject_invalid_counts(options):
    for count in (0, -1):
        with pytest.raises(ValueError, match="memory"):
            m.LBFGS(memory=count, **options)
        with pytest.raises(ValueError, match="max_ls"):
            m.LBFGS(max_ls=count, **options)
