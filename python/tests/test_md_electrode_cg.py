"""Finite-cell charge solves and Kolafa prediction through the live MD observer."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
import atomiverse as atv
from test_md_electrode_charge import cell
from test_md_electrode_response import cell as vacuum_pair

# Reed, Lanning & Madden, JCP 126, 084704 (2007). Metal units, k=14.399645478487878,
# eta=1, gap=4, Psi=(0,1), R=0. Ion +0.25 at (21,20,19+0.05*step) between
# (20,20,18) and (20,20,22). Rows are b1, b2, q, offset in V, V, e, V.
# b=k*0.25*erf(r)/r, q=(1+b1-b2)/(2*k*(sqrt(2/pi)-erf(4/sqrt(2))/4)),
# offset=(b1+b2-1)/2. Evaluated with Python 3.12.3 math.
ION_STEPS = (
    (2.4296998301549024, 1.1383831143206793, 0.1452117346107603, 1.2840414722377909),
    (2.382632437353059, 1.155700738995628, 0.14113134711734251, 1.2691665881743437),
    (2.335548453213841, 1.1735207090721085, 0.13701807211278796, 1.2545345811429747),
    (2.2886169960298344, 1.1918632718523936, 0.13288134426607418, 1.240240133941114),
    (2.241991801797339, 1.210749574562478, 0.1287295663637705, 1.2263706881799084),
    (2.1958109667066674, 1.2302016814815477, 0.12457009190483609, 1.2130063240941076),
    (2.1501969539999246, 1.2502425839674276, 0.12040922489986947, 1.200219768983676),
    (2.1052568374728398, 1.2708962013402698, 0.11625223524698458, 1.1880765194065548),
    (2.0610827511925085, 1.2921873702399218, 0.11210338790705655, 1.1766350607162153),
)


def _trajectory(bo):
    bo.add_electrode(1, 0)
    bo.add_electrode(2, 1)
    md = atv.md.MD(units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.1))
    md.set_evaluator(atv.md.FixEfield(0, 0, 0))
    md.set_observer(bo)
    return md


def _check_pair(frame, bo, q, offset):
    expected = pytest.approx([-q, q], rel=1e-8, abs=0)
    assert frame["atoms"]["charge"][:2] == expected
    assert [bo.total_charge(0), bo.total_charge(1)] == expected
    assert bo.potential_offset == pytest.approx(offset, rel=1e-8, abs=0)
    assert bo.solve_residual == pytest.approx(abs(offset), rel=1e-8, abs=0)
    assert 0 <= bo.constrained_residual <= 1e-12
    assert 0 <= bo.neutrality_residual <= 1e-12


@pytest.mark.parametrize("solver, order", [("cholesky", 0), ("cg", 0), ("cg", 2), ("cg", 5)])
def test_run_moving_ion(solver, order):
    frame = cell([1, 2, 3], [0.0, 0.0, 0.25])
    frame["atoms"].insert("x", np.array([20.0, 20.0, 21.0]))
    frame["atoms"].insert("z", np.array([18.0, 22.0, 19.0]))
    frame["atoms"].insert("vz", np.array([0.0, 0.0, 0.5]))
    bo = atv.md.ConstPotBO(1)
    bo.set_solver(solver)
    bo.set_convergence(1e-13)
    bo.set_predictor(order)
    md = _trajectory(bo)
    for step, (b1, b2, q, offset) in enumerate(ION_STEPS):
        md.run(frame, int(step > 0))
        assert frame["atoms"]["z"][2] == pytest.approx(19 + 0.05 * step, abs=1e-12)
        assert bo.ion_potentials == pytest.approx([b1, b2], rel=1e-8, abs=0)
        _check_pair(frame, bo, q, offset)
        assert bo.last_used_predictor is (order > 0 and step >= order + 2)
        assert bo.predictor_history_size == (min(step, order + 2) if order else 0)


def test_set_convergence_refreshes_initial_charges():
    frame = vacuum_pair()
    bo = atv.md.ConstPotBO(1)
    bo.set_solver("cg")
    bo.set_convergence(0.4)
    md = _trajectory(bo)
    md.run(frame, 0)
    # One CG update gives v=(0,1/A11), Q2=1/(2*A11), projected error A12/(2*A11).
    assert bo.last_iters == 1
    assert bo.total_charge(1) == pytest.approx(0.04351892340640848, rel=1e-8, abs=0)
    assert bo.potential_offset == pytest.approx(-0.5, rel=1e-8, abs=0)
    assert bo.solve_residual == pytest.approx(0.6566543436606536, rel=1e-8, abs=0)
    assert bo.constrained_residual == pytest.approx(0.1566543436606536, rel=1e-8, abs=0)
    bo.set_convergence(1e-13)
    md.run(frame, 0)
    assert bo.last_iters == 2
    _check_pair(frame, bo, 0.06337479825781812, -0.5)


def test_set_max_iter_exhaustion_does_not_record():
    bo = atv.md.ConstPotBO(1)
    bo.set_solver("cg")
    bo.set_convergence(1e-13)
    bo.set_predictor(2)
    bo.set_max_iter(1)
    md = _trajectory(bo)
    with pytest.raises(RuntimeError, match="CG failed to converge"):
        md.run(vacuum_pair(), 0)
    assert bo.predictor_history_size == 0


def test_solver_controls():
    bo = atv.md.ConstPotBO(1)
    assert (bo.solver, bo.tol, bo.max_iter, bo.predictor_order) == ("cholesky", 1e-10, 500, 0)
    bo.set_solver("cg")
    bo.set_convergence(1e-13)
    bo.set_max_iter(20)
    bo.set_predictor(2)
    assert (bo.solver, bo.tol, bo.max_iter, bo.predictor_order) == ("cg", 1e-13, 20, 2)
    for name in (
        "solver",
        "tol",
        "max_iter",
        "predictor_order",
        "predictor_history_size",
        "last_iters",
        "last_used_predictor",
    ):
        with pytest.raises(AttributeError):
            setattr(bo, name, getattr(bo, name))
    for tol in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="tol"):
            bo.set_convergence(tol)
    with pytest.raises(ValueError, match="solver"):
        bo.set_solver("other")
    with pytest.raises(ValueError, match="max_iter"):
        bo.set_max_iter(0)
    with pytest.raises(ValueError, match="order"):
        bo.set_predictor(-1)
    slab = atv.md.ConstPotBO(1, 0.25, 15, 1e-18)
    slab.set_solver("cg")
    assert slab.solver == "cg"
    slab.set_predictor(0)
    slab.set_predictor(2)
    with pytest.raises(ValueError, match="order"):
        slab.set_predictor(-1)
    with pytest.raises(OverflowError):
        slab.set_predictor(31)
    assert slab.predictor_order == 2
    assert bo.last_slab_guess == []


def test_predictor_order_limits():
    # The first Kolafa weight at K=31 overflows the 64-bit binomial product.
    bo = atv.md.ConstPotBO(1)
    bo.set_predictor(30)
    assert bo.predictor_order == atv.md.ChargeASPC(30).order == 30
    with pytest.raises(OverflowError, match="order too large"):
        bo.set_predictor(31)
    assert bo.predictor_order == 30
    with pytest.raises(OverflowError, match="order too large"):
        atv.md.ChargeASPC(31)


def test_predict_order_zero_repeats_latest_sample():
    history = atv.md.ChargeASPC(0)
    assert history.predict() is None
    for q in (0.25, 0.5):
        history.record([-q, q])
        assert history.predict() == [-q, q]


@pytest.mark.parametrize("solver, order", [("cholesky", 0), ("cg", 0), ("cg", 5)])
def test_set_predictor_order_transitions(solver, order):
    frame = vacuum_pair()
    bo = atv.md.ConstPotBO(1)
    bo.set_solver(solver)
    bo.set_convergence(1e-13)
    bo.set_predictor(order)
    md = _trajectory(bo)
    # Same closed form with b=0, archived Gaussian pair pin.
    q = 0.06337479825781812
    for step in range(13):
        if step == 8:
            bo.set_predictor(2 if order else 0)
            assert not bo.last_used_predictor
        if step == 12:
            bo.set_predictor(0)
            assert not bo.last_used_predictor
        bo.set_predictor(bo.predictor_order)
        md.run(frame, int(step > 0))
        predicted = order > 0 and step in (7, 11)
        assert bo.last_used_predictor is predicted
        assert bo.last_iters == (2 if solver == "cg" and not predicted else 0)
        assert bo.ion_potentials == pytest.approx([0, 0], abs=1e-12)
        _check_pair(frame, bo, q, -0.5)
        for charges in (frame["atoms"]["charge"], [bo.total_charge(0), bo.total_charge(1)]):
            np.testing.assert_allclose(charges, [-q, q], rtol=0, atol=1e-10)
    assert bo.predictor_history_size == 0


@pytest.mark.parametrize("steps", [1, 4])
def test_last_solve_remains_readable_after_driver_release(steps):
    bo = atv.md.ConstPotBO(1)
    bo.set_solver("cg")
    bo.set_predictor(2)
    md = _trajectory(bo)
    md.run(vacuum_pair(), steps)
    del md
    assert bo.predictor_history_size == 0
    assert bo.last_iters == (2 if steps == 1 else 0)
    assert bo.last_used_predictor is (steps == 4)


def test_run_history_follows_frame():
    bo = atv.md.ConstPotBO(1)
    bo.set_solver("cg")
    bo.set_predictor(2)
    md = _trajectory(bo)
    frame = vacuum_pair()
    md.run(frame, 4)
    assert bo.last_used_predictor and bo.last_iters == 0
    expected = frame["atoms"]["charge"].copy()
    other = vacuum_pair()
    md.run(other, 0)
    assert bo.predictor_history_size == 0
    md.run(other, 3)
    assert not bo.last_used_predictor and bo.predictor_history_size == 3
    md.run(other, 1)
    assert bo.last_used_predictor and bo.last_iters == 0
    np.testing.assert_array_equal(other["atoms"]["charge"], expected)
    bo.set_predictor(0)
    bo.set_predictor(2)
    assert bo.predictor_history_size == 0


def test_predict_linear_and_quadratic():
    # Kolafa, J Comput Chem 25, 335 (2004), Eq. 10.
    history = atv.md.ChargeASPC()
    assert history.order == 2
    assert [history.coefficient(k) for k in range(3)] == [0.5, -2, 2.5]
    for n in range(3):
        history.record([n, n * n])
    np.testing.assert_allclose(history.predict(), [3, 8], atol=1e-12, rtol=0)
    history.predict()[0] = 100
    assert history.predict() == [3, 8]


def test_record_validates_length_until_reset():
    with pytest.raises(ValueError, match="order"):
        atv.md.ChargeASPC(-1)
    history = atv.md.ChargeASPC()
    for name in ("order", "history_size"):
        with pytest.raises(AttributeError):
            setattr(history, name, 1)
    with pytest.raises(IndexError):
        history.coefficient(3)
    with pytest.raises(ValueError, match="empty"):
        history.record([])
    history.record([1])
    with pytest.raises(ValueError, match="length changed"):
        history.record([1, 2])
    assert history.history_size == 1
    history.reset()
    history.record([1, 2])
    assert history.history_size == 1 and history.predict() is None


def test_predict_metalwalls_history():
    history = atv.md.ChargeASPC(order=5)
    # MetalWalls 20.05 c8ad175d electrode_charge.F90:572–577, B1 through B6, newest first.
    weights = np.array([22 / 7, -55 / 14, 55 / 21, -22 / 21, 5 / 21, -1 / 42])
    row = np.array([history.coefficient(5 - j) for j in range(6)])
    assert abs(row.sum() - 1) <= 1e-14
    for _ in range(2):
        assert history.history_size == 0
        for _ in range(2):
            for vector in np.eye(6)[::-1]:
                if history.history_size < 6:
                    assert history.predict() is None
                history.record(vector.tolist())
            for actual in (row, history.predict()):
                np.testing.assert_allclose(actual, weights, atol=0, rtol=1e-15)
                np.testing.assert_allclose(actual, weights, atol=1e-14, rtol=0)
        assert history.history_size == 7
        history.reset()


def _drift(order):
    # Two 3x3 plates and four ions drifting at fixed velocities in zero field.
    wall = [(x, y, z) for z in (4, 16) for x in (1, 3, 5) for y in (1, 3, 5)]
    ions = [(x, y, z) for y in (1.8, 4.2) for x, z in ((3, 8), (5.4, 12))]
    frame = cell(np.repeat([1, 2, 3], [9, 9, 4]), [0.0] * 18 + [0.5, -0.5] * 2)
    atoms = frame["atoms"]
    for key, values in zip("xyz", zip(*(wall + ions), strict=True), strict=True):
        atoms.insert(key, np.array(values, dtype=float))
    for key in ("vx", "vy"):
        atoms.insert(key, np.zeros(22))
    atoms.insert("vz", np.array([0.0] * 18 + [0.3, -0.15] * 2))
    atoms.insert("mass", np.array([12.0] * 18 + [1.0] * 4))
    frame.box = molpy.Box.from_lengths_tilts([6, 6, 20], [0, 0, 0])
    bo = atv.md.ConstPotBO(2)
    bo.set_solver("cg")
    bo.set_predictor(order)
    md = _trajectory(bo)
    counts = []
    for step in range(1, 17):
        md.run(frame, 1)
        assert bo.last_used_predictor is (order > 0 and step > order + 1)
        assert bo.neutrality_residual <= 1e-12
        counts.append(bo.last_iters)
    np.testing.assert_allclose(sorted(frame["atoms"]["z"])[9:13], [8.48, 8.48, 11.76, 11.76], atol=1e-12, rtol=0)
    return sum(counts[-10:]) / 10


def test_last_iters_decreases_for_drifting_ions():
    cold = _drift(0)
    assert max(_drift(2), _drift(5)) < cold
