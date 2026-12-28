"""Live electrode components on a local MD driver."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse import units
from atomiverse.md import (
    MD,
    ChargeASPC,
    ChargeChargeAutocorr,
    ConstPotBO,
    ElastanceObserver,
    FixEfield,
)
from atomiverse.md.integrator import VelocityVerlet


def cell(charged=True):
    frame = molpy.Frame()
    atoms = molpy.Block()
    for axis in "xy":
        atoms.insert(axis, np.full(2, 20.0))
    atoms.insert("z", np.array([18.0, 22.0]))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
    if charged:
        atoms.insert("charge", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    units.annotate(frame, "metal")
    return frame


def test_run_keeps_live_solver_and_observers():
    frame = cell()
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    bo = ConstPotBO(1)
    assert bo.add_electrode(1, 0).add_electrode(2, 1, 1.5) is bo
    corr = ChargeChargeAutocorr(bo, every=2, max_lag=2)
    obs = ElastanceObserver(bo)
    sim.set_observer(bo).set_observer(corr).set_observer(obs)
    for component in (corr, obs):
        with pytest.raises(ValueError, match="already registered"):
            sim.set_observer(component)
    sim.set_observer(ChargeChargeAutocorr(bo))
    del bo
    gc.collect()
    sim.run(frame, 0)
    assert corr.n_samples == 0
    assert obs.last_condition == 0
    for count in (1, 1, 2, 2, 3, 3, 3):
        sim.run(frame, 1)
        assert corr.n_samples == count
        assert corr.C0 == pytest.approx(0, abs=1e-12)
    assert obs.last_condition == pytest.approx(1.944092713109559, rel=1e-9, abs=0)
    assert obs.last_capacitance == pytest.approx(0.04646120690863767, rel=1e-9, abs=0)


@pytest.mark.parametrize("observer", [ChargeChargeAutocorr, ElastanceObserver])
def test_registration_requires_same_solver(observer):
    sim = MD(units="metal")
    wrong = observer(ConstPotBO(1))
    gc.collect()
    with pytest.raises(ValueError, match="same ConstPotBO"):
        sim.set_observer(wrong)
    sim.set_observer(ConstPotBO(1))
    with pytest.raises(ValueError, match="same ConstPotBO"):
        sim.set_observer(wrong)
    with pytest.raises(ValueError, match="already"):
        sim.set_observer(ConstPotBO(1))


def test_registration_releases_solver_with_driver():
    bo = ConstPotBO(1)
    first = MD(units="metal").set_observer(bo)
    second = MD(units="metal")
    with pytest.raises(ValueError, match="another MD"):
        second.set_observer(bo)
    del first
    gc.collect()
    second.set_observer(bo)


@pytest.mark.parametrize("fixed_charge", [False, True])
@pytest.mark.parametrize(
    ("second_type", "error", "message"),
    [
        (9, RuntimeError, "electrode type 9"),
        (1, ValueError, "duplicate electrode type 1"),
    ],
)
def test_run_requires_distinct_present_electrode_types(
    fixed_charge, second_type, error, message
):
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    bo = ConstPotBO(1).add_electrode(1, 0)
    if fixed_charge:
        bo.add_electrode_charge(second_type, 1)
    else:
        bo.add_electrode(second_type, 1)
    sim.set_observer(bo)
    with pytest.raises(error, match=message):
        sim.run(cell(), 1)


def test_run_requires_charge():
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.set_observer(ConstPotBO(1).add_electrode(1, 0))
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(cell(False), 0)


def test_registration_rejects_other_device():
    sim = MD(units="metal")
    sim.device = "cuda"  # exercise the Python device guard without a GPU
    bo = ConstPotBO(1)
    for component in (bo, ChargeChargeAutocorr(bo), ElastanceObserver(bo)):
        with pytest.raises(ValueError, match="device"):
            sim.set_observer(component)


@pytest.mark.parametrize("q_total", [float("nan"), float("inf"), -float("inf")])
def test_add_electrode_charge_rejects_nonfinite_before_registration(q_total):
    bo = ConstPotBO(2)
    with pytest.raises(ValueError, match="q_total must be finite"):
        bo.add_electrode_charge(1, q_total)
    with pytest.raises(IndexError):
        bo.electrode_potential(0)


def test_add_electrode_charge_with_fixed_potential():
    bo = ConstPotBO(2)
    assert bo.add_electrode_charge(type=2, q_total=0.25) is bo
    bo.add_electrode(1, -1)
    assert bo.electrode_potential(0) == 0
    assert bo.delta_psi == -1
    with pytest.raises(IndexError):
        bo.electrode_potential(2)
    with pytest.raises(AttributeError):
        bo.delta_psi = 1
    with pytest.raises(AttributeError):
        bo.solve_residual = 0

    frame = cell()
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.set_observer(bo)
    for steps in (0, 1):
        sim.run(frame, steps)
        assert bo.total_charge(0) == pytest.approx(0.25, abs=1e-13)
        assert frame["atoms"]["charge"][1] == pytest.approx(0.25, abs=1e-13)
        assert bo.electrode_potential(group=0) > 0
        assert bo.electrode_potential(1) == pytest.approx(-1, abs=1e-12)
        assert bo.delta_psi == pytest.approx(-1 - bo.electrode_potential(0), abs=1e-12)
        assert 0 <= bo.solve_residual <= 1e-10


@pytest.mark.parametrize("charge_first", [True, False])
def test_run_rejects_conflicting_electrode_controls(charge_first):
    bo = ConstPotBO(2)
    if charge_first:
        bo.add_electrode_charge(1, 0.25).add_electrode(1, 1)
    else:
        bo.add_electrode(1, 1).add_electrode_charge(1, 0.25)
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.set_observer(bo)
    with pytest.raises(
        ValueError, match="duplicate electrode type 1.*register each type once"
    ):
        sim.run(cell(), 0)


@pytest.mark.parametrize("cg, order", [(False, 0), (True, 0), (True, 5)])
def test_run_gaussian_pair(cg, order):
    frame = cell()
    bo = ConstPotBO(1).add_electrode(1, 0).add_electrode(2, 1)
    assert (bo.use_cg, bo.cg_tol, bo.max_cg_iters, bo.predictor_order) == (False, 1e-10, 500, 0)
    bo.use_cg = cg
    bo.cg_tol = 1e-13
    bo.predictor_order = order
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0)).set_observer(bo)
    # Isolated Gaussian pair in regressions/md/constant-potential/REFERENCE.md.
    q = 0.06337479825781812
    for step in range(13):
        if step == 8:
            bo.predictor_order = 2 if order else 0
        if step == 12:
            bo.predictor_order = 0
        sim.run(frame, int(step > 0))
        predicted = order > 0 and step in (7, 11)
        assert bo.last_used_predictor is predicted
        assert (bo.last_iters > 0) if cg and not predicted else (bo.last_iters == 0)
        for charges in (frame["atoms"]["charge"], [bo.total_charge(0), bo.total_charge(1)]):
            np.testing.assert_allclose(charges, [-q, q], rtol=0, atol=1e-10)


def test_run_cg_iteration_cap():
    bo = ConstPotBO(1).add_electrode(1, 0).add_electrode(2, 1)
    bo.use_cg = True
    bo.max_cg_iters = 1
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0)).set_observer(bo)
    with pytest.raises(RuntimeError, match="CG failed to converge"):
        sim.run(cell(), 0)


@pytest.mark.parametrize("option, value", [("use_cg", True), ("predictor_order", 5)])
def test_run_slab_rejects_iterative_options(option, value):
    bo = ConstPotBO(1, 0.25, 15, 1e-18).add_electrode(1, 0).add_electrode(2, 1)
    setattr(bo, option, value)
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.1))
    sim.set_observer(bo)
    with pytest.raises(ValueError, match="slab requires dense"):
        sim.run(cell(), 0)


def test_predict_metalwalls_history():
    history = ChargeASPC(order=5)
    # MetalWalls c8ad175d electrode_charge.F90, B1 through B6, newest first.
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


def test_predict_linear_and_quadratic():
    history = ChargeASPC()
    assert history.order == 2
    assert [history.coefficient(k) for k in range(3)] == [0.5, -2, 2.5]
    for n in range(3):
        history.record([n, n * n])
    np.testing.assert_allclose(history.predict(), [3, 8], atol=1e-12, rtol=0)
