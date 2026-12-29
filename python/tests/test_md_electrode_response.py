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
    bo.add_electrode(1, 0)
    bo.add_electrode(2, 1, 1.5)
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
        assert pytest.approx(0, abs=1e-12) == corr.C0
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
    "second_type, error, message",
    [
        (9, RuntimeError, "electrode type 9"),
        (1, ValueError, "duplicate electrode type 1"),
    ],
)
def test_run_requires_distinct_present_electrode_types(fixed_charge, second_type, error, message):
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    bo = ConstPotBO(1)
    bo.add_electrode(1, 0)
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
    bo = ConstPotBO(1)
    bo.add_electrode(1, 0)
    sim.set_observer(bo)
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(cell(False), 0)


def test_registration_rejects_other_device():
    sim = MD(units="metal")
    sim._device = "cuda"  # exercise the Python device guard without a GPU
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


def test_set_neutrality_accepts_named_modes():
    bo = ConstPotBO(2)
    assert bo.neutrality == "electrodes"
    for mode in ("none", "system", "electrodes"):
        bo.set_neutrality(mode)
        assert bo.neutrality == mode
    with pytest.raises(ValueError, match="neutrality"):
        bo.set_neutrality("ions")


def test_add_electrode_charge_with_fixed_potential():
    bo = ConstPotBO(2)
    bo.add_electrode_charge(type=2, q_total=0.25)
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
        bo.add_electrode_charge(1, 0.25)
        bo.add_electrode(1, 1)
    else:
        bo.add_electrode(1, 1)
        bo.add_electrode_charge(1, 0.25)
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.set_observer(bo)
    with pytest.raises(ValueError, match=r"duplicate electrode type 1.*register each type once"):
        sim.run(cell(), 0)
