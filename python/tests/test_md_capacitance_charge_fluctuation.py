"""Local MD registration and lifetime of running charge moments."""

import gc
import math

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse.md import CapacitanceChargeFluctuation
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut
from test_md_electrode_charge import cell


@pytest.mark.parametrize(
    "types, temperature, message",
    [([], 300, "at least one"), ([1, 1], 300, "distinct"), ([1], 0, "temperature_K")],
)
def test_constructor_rejects_invalid_parameters(types, temperature, message):
    with pytest.raises(ValueError, match=message):
        CapacitanceChargeFluctuation(types, temperature)


def test_set_observer_rejects_duplicate_and_wrong_device():
    obs = CapacitanceChargeFluctuation([1], 300)
    sim = MD(units="metal").set_observer(obs)
    with pytest.raises(ValueError, match="already registered"):
        sim.set_observer(obs)
    sim.device = "cuda"
    with pytest.raises(ValueError, match="device"):
        sim.set_observer(obs)


@pytest.mark.parametrize("column", ["charge", "type_id"])
def test_run_requires_observer_inputs(column):
    sim = MD(units="metal").set_observer(CapacitanceChargeFluctuation([1], 300))
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_neighbor(NeighborList(3.0, 0.3))
    sim.set_evaluator(LJCut(0.01, 1.0, 3.0))
    with pytest.raises(RuntimeError, match=f"CapacitanceChargeFluctuation.*{column}"):
        sim.run(cell([1], [0.0], omit=column), 1)


def test_set_observer_keeps_temporary_alive_without_integral():
    frame = cell([1], [0.25])
    sim = MD(units="metal").set_observer(CapacitanceChargeFluctuation([1], 300))
    gc.collect()
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.run(frame, 1)
    assert list(frame.meta["electrode_charge"]) == [0.25, 0, 0]
    assert frame.meta["capacitance_diff"] == 0
    assert "capacitance_integral" not in frame.meta


def test_reset_clears_history_and_preserves_registration():
    frame = cell([1, 2], [0.5, -0.5])
    obs = CapacitanceChargeFluctuation(
        electrode_types=[2, 1], temperature_K=300, delta_psi_V=2
    )
    sim = MD(units="metal").set_observer(obs)
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.run(frame, 0)
    assert obs.n_samples == 0
    sim.run(frame, 2)
    frame["atoms"].insert("charge", np.array([0.25, -0.25]))
    sim.run(frame, 2)
    assert obs.n_samples == 4
    assert obs.mean_charge == -0.375
    assert obs.charge_variance == 0.015625
    assert obs.integral_capacitance == -0.1875
    assert obs.differential_capacitance > 0
    obs.reset()
    assert obs.n_samples == obs.mean_charge == obs.charge_variance == 0
    assert obs.differential_capacitance == obs.total_charge(0) == 0
    assert math.isnan(obs.integral_capacitance)
    assert (obs.temperature, obs.delta_psi) == (300, 2)
    assert [obs.electrode_type(i) for i in range(obs.n_electrodes)] == [2, 1]
    for getter in (obs.total_charge, obs.electrode_type):
        with pytest.raises(IndexError):
            getter(2)
    sim.run(frame, 1)
    assert obs.n_samples == 1
    assert obs.mean_charge == -0.25


def test_run_resolves_small_fluctuations_and_constant_charge_after_reset():
    delta = 2.0**-28
    frame = cell([1], [16.0 - delta])
    obs = CapacitanceChargeFluctuation([1], 300)
    sim = MD(units="metal").set_observer(obs)
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.run(frame, 1)
    frame["atoms"].insert("charge", np.array([16.0 + delta]))
    sim.run(frame, 1)
    assert obs.mean_charge == 16.0
    assert obs.charge_variance == delta**2
    assert frame.meta["capacitance_diff"] == obs.differential_capacitance > 0

    obs.reset()
    frame["atoms"].insert("charge", np.array([10.1]))
    sim.run(frame, 10000)
    assert obs.n_samples == 10000
    assert obs.mean_charge == 10.1
    assert obs.charge_variance == 0
    assert frame.meta["capacitance_diff"] == obs.differential_capacitance == 0
