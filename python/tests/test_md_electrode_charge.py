"""Ordered end-of-step electrode totals without a constant-potential solver."""

import gc
import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse import units
from atomiverse.md import ElectrodeChargeObserver
from atomiverse._binding import _cpp

devices = pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet


def cell(types, charges, omit=None):
    atoms = molpy.Block()
    n = len(types)
    for axis in "xy":
        atoms.insert(axis, np.full(n, 20.0))
    atoms.insert("z", np.arange(n, dtype=float) + 10)
    atoms.insert("mass", np.ones(n))
    if omit != "type_id":
        atoms.insert("type_id", np.array(types, dtype=np.uint32))
    if omit != "charge":
        atoms.insert("charge", np.array(charges))
    frame = molpy.Frame()
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    units.annotate(frame, "metal")
    return frame


@devices
def test_run_replaces_totals_and_preserves_inputs(device):
    types = [3, 8, 4, 2, 7, 3, 1]
    charges = [0.2, -1.0, 0.6, -0.4, 0.1, -0.3, 0.8]
    frame = cell(types, charges)
    order = [7, 2, 9, 1, 3, 4]
    obs = ElectrodeChargeObserver(electrode_types=order, device=device)
    assert obs.n_electrodes == len(order)
    assert [obs.electrode_type(i) for i in range(obs.n_electrodes)] == order
    sim = MD(device=device, units="metal").set_observer(obs)
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    for step in range(3):
        if step == 2:
            charges = [-q for q in charges]
            frame["atoms"].insert("charge", np.array(charges))
        sim.run(frame, 1)
        expected = [
            math.fsum(q for t, q in zip(types, charges) if t == group)
            for group in order
        ]
        assert obs.total_charges == pytest.approx(expected, rel=0, abs=1e-12)
        assert [obs.total_charge(i) for i in range(obs.n_electrodes)] == pytest.approx(
            expected, rel=0, abs=1e-12
        )
        assert frame.meta["electrode_charge"] == pytest.approx(
            expected[:3], rel=0, abs=1e-12
        )
        np.testing.assert_array_equal(frame["atoms"]["charge"], charges)
        np.testing.assert_array_equal(frame["atoms"]["type_id"], types)
        if step == 0:
            snapshot = obs.total_charges
    assert snapshot[3] == 0.8


@devices
def test_set_observer_keeps_temporary_alive(device):
    sim = MD(device=device, units="metal").set_observer(ElectrodeChargeObserver([2], device=device))
    gc.collect()
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    frame = cell([2, 1], [0.5, -0.5])
    sim.run(frame, 1)
    assert list(frame.meta["electrode_charge"]) == [0.5, 0.0, 0.0]


@pytest.mark.parametrize("column", ["charge", "type_id"])
@devices
def test_run_requires_columns_without_coulomb_evaluator(device, column):
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials.pair import LJCut

    sim = MD(device=device, units="metal").set_observer(ElectrodeChargeObserver([1], device=device))
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_neighbor(NeighborList(3.0, 0.3))
    sim.set_evaluator(LJCut(0.01, 1.0, 3.0))
    with pytest.raises(RuntimeError, match=f"ElectrodeChargeObserver.*{column}") as exc:
        sim.run(cell([1], [0.0], omit=column), 1)
    if column == "charge":
        assert "Frame's source units" in str(exc.value)


@devices
def test_invalid_requests(device):
    with pytest.raises(ValueError, match="nonnegative"):
        ElectrodeChargeObserver([1], device=device, capture_every=-1)
    with pytest.raises(ValueError, match="at least one"):
        ElectrodeChargeObserver([], device=device)
    with pytest.raises(ValueError, match="distinct"):
        ElectrodeChargeObserver([1, 1], device=device)
    obs = ElectrodeChargeObserver([1], device=device)
    for getter in (obs.electrode_type, obs.total_charge):
        with pytest.raises(IndexError):
            getter(1)
    sim = MD(device=device, units="metal").set_observer(obs)
    with pytest.raises(ValueError, match="already registered"):
        sim.set_observer(obs)


@devices
def test_run_keeps_independent_totals_and_writes_last_prefix_in_source_units(device):
    frame = cell([1, 2, 1], [0.25, -0.75, 0.5])
    first = ElectrodeChargeObserver([1, 3, 2], device=device)
    last = ElectrodeChargeObserver([2], device=device)
    sim = MD(device=device, units="si").set_observer(first).set_observer(last)
    sim.set_integrator(VelocityVerlet(1e-16))
    sim.set_evaluator(FixEfield(0, 0, 0))
    sim.run(frame, 0)
    assert "electrode_charge" not in frame.meta
    sim.run(frame, 1)
    charge = 0.75 * 1.602176634e-19
    assert first.total_charges == pytest.approx([charge, 0, -charge], rel=1e-12, abs=0)
    assert last.total_charge(0) == pytest.approx(-charge, rel=1e-12, abs=0)
    assert frame.meta["electrode_charge"] == pytest.approx(
        [-0.75, 0, 0], rel=1e-12, abs=0
    )


@devices
def test_run_keeps_history_on_same_frame_only(device):
    first = ElectrodeChargeObserver([2, 7, 1, 3], device=device, capture_every=2)
    second = ElectrodeChargeObserver([1, 2], device=device, capture_every=7)
    sim = MD(device=device, units="metal").set_observer(first).set_observer(second)
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    frame = cell([1, 2], [0.5, -0.25])
    sim.run(frame, 0)
    assert first.sample_steps == []
    sim.run(frame, 1)
    snapshot = first.sample_charges
    frame["atoms"].insert("charge", np.array([1.0, -0.5]))
    sim.run(frame, 0)
    sim.run(frame, 3)
    sim.run(frame, 5)
    assert first.sample_steps == [0, 2, 4, 6, 8]
    assert snapshot == [[-0.25, 0, 0.5, 0]]
    assert first.sample_charges == snapshot + [[-0.5, 0, 1, 0]] * 4
    assert second.sample_steps == [0, 7]
    assert second.sample_charges == [[0.5, -0.25], [1, -0.5]]
    sim.run(cell([1], [1.0]), 1)
    assert first.sample_steps == [0]
    assert first.sample_charges == [[0, 0, 1, 0]]


@devices
def test_capture_belongs_to_one_live_driver(device):
    first, second = (MD(device=device, units="metal") for _ in range(2))
    for sim in (first, second):
        sim.set_integrator(VelocityVerlet(0.1))
        sim.set_evaluator(FixEfield(0, 0, 0))
    obs = ElectrodeChargeObserver([1], device=device, capture_every=1)
    first.set_observer(obs)
    with pytest.raises(ValueError, match="already attached to another MD driver"):
        second.set_observer(obs)
    other = ElectrodeChargeObserver([1], device=device, capture_every=1)
    second.set_observer(other)
    frame = cell([1], [0.5])
    first.run(frame, 1)
    second.run(cell([1], [0.25]), 1)
    first.run(frame, 1)
    assert obs.sample_charges == [[0.5], [0.5]]
    assert other.sample_charges == [[0.25]]
    del first
    gc.collect()
    MD(device=device, units="metal").set_observer(obs)
