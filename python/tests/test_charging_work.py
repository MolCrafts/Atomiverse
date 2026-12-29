"""MetalWalls JOSS 5, 2373 (2020), eq. 6, at fixed charge."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import tolerance

skip_module_unless("ATV_BUILD_MD")

from atomiverse import Evaluate
from atomiverse._binding import _cpp
from atomiverse.md import MD, ChargingWork, FixEfield
from atomiverse.md.integrator import VelocityVerlet

DEVICES = ["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def _frame(types, charges, omit=None, order=None):
    n = len(types)
    atoms = molpy.Block()
    if order is None:
        order = np.arange(n)
    atoms.insert("tag", (order + 1).astype(np.int32))
    atoms.insert("x", order.astype(float) % 4)
    atoms.insert("z", (order // 4) * 10.0)
    for key in ("y", "vx", "vy", "vz"):
        atoms.insert(key, np.zeros(n))
    atoms.insert("mass", np.full(n, 12.011))
    if omit != "type_id":
        atoms.insert("type_id", np.array(types, dtype=np.uint32)[order])
    if omit != "charge":
        atoms.insert("charge", np.array(charges, dtype=float)[order])
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.fixture(params=[MD, Evaluate])
def local_run(request, device):
    simulation = request.param(device=device, units="metal")
    if request.param is MD:
        simulation.set_integrator(VelocityVerlet(0.001))
        return simulation, (0,)
    return simulation, ()


@pytest.mark.parametrize(
    "types, charges, volts, expected",
    [
        ([1] * 4 + [2] * 4, [0.1] * 4 + [-0.1] * 4, [0.5, -0.5], -0.4),
        ([1] * 4 + [2] * 4, [0.1] * 4 + [-0.1] * 4, [-0.5, 0.5], 0.4),
        ([1] * 4 + [2] * 4, [0.1] * 4 + [-0.1] * 4, [2.5, 1.5], -0.4),
        ([1, 2, 3], [0.25, -0.5, 0.25], [2.75, 1.75], 0.1875),
        ([1, 2, 3], [0.25, -0.5, 3.0], [0.75, -0.25], -0.3125),
        ([3], [3.0], [0.75, -0.25], 0.0),
    ],
)
def test_run_books_current_charges(types, charges, volts, expected, local_run, device):
    frame = _frame(types, charges)
    work = ChargingWork(electrode_types=[1, 2], potential_V=volts, device=device)
    assert work.device == device
    simulation, steps = local_run
    simulation.set_evaluator(work)
    # E = -sum q V rounds each charge once.
    bound = tolerance(device, 1e-12, np.abs(charges).sum() * np.abs(volts).max())
    for _ in range(2):
        simulation.run(frame, *steps)
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][key], 0)
        np.testing.assert_array_equal(frame.meta["stress"], 0)
        for value in (frame.meta["energy"], frame.meta["energy_charging_work"], work.last_work):
            assert value == pytest.approx(expected, abs=bound, rel=0)


def test_run_preserves_field_force_and_adds_energy(device):
    frames = [_frame([1, 2], [0.25, -0.5]) for _ in range(2)]
    for i, frame in enumerate(frames):
        md = MD(device=device, units="metal").set_integrator(VelocityVerlet(0.001))
        md.set_evaluator(FixEfield(0.2, -0.1, 0.05))
        if i:
            md.set_evaluator(ChargingWork([1, 2], [0.75, -0.25], device=device))
        md.run(frame, 0)
    field, both = frames
    np.testing.assert_array_equal(both.meta["stress"], field.meta["stress"])
    assert both.meta["energy"] - field.meta["energy"] == pytest.approx(-0.3125, abs=1e-12, rel=0)
    for key in ("fx", "fy", "fz"):
        assert np.any(np.asarray(field["atoms"][key]))
        np.testing.assert_array_equal(both["atoms"][key], field["atoms"][key])


@pytest.mark.parametrize("types, error", [([1], "equal length"), ([1, 1], "duplicate")])
def test_constructor_rejects_invalid_mapping(types, error, device):
    with pytest.raises(ValueError, match=error):
        ChargingWork(types, [0.5, -0.5], device=device)


@pytest.mark.parametrize("column", ["type_id", "charge"])
def test_run_requires_columns(local_run, column, device):
    simulation, steps = local_run
    simulation.set_evaluator(ChargingWork([1], [0.5], device=device))
    with pytest.raises(RuntimeError, match=column):
        simulation.run(_frame([1], [0.1], omit=column), *steps)


def test_run_checks_active_units(local_run, device):
    simulation, steps = local_run
    simulation.set_evaluator(ChargingWork([1], [0.5], device=device))
    simulation.set_units("real")
    with pytest.raises(ValueError, match="metal"):
        simulation.run(_frame([1], [0.1]), *steps)


def test_run_reads_edited_charges(local_run, device):
    simulation, steps = local_run
    frame = _frame([1], [0.25])
    work = ChargingWork([1], [0.5], device=device)
    simulation.set_evaluator(work)
    simulation.run(frame, *steps)
    assert work.last_work == -0.125
    frame["atoms"]["charge"] = np.array([-0.5])
    simulation.run(frame, *steps)
    assert work.last_work == frame.meta["energy"] == frame.meta["energy_charging_work"] == 0.25


def test_run_reduces_partial_block_across_devices():
    # 256 neutral quartets plus one extra atom on the positive plate.
    types = [7, 2, 11, 99] * 256 + [7]
    charges = [0.25, -0.5, 0.125, 0.125] * 256 + [0.25]
    results = []
    for backend in DEVICES:
        frame = _frame(types, charges)
        frame.box = molpy.Box.cube(2600.0)
        work = ChargingWork([7, 2, 11], [0.75, -0.25, 2.0], device=backend)
        evaluation = Evaluate(device=backend, units="metal")
        evaluation.set_evaluator(work)
        evaluation.run(frame)
        results.append([work.last_work, frame.meta["energy"], frame.meta["energy_charging_work"]])
    np.testing.assert_array_equal(results[0], -0.5625 * 256 - 0.1875)
    np.testing.assert_array_equal(results[-1], results[0])


def test_run_permuted_groups_preserve_field_by_tag():
    baseline = None
    for backend in DEVICES:
        for order in (np.arange(4), np.array([3, 2, 0, 1])):
            for include_work in (False, True):
                frame = _frame([7, 2, 11, 99], [0.25, -0.5, 0.125, 0.125], order=order)
                md = MD(device=backend, units="metal", dt=0.001)
                md.set_evaluator(FixEfield(0.2, -0.1, 0.05))
                work = ChargingWork([7, 2, 11], [0.75, -0.25, 2.0], device=backend)
                if include_work:
                    md.set_evaluator(work)
                md.run(frame, 2)
                atoms = frame["atoms"]
                forces = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
                np.testing.assert_array_equal(np.sort(atoms["tag"]), [1, 2, 3, 4])
                forces = forces[np.argsort(atoms["tag"])]
                stress = frame.meta["stress"]
                energy = frame.meta["energy"]
                if not include_work:
                    control = forces, stress, energy
                    continue
                assert work.last_work == frame.meta["energy_charging_work"] == -0.5625
                assert energy - control[2] == pytest.approx(-0.5625, abs=1e-12, rel=0)
                np.testing.assert_array_equal(forces, control[0])
                np.testing.assert_array_equal(stress, control[1])
                result = np.r_[forces.ravel(), stress, energy]
                if baseline is None:
                    baseline = result
                # The field energy and virial sum q E x over the unwrapped positions.
                bound = tolerance(backend, 0.0, np.abs([0.25, -0.5, 0.125, 0.125]).sum() * 0.2 * 20.0, "integration")
                np.testing.assert_allclose(result, baseline, rtol=1e-9, atol=bound, equal_nan=False)


if hasattr(_cpp, "_CudaMD"):

    def test_set_evaluator_requires_matching_device(local_run, device):
        simulation, _ = local_run
        other = "cpu" if device == "cuda" else "cuda"
        with pytest.raises(ValueError, match="same device"):
            simulation.set_evaluator(ChargingWork([1], [0.5], device=other))
