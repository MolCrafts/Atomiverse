"""MetalWalls JOSS 5, 2373 (2020), eq. 6, at fixed charge."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse import Evaluate
from atomiverse.md import ChargingWork, FixEfield, MD
from atomiverse.md.integrator import VelocityVerlet


def _frame(types, charges, omit=None):
    n = len(types)
    atoms = molpy.Block()
    atoms.insert("x", np.arange(n, dtype=float) % 4)
    atoms.insert("z", (np.arange(n) // 4) * 10.0)
    for key in ("y", "vx", "vy", "vz"):
        atoms.insert(key, np.zeros(n))
    atoms.insert("mass", np.full(n, 12.011))
    if omit != "type_id":
        atoms.insert("type_id", np.array(types, dtype=np.uint32))
    if omit != "charge":
        atoms.insert("charge", np.array(charges, dtype=float))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.mark.parametrize(
    "types, charges, volts, expected",
    [
        ([1] * 4 + [2] * 4, [0.1] * 4 + [-0.1] * 4, [0.5, -0.5], -0.4),
        ([1, 2, 3], [0.25, -0.5, 3.0], [0.75, -0.25], -0.3125),
        ([3], [3.0], [0.75, -0.25], 0.0),
    ],
)
@pytest.mark.parametrize("driver", [MD, Evaluate])
def test_run_books_current_charges(types, charges, volts, expected, driver):
    frame = _frame(types, charges)
    work = ChargingWork(electrode_types=[1, 2], potential_V=volts)
    simulation = driver(device="cpu", units="metal")
    if driver is MD:
        simulation.set_integrator(VelocityVerlet(0.001))
    simulation.set_evaluator(work)
    for _ in range(2):
        if driver is MD:
            simulation.run(frame, 0)
        else:
            simulation.run(frame)
        for value in (frame.meta["energy"], frame.meta["energy_charging_work"], work.last_work):
            assert value == pytest.approx(expected, abs=1e-12, rel=0)


def test_run_preserves_field_force_and_adds_energy():
    frames = [_frame([1, 2], [0.25, -0.5]) for _ in range(2)]
    for i, frame in enumerate(frames):
        md = MD(device="cpu", units="metal").set_integrator(VelocityVerlet(0.001))
        md.set_evaluator(FixEfield(0.2, -0.1, 0.05))
        if i:
            md.set_evaluator(ChargingWork([1, 2], [0.75, -0.25]))
        md.run(frame, 0)
    field, both = frames
    assert both.meta["energy"] - field.meta["energy"] == pytest.approx(-0.3125, abs=1e-12, rel=0)
    for key in ("fx", "fy", "fz"):
        assert np.any(np.asarray(field["atoms"][key]))
        np.testing.assert_array_equal(both["atoms"][key], field["atoms"][key])


@pytest.mark.parametrize("types, error", [([1], "equal length"), ([1, 1], "duplicate")])
def test_constructor_rejects_invalid_mapping(types, error):
    with pytest.raises(ValueError, match=error):
        ChargingWork(types, [0.5, -0.5])


@pytest.mark.parametrize("column", ["type_id", "charge"])
def test_run_requires_columns(column):
    md = MD(device="cpu", units="metal").set_integrator(VelocityVerlet(0.001))
    md.set_evaluator(ChargingWork([1], [0.5]))
    with pytest.raises(RuntimeError, match=column):
        md.run(_frame([1], [0.1], omit=column), 0)


def test_run_checks_active_units():
    md = MD(device="cpu", units="metal").set_integrator(VelocityVerlet(0.001))
    md.set_evaluator(ChargingWork([1], [0.5]))
    md.set_units("real")
    with pytest.raises(ValueError, match="metal"):
        md.run(_frame([1], [0.1]), 0)


def test_evaluate_checks_charging_work_inputs():
    evaluation = Evaluate(device="cpu", units="metal")
    evaluation.set_evaluator(ChargingWork([1], [0.5]))
    for column in ("type_id", "charge"):
        with pytest.raises(RuntimeError, match=column):
            evaluation.run(_frame([1], [0.1], omit=column))
    evaluation.set_units("real")
    with pytest.raises(ValueError, match="metal"):
        evaluation.run(_frame([1], [0.1]))
