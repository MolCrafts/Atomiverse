"""Fixed-cell projected minimization through the public CPU driver."""

import gc
import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as atv

RIGHT = math.pi / 2


@pytest.mark.parametrize(
    "component, settings",
    [
        (
            atv.minimizer.ProjectedGradient,
            {
                "targets": {2: 2.0},
                "angle_targets": {1: RIGHT},
                "scale": 0.3,
                "max_step": 0.4,
                "tolerance": 1e-9,
                "projections": 8,
                "trials": 5,
            },
        ),
        (atv.minimizer.DistanceConverged, {"force": 1e-7, "tolerance": 1e-8}),
    ],
)
def test_constructor_exposes_read_only_settings(component, settings):
    instance = component(**settings)
    for name, value in settings.items():
        assert getattr(instance, name) == value
        with pytest.raises(AttributeError):
            setattr(instance, name, value)


def test_target_maps_are_independent_copies():
    step = atv.minimizer.ProjectedGradient({2: 2.0}, angle_targets={1: RIGHT})
    step.targets.clear()
    step.angle_targets[1] = 0.5
    assert step.targets == {2: 2.0}
    assert step.angle_targets == {1: RIGHT}


@pytest.mark.parametrize("target", [0, -1, math.pi, math.inf, math.nan])
def test_constructor_rejects_invalid_bends(target):
    with pytest.raises(ValueError, match="radians"):
        atv.minimizer.ProjectedGradient(angle_targets={1: target})


def test_constructor_requires_valid_selection_and_thresholds():
    with pytest.raises(ValueError, match="constraint targets"):
        atv.minimizer.ProjectedGradient()
    with pytest.raises(ValueError, match="angle types"):
        atv.minimizer.ProjectedGradient(angle_targets={-1: RIGHT})
    with pytest.raises(ValueError, match="distances"):
        atv.minimizer.ProjectedGradient({1: 0}, angle_targets={1: RIGHT})
    with pytest.raises(ValueError, match="positive force"):
        atv.minimizer.DistanceConverged(force=0)


@pytest.mark.parametrize("mixed", [False, True])
def test_run_zero_steps_retains_components_and_returns_strained_physical_forces(mixed):
    # Virtual work for V = sum K*(q-q0)^2, eV, angstroms and radians.
    # At the two right angles dV/dtheta = 1/2 and -1/2, and dV/dr_BC = 1
    # in the chain. F = -sum (dV/dq)*grad(q) includes no constraint force.
    n = 4 if mixed else 3
    expected = (
        [[0.5, 0, 0], [0.5, -0.5, 0], [-4 / 3, 0.5, 0], [1 / 3, 0, 0]]
        if mixed
        else [[0.5, 0, 0], [-0.5, -0.25, 0], [0, 0.25, 0]]
    )
    opt = atv.minimizer.Minimize(units="metal", device="cpu")
    opt.set_optimizer(
        atv.minimizer.ProjectedGradient(
            {2: 2.0} if mixed else {}, angle_targets={1: RIGHT, 2: RIGHT} if mixed else {1: RIGHT}
        )
    )
    opt.add_criterion(atv.minimizer.DistanceConverged())
    opt.set_evaluator(atv.potentials.bond.Harmonic([0, 2, 2, 2], [0, 1, 1.75 if mixed else 2, 1.5]))
    opt.set_evaluator(atv.potentials.angle.Harmonic([0, 1, 2], [0, RIGHT - 0.25, RIGHT + 0.125]))
    gc.collect()
    for shift in (1.0, 5.0):
        frame = molpy.Frame()
        frame.box = molpy.Box.cube(32)
        frame.meta["units_style"] = "metal"
        xyz = np.array([[0, 1, 0], [0, 0, 0], [2, 0, 0], [2, 1.5, 0]])[:n] + shift
        atoms = molpy.Block()
        for axis, values in zip("xyz", xyz.T, strict=True):
            atoms.insert(axis, values.copy())
        atoms.insert("mass", np.full(n, 12.0))
        frame["atoms"] = atoms
        for name, labels in (("bonds", "ij"), ("angles", "ijk")):
            block = molpy.Block()
            rows = np.arange(n - len(labels) + 1, dtype=np.uint32)
            for offset, label in enumerate(labels):
                block.insert("atom" + label, rows + offset)
            block.insert("type_id", rows + 1)
            frame[name] = block
        assert opt.run(frame, 0).iterations == 0
        assert frame.meta["energy"] == pytest.approx(7 / 32 if mixed else 1 / 16, rel=1e-12, abs=0)
        force = np.column_stack([frame["atoms"]["f" + a] for a in "xyz"])
        np.testing.assert_allclose(force, expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(RuntimeError, match="add_criterion"):
        opt.add_criterion(atv.minimizer.DistanceConverged())
