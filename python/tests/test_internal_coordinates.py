"""Registration and ownership of the local Wilson optimizer."""

import gc

import pytest

import atomiverse as atv
from atomiverse.minimizer import InternalCoordinates


def test_constructor_defaults_and_counter():
    assert atv.minimizer.InternalCoordinates is InternalCoordinates
    optimizer = InternalCoordinates()
    assert optimizer.inner_iterations == 0
    with pytest.raises(AttributeError):
        optimizer.inner_iterations = 1


@pytest.mark.parametrize(
    "inverse, cap", [(0, 1), (1, -1), (float("inf"), 1), (1, float("nan"))]
)
def test_constructor_rejects_invalid_metric(inverse, cap):
    with pytest.raises(ValueError, match="finite positive"):
        InternalCoordinates(inverse_curvature=inverse, max_step=cap)


def test_set_optimizer_preserves_first_registration(bonded_frame):
    opt = atv.minimizer.Minimize(units="lj")
    optimizer = InternalCoordinates()
    opt.set_optimizer(optimizer)
    with pytest.raises(ValueError, match="already configured"):
        opt.set_optimizer(atv.minimizer.LBFGS())
    opt.set_evaluator(atv.potentials.bond.Harmonic([0.5], [1.2]))
    opt.run(bonded_frame, 1)
    assert optimizer.inner_iterations > 0


def test_run_keeps_temporary_alive_and_freezes_configuration(bonded_frame):
    opt = atv.minimizer.Minimize(units="lj")
    opt.set_optimizer(InternalCoordinates())
    opt.set_evaluator(atv.potentials.bond.Harmonic([0.5], [1.2]))
    gc.collect()
    assert opt.run(bonded_frame, 1).iterations == 1
    energy = bonded_frame.meta["energy"]
    with pytest.raises(RuntimeError, match="already run"):
        opt.set_optimizer(InternalCoordinates())
    assert opt.run(bonded_frame, 1).iterations == 1
    assert bonded_frame.meta["energy"] < energy
