"""Constant-velocity COM tether registration and diagnostics."""

import gc

import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import MD, FixSmdCvel
from atomiverse.md.integrator import VelocityVerlet


def test_constructor_rejects_invalid_anchor():
    with pytest.raises(ValueError, match="axis"):
        FixSmdCvel(1, 0, (None, None, None))
    with pytest.raises(ValueError, match="finite"):
        FixSmdCvel(1, float("nan"), (1, 2, 3))


def test_set_evaluator_borrows_exclusively():
    pull = FixSmdCvel(K=2, velocity=-1, anchor=(0, None, 0), type_id=1)
    assert pull.device == "cpu"
    first = MD(device="cpu", units="lj")
    other = MD(device="cpu", units="lj")
    first.set_evaluator(pull)
    for driver in (first, other):
        with pytest.raises(ValueError, match="already attached"):
            driver.set_evaluator(pull)
    del first, driver
    gc.collect()
    other.set_evaluator(pull)


def test_run_setup_refresh_preserves_target(argon_frame):
    sim = MD(device="cpu", units="lj")
    sim.set_integrator(VelocityVerlet(0.01))
    pull = FixSmdCvel(2, 1, (-5, None, None), r0=1)
    sim.set_evaluator(pull)
    sim.run(argon_frame, 0)
    assert pull.last_energy == pytest.approx(1)
    assert pull.accumulated_work == pytest.approx(0.02)
    with pytest.raises(AttributeError):
        pull.next_target = 0
    target = pull.next_target
    atoms = argon_frame["atoms"]
    atoms["x"][:] += 0.25
    argon_frame["atoms"] = atoms
    sim.run(argon_frame, 0)
    assert pull.last_energy == pytest.approx(0.5625)
    assert pull.next_target == target
    assert pull.accumulated_work == pytest.approx(0.02)
    sim.run(argon_frame.copy(), 0)
    assert pull.last_energy == pytest.approx(1)
