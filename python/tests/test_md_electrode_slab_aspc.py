"""Physical charge prediction in globally neutral open-z cells."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
import atomiverse as atv
from test_md_electrode_charge import cell


def _frame():
    frame = cell([1, 2, 3], [0.0, 0.0, 0.3])
    frame.box = molpy.Box.from_lengths_tilts([6, 6, 18], [0, 0, 0])
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([42, 17, 91], dtype=np.int32))
    for key, values in zip("xyz", [[1, 1, 1], [2, 2, 2], [2, 6, 2.5]], strict=True):
        atoms.insert(key, np.array(values, dtype=float))
    return frame


def _trajectory(speed):
    bo = atv.md.ConstPotBO(1.4, 0.5, 10, 1e-20)
    bo.add_electrode(1, 0)
    bo.add_electrode(2, 0)
    bo.set_solver("cg")
    bo.set_convergence(1e-13)
    bo.set_predictor(2)
    md = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.01))
    for type_id, velocity in enumerate((0, 0, speed), 1):
        md.set_observer(atv.md.FixMove(0, 0, velocity, type_id, 0.01))
    md.set_observer(bo)
    return md, bo


def test_last_slab_guess_returns_read_only_copy_in_tag_order():
    frame = _frame()
    md, bo = _trajectory(12.5)
    md.run(frame, 0)
    assert bo.predictor_order == 2 and bo.solver == "cg"
    assert bo.predictor_history_size == 0 and not bo.last_used_predictor
    assert bo.last_slab_guess == []
    with pytest.raises(AttributeError):
        bo.last_slab_guess = []

    md.run(frame, 4)
    assert bo.last_used_predictor and bo.predictor_history_size == 4
    assert bo.last_iters > 0
    guess = bo.last_slab_guess
    # First warm guess in ConstPotBO.LaunchPredictsSlabChargesForMovingIon, tags 17 then 42.
    assert guess == pytest.approx([-0.05055080257200992, -0.2494491974279901], rel=1e-8, abs=0)
    guess.clear()
    assert len(bo.last_slab_guess) == 2
    iters = bo.last_iters
    bo.set_predictor(0)
    assert not bo.last_used_predictor and bo.last_slab_guess == []
    assert bo.predictor_history_size == 0 and bo.last_iters == iters


@pytest.mark.parametrize("restart", ["frame", "geometry", "charge"])
def test_run_stationary_slab_restarts_history(restart):
    frame = _frame()
    md, bo = _trajectory(0)
    md.run(frame, 4)
    assert bo.last_used_predictor and bo.last_iters == 0
    if restart == "frame":
        frame = _frame()
    elif restart == "geometry":
        frame["atoms"]["z"][2] += 0.25
    else:
        frame["atoms"]["charge"][2] = 0.4
    md.run(frame, 0)
    assert bo.predictor_history_size == 0 and bo.last_slab_guess == []
    md.run(frame, 3)
    assert bo.last_iters > 0 and not bo.last_used_predictor
    assert bo.predictor_history_size == 3
    md.run(frame, 1)
    assert bo.last_used_predictor and bo.last_iters == 0
