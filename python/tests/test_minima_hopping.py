"""Minima hopping binding and validation."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER", "ATV_BUILD_MD")

import atomiverse as atv
from atomiverse.minimizer import MinimaHopping


def test_constructor_and_read_only_state():
    assert atv.minimizer.MinimaHopping is MinimaHopping
    with pytest.raises(TypeError, match="CPU Minimize"):
        MinimaHopping(None, 0.001, 1, 1)
    with pytest.raises(ValueError, match="positive"):
        MinimaHopping(atv.minimizer.Minimize(), 0, 1, 1)
    search = MinimaHopping(atv.minimizer.Minimize(), 0.001, 1, 1)
    with pytest.raises(AttributeError):
        search.threshold = 0


def test_run_requires_complete_schedule(argon_frame):
    search = MinimaHopping(atv.minimizer.Minimize(), 0.001, 1, 1)
    with pytest.raises(ValueError, match="one velocity Frame"):
        search.run(argon_frame, 1, [])


def test_run_isolated_lj_pair_keeps_open_coordinates():
    import molpy
    import numpy as np
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials.pair import LJCut

    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    x = np.array([-1.0, 1.0]) * (3.4 * 2 ** (1 / 6) / 2)
    atoms.insert("x", x.copy())
    for axis in ("y", "z", "vx", "vy", "vz"):
        atoms.insert(axis, np.zeros(2))
    atoms.insert("mass", np.full(2, 39.948))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    frame["atoms"] = atoms

    local = atv.minimizer.Minimize(units="metal")
    local.set_neighbor(NeighborList(4.8, 0.5))
    local.set_evaluator(LJCut(0.0104, 3.4, 4.8, energy_shift=False))
    local.set_optimizer(atv.minimizer.LBFGS(memory=5, alpha0=1.0, max_ls=40))
    local.add_criterion(atv.minimizer.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
    search = MinimaHopping(local, 0.002, 0.0001, 0.1)
    search.run(frame, 1)
    assert search.outcome == "returned"
    assert search.last_trial_energy == pytest.approx(-0.0104, abs=1e-12)
    assert frame.box is None
    np.testing.assert_allclose(frame["atoms"]["x"], x, atol=1e-12, rtol=0)
