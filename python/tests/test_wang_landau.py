"""MC policy selection and lifetime of Python snapshots."""

import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MC", "ATV_BUILD_POTENTIALS")

import atomiverse as atv


def test_set_wang_landau_replacement_and_invalid_schedule():
    mc = atv.montecarlo.MC(seed=7)
    mc.set_wang_landau(-1, 1, 2)
    with pytest.raises(ValueError, match="terminal"):
        mc.set_wang_landau(0, 2, 1, terminal=1)
    assert mc.wang_landau_log_dos == [0, 0]
    assert mc.wang_landau_current_bin == -1
    mc.set_nvt(1)
    with pytest.raises(RuntimeError, match="WangLandau"):
        _ = mc.wang_landau_histogram


def test_run_continues_estimate_and_returns_independent_snapshots(argon_frame):
    mc = atv.montecarlo.MC(seed=7, units="lj")
    mc.set_wang_landau(-1, 1, 1, interval=2, terminal=0.5)
    mc.set_neighbor(atv.neighbor.NeighborList(2, 0.2))
    mc.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2))
    mc.set_mover(atv.montecarlo.TranslateMove(0.01))
    mc.run(argon_frame, 1)
    hist = mc.wang_landau_histogram
    log_dos = mc.wang_landau_log_dos
    assert not mc.wang_landau_complete
    mc.run(argon_frame, 1)
    assert hist == [1] and log_dos == [1]
    assert mc.wang_landau_histogram == [0]
    assert mc.wang_landau_log_dos == [2]
    assert mc.wang_landau_log_factor == 0.5
    assert mc.wang_landau_refinements == 1
    assert mc.wang_landau_complete
    with pytest.raises(RuntimeError, match="already run"):
        mc.set_wang_landau(-1, 1, 2)
