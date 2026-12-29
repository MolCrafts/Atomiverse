"""Binding contracts for basin hopping."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as atv
from atomiverse.minimizer import BasinHopping


def test_constructor_exports_and_checks_local():
    assert atv.minimizer.BasinHopping is BasinHopping
    with pytest.raises(TypeError, match="CPU Minimize"):
        BasinHopping(None, 1, 1, 42, 50)
    with pytest.raises(ValueError, match="positive"):
        BasinHopping(atv.minimizer.Minimize(), 0, 1, 42, 50)


def test_run_retains_local_and_rejects_negative_budget(argon_frame):
    search = BasinHopping(atv.minimizer.Minimize(), 1, 1, 42, 50)
    with pytest.raises(ValueError, match="nonnegative"):
        search.run(argon_frame, -1)
    with pytest.raises(AttributeError):
        search.attempts = 1


def test_run_rejects_cell_optimizer(argon_frame):
    local = atv.minimizer.Minimize()
    local.set_optimizer(atv.minimizer.IsotropicCellRelax(P_target=0.0))
    local.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    local.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    with pytest.raises(ValueError, match="fixed-cell"):
        BasinHopping(local, 1, 1, 42, 50).run(argon_frame, 0)
