"""Public registration of periodic point-charge multipoles."""

import pytest
from _domains import built, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as av
from atomiverse.longrange import PeriodicFMM


def test_periodic_fmm_registration():
    assert av.PeriodicFMM is PeriodicFMM
    evaluator = PeriodicFMM(order=30, shells=4, special=[0, 0, 0.5], leaf_capacity=64)
    assert evaluator.device == "cpu"
    for driver in [av.Evaluate] + ([av.MD] if built("ATV_BUILD_MD") else []):
        simulation = driver(units="lj")
        assert simulation.set_evaluator(evaluator) is simulation


def test_periodic_fmm_rejects_empty_leaves():
    with pytest.raises(ValueError, match="capacity"):
        PeriodicFMM(leaf_capacity=0)
