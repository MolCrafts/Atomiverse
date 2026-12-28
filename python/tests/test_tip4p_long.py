"""Local split evaluator contracts for implicit TIP4P."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE")

import atomiverse as atv
from atomiverse import longrange


def test_pair_reach_and_required_partner():
    pair = atv.potentials.pair.LJCutTip4pLong(1, 2, 0.15, 0.9572, 1.8, 1, 3, 5, 6, 0.4)
    assert pair.neighbor_cutoff() == pytest.approx(6.3)
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(6.3, 0.1))
    driver.set_evaluator(pair)
    with pytest.raises(RuntimeError, match="reciprocal-space partner"):
        driver.build()


def test_build_rejects_different_site_geometry():
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(6.3, 0.1))
    driver.set_evaluator(
        atv.potentials.pair.LJCutTip4pLong(1, 2, 0.15, 0.9572, 1.8, 1, 3, 5, 6, 0.4)
    )
    other = atv.potentials.pair.LJCutTip4pLong(1, 2, 0.1, 0.9572, 1.8, 1, 3, 5, 6, 0.4)
    driver.set_evaluator(longrange.KSpacePPPMTip4p(other, [16] * 3))
    with pytest.raises(RuntimeError, match="charge site mismatch"):
        driver.build()


def test_md_run_requires_charges_for_borrowed_terms():
    import molpy

    driver = atv.md.MD(dt=0.001, device="cpu", units="lj")
    pair = atv.potentials.pair.LJCutTip4pLong(1, 2, 0.15, 0.9572, 1.8, 1, 3, 5, 6, 0.4)
    driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff(), 0.1))
    driver.set_evaluator(pair)
    driver.set_evaluator(longrange.KSpacePPPMTip4p(pair, [16] * 3))
    del pair
    with pytest.raises(RuntimeError, match="requires charges"):
        driver.run(molpy.Frame(), 0)
