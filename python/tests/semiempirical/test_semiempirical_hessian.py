"""Finite-difference Hessians with semiempirical evaluators."""

from __future__ import annotations

import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _make_h2_frame


@needs("ATV_BUILD_VIB")
def test_hessian_uses_the_sto6g_overlaps_of_am1():
    """The curvature of H2 is the slope of the forces of the same method."""
    curvature = {}
    for sto6g in (False, True):
        method = atv.semiempirical.AM1(sto6g=sto6g)
        method.set_convergence(1e-11)
        driver = atv.vibration.Hessian()
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        driver.set_evaluator(method)
        curvature[sto6g] = driver.run(_make_h2_frame(0.74)).hessian[5, 5]
        slope = [method.calc_forces(_make_h2_frame(0.74 + shift))[1, 2] for shift in (-1e-3, 1e-3)]
        assert curvature[sto6g] == pytest.approx((slope[0] - slope[1]) / 2e-3, abs=1e-4)
    assert abs(curvature[True] - curvature[False]) > 1e-3  # eV/Å², far above the tolerance


@needs("ATV_BUILD_VIB")
@pytest.mark.parametrize("name", ["GFN0", "GFN1", "GFN2", "PM3"])
def test_hessian_accepts_the_method(name) -> None:
    method = getattr(atv.semiempirical, name)()
    driver = atv.vibration.Hessian()
    if name in ("GFN1", "GFN2", "PM3"):
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    elif name == "GFN0":
        driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))
    driver.set_evaluator(method)
    hessian = driver.run(_make_h2_frame(0.74)).hessian
    assert hessian.shape == (6, 6)
    assert hessian[5, 5] > 1.0
