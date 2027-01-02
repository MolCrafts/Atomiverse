"""Tests of the semiempirical Python surface.

Every method has ``calc_energy(frame)`` (energy and charges), ``calc_forces(frame)`` (also
forces, returned as an (N, 3) array) and the ``last_*()`` results.
"""

from __future__ import annotations

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _BOX_MOPAC, _make_water_frame

# ── One contract for every method ────────────────────────────────────


def _dftb2():
    return atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)


def _dftb3():
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    return method


_METHODS = [
    pytest.param(make, id=name)
    for name, make in {
        **{
            m.__name__: m
            for m in (atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3)
        },
        **{
            m.__name__: m
            for m in (
                atv.semiempirical.DFTB0,
                atv.semiempirical.GFN0,
                atv.semiempirical.GFN1,
                atv.semiempirical.GFN2,
                atv.semiempirical.IPEA,
            )
        },
        "DFTB2": _dftb2,
        "DFTB3": _dftb3,
    }.items()
]


@pytest.mark.parametrize("make", _METHODS)
class TestContract:
    XYZ = np.array([[0.0, 0.0, 0.0], [1.05, 0.02, 0.1], [-0.26, 0.95, -0.03]])

    def frame(self, units: str = "electronic") -> molpy.Frame:
        frame = _make_water_frame(self.XYZ, _BOX_MOPAC)
        frame.meta["units_style"] = units
        return frame

    def test_run_writes_no_force_columns(self, make) -> None:
        frame, method = self.frame(), make()
        result = method.calc_energy(frame)
        assert isinstance(result, atv.semiempirical.EnergyResult)
        assert result.converged and result.iterations >= 0
        assert result.energy_ha * 27.211386245988 == pytest.approx(frame.meta["energy"], rel=1e-9)
        assert not {"fx", "fy", "fz"} & set(frame["atoms"].keys())
        other = self.frame()
        atv.single_point(other, make())
        assert other.meta["energy"] == frame.meta["energy"] < 0
        np.testing.assert_array_equal(other["atoms"]["charge"], frame["atoms"]["charge"])
        for key in ("fx", "fy", "fz"):
            frame["atoms"][key] = np.full(3, 7.0)
        atv.single_point(frame, method)
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][key], np.full(3, 7.0))

    def test_forces_returns_the_frame_columns(self, make) -> None:
        frame, method = self.frame(), make()
        forces = method.calc_forces(frame)
        columns = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        np.testing.assert_array_equal(columns, forces)
        assert forces.shape == (3, 3) and np.abs(forces).max() > 0.1
        energy = frame.meta["energy"]
        method.calc_energy(frame)
        assert frame.meta["energy"] == pytest.approx(energy, abs=1e-8)

    def test_last_results_use_frame_units(self, make) -> None:
        electronic, real = self.frame(), self.frame("real")
        method = make()
        assert np.isnan(method.last_energy()) and len(method.last_charges()) == 0
        forces = method.calc_forces(electronic)
        kcal = 23.060547830619  # kcal/mol per eV, exact SI constants
        for frame, scale in ((electronic, 1.0), (real, kcal)):
            result = make()
            np.testing.assert_allclose(result.calc_forces(frame), forces * scale, rtol=1e-7, atol=1e-6)
            assert result.last_energy() == pytest.approx(frame.meta["energy"], rel=1e-14)
            assert result.last_energy() == pytest.approx(method.last_energy() * scale, rel=1e-9)
            np.testing.assert_allclose(result.last_charges(), frame["atoms"]["charge"], atol=1e-7)
            assert result.last_charges().sum() == pytest.approx(0, abs=1e-6)
