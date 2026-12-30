"""Periodic HF stress binding, unit conversion and Frame writeback."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from test_kpoint_hf import _BOHR, _H2, _HA, _frame

skip_module_unless("ATV_BUILD_HF")

_TILT = np.array([[1.0, 0.063, -0.041], [0.0, 1.02, 0.052], [0.0, 0.0, 1.04]])


@pytest.mark.parametrize("unrestricted", [False, True], ids=["krhf", "kuhf"])
def test_calc_stress_full_mesh(unrestricted):
    positions = np.asarray(_H2) @ _TILT.T
    frame = _frame(positions, 4, units="metal" if unrestricted else "electronic")
    cell = _TILT * (4 * _BOHR)
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    frame.meta["stress"] = [42.0] * 6
    frame.meta["energy"] = frame.meta["energy_electronic"] = 42.0
    method = (
        atv.scf.KUHF("STO-3G", 2, 2, tol=1e-11, max_iter=200)
        if unrestricted
        else atv.scf.KRHF("STO-3G", tol=1e-11, max_iter=200)
    )
    method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False))
    method.set_fft_mesh((31, 33, 35))
    result = method.calc_stress(frame)
    assert tuple(method.k_points.mesh) == (2, 1, 1)
    assert tuple(method.fft_mesh) == (31, 33, 35)
    assert result.shape == (6,)
    pressure = 1.602176634e6 if unrestricted else 1.0  # bar per eV/Å³
    # Both bindings use the same closed-shell H2 as KpointHf.PublishKpointStressMatchesTiltedKrhf.
    assert result[0] / pressure * _BOHR**3 / _HA == pytest.approx(-0.001449871402450481, abs=2e-6, rel=0)
    np.testing.assert_allclose(frame.meta["stress"], result / pressure * np.linalg.det(cell), atol=1e-11, rtol=1e-12)
    for key in ("energy", "energy_electronic"):
        assert frame.meta[key] / _HA == pytest.approx(-1.4526943735029951, abs=1e-6, rel=0)
    assert frame.box.volume() == pytest.approx(np.linalg.det(cell))
    for axis, column in zip("xyz", positions.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][axis], column * _BOHR)
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], np.ones(len(positions)))


def test_calc_stress_rejects_smearing_before_solving():
    frame = _frame(_H2, 4)
    frame.meta["stress"] = [42.0] * 6
    with pytest.raises(ValueError, match="sigma_ha"):
        atv.scf.KRHF("STO-3G", sigma_ha=0.01).calc_stress(frame)
    np.testing.assert_array_equal(frame.meta["stress"], [42.0] * 6)


def test_calc_stress_unconverged_preserves_results():
    frame = _frame(_H2, 4)
    frame.meta["stress"] = [42.0] * 6
    frame.meta["energy"] = 3.0
    with pytest.raises(RuntimeError, match="did not converge"):
        atv.scf.KUHF("STO-3G", 1, 1, max_iter=1).calc_stress(frame)
    np.testing.assert_array_equal(frame.meta["stress"], [42.0] * 6)
    assert frame.meta["energy"] == 3.0
