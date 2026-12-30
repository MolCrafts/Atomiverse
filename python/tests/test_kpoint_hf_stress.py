"""PySCF 2.15.1 FFTDF, bare H nuclei, STO-3G, Ewald exchange, precision 1e-8.

Cell columns in Bohr, shifted k=(±1/4,0,0), core guess, no DIIS, dE<1e-11
and orbital norm <1e-8. Derivatives of kernel() per cell at fixed fractional
positions and k points. Symmetric strains with half shear, central differences
at h=0.001 and 0.0005, Richardson extrapolated, divided by -volume.
"""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from test_kpoint_hf import _BOHR, _H2, _H4, _HA, _frame

skip_module_unless("ATV_BUILD_HF")

_TILT = np.array([[1.0, 0.063, -0.041], [0.0, 1.02, 0.052], [0.0, 0.0, 1.04]])


@pytest.mark.parametrize(
    "spin,style,energy,expected",
    [
        (
            0,
            "electronic",
            -1.4526943735029951,
            [
                -0.001449871402450481,
                -0.005694712586046078,
                -0.0047742972024858235,
                -0.0001773517139358867,
                0.0006523480262885067,
                0.000502127396247205,
            ],
        ),
        (
            4,
            "metal",
            -1.9232200211893713,
            [
                0.00022237132410780992,
                -0.0006845281985506012,
                0.0018664576459917965,
                6.873401152115488e-05,
                2.7665693914909027e-05,
                0.00027428753747059793,
            ],
        ),
    ],
)
def test_calc_stress_full_mesh(spin, style, energy, expected):
    length, xyz, mesh = (6, _H4, (47, 49, 51)) if spin else (4, _H2, (31, 33, 35))
    positions = np.asarray(xyz) @ _TILT.T
    frame = _frame(positions, length, units=style)
    cell = _TILT * (length * _BOHR)
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    frame.meta["stress"] = [42.0] * 6
    frame.meta["energy"] = frame.meta["energy_electronic"] = 42.0
    method = (
        atv.scf.KUHF("STO-3G", 6, 2, tol=1e-11, max_iter=200)
        if spin
        else atv.scf.KRHF("STO-3G", tol=1e-11, max_iter=200)
    )
    method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False))
    method.set_fft_mesh(mesh)
    result = method.calc_stress(frame)
    assert result.shape == (6,)
    pressure = 1.602176634e6 if style == "metal" else 1.0  # bar per eV/Å³
    np.testing.assert_allclose(result / pressure * _BOHR**3 / _HA, expected, atol=2e-6, rtol=0)
    np.testing.assert_allclose(frame.meta["stress"], result / pressure * np.linalg.det(cell), atol=1e-11, rtol=1e-12)
    for key in ("energy", "energy_electronic"):
        assert frame.meta[key] / _HA == pytest.approx(energy, abs=1e-6, rel=0)
    assert frame.box.volume() == pytest.approx(np.linalg.det(cell))
    for axis, column in zip("xyz", positions.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][axis], column * _BOHR)
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], np.ones(len(xyz)))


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
