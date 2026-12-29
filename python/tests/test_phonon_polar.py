"""Directional Γ limits of a neutral Na/Cl vector spring in a 5 Å cube."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB")

import atomiverse as atv

# Gonze & Lee, Phys. Rev. B 55, 10355 (1997), scalar calculation in Python 3.12.3.
# IUPAC 2013 masses 22.98976928 and 35.45 u, CODATA 2014, 1 Å = 1.8897261245650618 bohr.
# k S and 4π S |Bᵀd|²/(Ω dᵀεd) in atomic units, S = 1/m_Na + 1/m_Cl.
CM_PER_AU = 219474.63111558533
TO2 = 8.09616102829325e-7
ISO = 1.4650107018533206e-7
B = np.array([[2.0, 1, 0], [0, 3, 0], [0, 0, 1]])
EPS = np.array([[4.0, 1, 0], [1, 5, 0], [0, 0, 6]])
DIRECTIONS = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0]])
# Hand contractions for the five directions give 5/4, 9/5, 1/6, 20/11, 8/7.
SHIFTS = np.array(
    [7.325053509266603e-7, 1.054807705334391e-6, 9.766738012355471e-8, 1.0654623286205968e-6, 6.697191779900894e-7]
)
SPRING = np.kron([[2.0, -2], [-2, 2]], np.eye(3))


def cell(numbers=(11, 17)):
    unit = molpy.Frame()
    unit.meta["units_style"] = "metal"
    unit.box = molpy.Box.ortho([5.0] * 3)
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, 2.5 * np.arange(len(numbers)))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    unit["atoms"] = atoms
    return unit


def check_squared(w, expected):
    values = w * abs(w) / CM_PER_AU**2
    assert values.shape == expected.shape
    assert np.all(abs(values - expected) <= np.maximum(1e-12, 1e-8 * abs(expected)))
    return values


@pytest.mark.parametrize(
    "tensor,eps,shift",
    [(np.eye(3), 4 * np.eye(3), np.full(5, ISO)), (B, EPS, SHIFTS), (np.zeros_like(B), EPS, np.zeros(5))],
)
def test_directional_splitting(tensor, eps, shift):
    unit = cell()
    result = atv.vibration.Phonon().run_from_cartesian(unit, SPRING)
    path = atv.vibration.PhononDispersion()
    analytic = check_squared(result.frequencies, np.array([0.0, 0, 0, TO2, TO2, TO2]))
    expected = np.tile(analytic, (5, 1))
    expected[:, :3] = 0
    expected[:, 3:] = TO2
    expected[:, 5] += shift
    for scale in (1.0, -1e200, 1e-200):
        rows = path.gamma_frequencies_cm(
            result, unit, directions=scale * DIRECTIONS, born_charges=[tensor, -tensor], dielectric=eps
        )
        values = check_squared(rows, expected)
        assert np.all(abs(values[:, 5] - analytic[5] - shift) <= np.maximum(1e-12, 1e-8 * shift))
