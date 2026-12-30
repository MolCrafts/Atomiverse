"""Harmonic IR projection with supplied dipole derivatives, independent of SCF."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB")


def _linear_frame(numbers):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("x", np.arange(len(numbers), dtype=float))
    atoms.insert("y", np.zeros(len(numbers)))
    atoms.insert("z", np.zeros(len(numbers)))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(50.0)
    return frame


# CODATA 2014 (Rev. Mod. Phys. 88, 035009), K = 974.880126308883 km/mol per e²/u.
# Standard masses 1.008 u (H) and 15.999 u (O). Charges in e.
def test_ir_intensities_from_cartesian_stretch():
    frame = _linear_frame([1, 8])
    stretch = np.array([1, 0, 0, -1, 0, 0])
    modes = atv.vibration.Hessian().run_from_cartesian(frame, 4.0 * np.outer(stretch, stretch)).normal_modes
    d = 0.5 * np.vstack((np.eye(3), -np.eye(3)))
    modes.setflags(write=False)
    d.setflags(write=False)
    result = atv.vibration.ir_intensities(frame, modes, d)
    assert result.shape == (1,) and result.dtype == np.float64
    # K q² (1/m_H + 1/m_O)
    np.testing.assert_allclose(result, [257.01919967677753], atol=0, rtol=1e-8)


def test_ir_intensities_follow_columns_and_ignore_signs():
    frame = _linear_frame([1, 1, 1])
    modes = np.zeros((9, 2))
    modes[::3] = np.array([[1, 1], [0, -2], [-1, 1]]) / np.sqrt([2, 6])
    d = np.kron([[0.5], [-1.0], [0.5]], np.eye(3))
    # Orthogonality to charge gives a dark mode. The other has K 6 q²/m_H.
    bright = 1450.7144736739328
    for order, signs in (([0, 1], [1, 1]), ([1, 0], [-1, 1]), ([0, 1], [-1, 1])):
        columns = np.ascontiguousarray(modes[:, order] * signs)
        values = atv.vibration.ir_intensities(frame, columns, d)
        assert abs(values[order.index(0)]) <= 1e-10
        assert values[order.index(1)] == pytest.approx(bright, rel=1e-8, abs=0)
    mixed = modes @ (np.array([[1, -1], [1, 1]]) / np.sqrt(2))
    assert atv.vibration.ir_intensities(frame, mixed, d).sum() == pytest.approx(bright, rel=1e-8, abs=0)


def test_ir_intensities_empty_mode_space():
    values = atv.vibration.ir_intensities(_linear_frame([1]), np.empty((3, 0)), np.zeros((3, 3)))
    assert values.shape == (0,) and values.dtype == np.float64


@pytest.mark.parametrize("index", [0, 1])
def test_ir_intensities_check_both_inputs(index):
    frame = _linear_frame([1, 8])
    for bad in (np.zeros((6, 3), dtype=np.float32), np.zeros((6, 6))[:, ::2], np.zeros(18)):
        inputs = [np.eye(6, 3), np.zeros((6, 3))]
        inputs[index] = bad
        with pytest.raises(TypeError):
            atv.vibration.ir_intensities(frame, *inputs)
    for bad in (np.zeros((3, 6)), np.full((6, 3), np.nan), np.full((6, 3), np.inf)):
        inputs = [np.eye(6, 3), np.zeros((6, 3))]
        inputs[index] = bad
        with pytest.raises(ValueError, match=("normal_modes", "dipole_derivatives")[index]):
            atv.vibration.ir_intensities(frame, *inputs)


def test_ir_intensities_require_three_dipole_axes():
    frame = _linear_frame([1, 8])
    with pytest.raises(ValueError, match="dipole_derivatives"):
        atv.vibration.ir_intensities(frame, np.eye(6, 3), np.zeros((6, 2)))
