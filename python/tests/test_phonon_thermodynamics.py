"""Harmonic crystal thermodynamics against the oscillator partition function."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB")

import atomiverse as atv


# Python 3.12.3 Decimal (80 digits), exact SI-2019 h, c, kB and e.
# For each retained s in cm⁻¹ use y=100hcs/(2kBT), Z⁻¹=exp(y)-exp(-y).
# Weighted sums of kBT ln(Z⁻¹) and kB(2yZ)² in eV/cell and eV/(cell K).
# At 0 K use half the level spacing and zero variance.
@pytest.mark.parametrize(
    "spectrum, weights, tolerance, free, cv",
    [
        (
            [[300] * 6],
            [1],
            None,
            [0.11158577858988024, 0.11158577858988024, 0.06958414118757066, -0.6310675634693127],
            [0, 1.7304848059085953e-19, 0.0004363721222667409, 0.000511501323228737],
        ),
        (
            [[120] * 3, [480] * 3],
            [1, 3],
            None,
            [0.07253075608342215, 0.07253075606290109, 0.05037392980952707, -0.27564437963298406],
            [0, 6.117151947063534e-10, 0.0001898113608005334, 0.00025314452810008425],
        ),
        (
            [[-1e-5, 300, 0, 300, 1e-5, 300], [600] * 6],
            [1, 3],
            1e-5,
            [0.18132689020855538, 0.18132689020855538, 0.16933890472386853, -0.22215236481434185],
            [0, 2.1631060073857442e-20, 0.0002574236606876715, 0.0004354180246583375],
        ),
    ],
)
def test_partition_function(spectrum, weights, tolerance, free, cv):
    q = [[1, -2, 1e-13], [0.5, 0, 0]][: len(weights)]
    actual = atv.vibration.phonon_thermodynamics(spectrum, q, weights, [0, 10, 300, 1200], gamma_tolerance_cm=tolerance)
    np.testing.assert_allclose(actual, (free, cv), rtol=1e-8, atol=0)
    assert actual[1][0] == 0


def test_scaled_weights_and_strided_arrays_preserve_input_and_order():
    args = (
        np.repeat([[120.0], [480.0]], 6, axis=1)[:, ::2],
        np.array([[0, 0, 0], [0, 0, 0.5]])[:, ::-1],
        np.array([5e307, 0, 1.5e308, 0])[::2],
        np.array([300, 0, 1200, 300])[::-1],
    )
    original = [a.copy() for a in args]
    free, cv = atv.vibration.phonon_thermodynamics(*args)
    assert free.dtype == cv.dtype == np.float64
    np.testing.assert_allclose(
        free, [0.05037392980952707, -0.27564437963298406, 0.07253075608342215, 0.05037392980952707], rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(
        cv, [0.0001898113608005334, 0.00025314452810008425, 0, 0.0001898113608005334], rtol=1e-8, atol=0
    )
    for a, saved in zip(args, original, strict=True):
        np.testing.assert_array_equal(a, saved)


def test_only_translations():
    result = atv.vibration.phonon_thermodynamics([[0] * 3], [[0] * 3], [1], [0, 300], gamma_tolerance_cm=0)
    np.testing.assert_array_equal(result, np.zeros((2, 2)))


def test_soft_modes_away_from_gamma_and_frozen_modes():
    # Classical limit for three soft modes, zero-point energy for frozen modes.
    free, cv = atv.vibration.phonon_thermodynamics(
        [[1e-320, 1e-6, 1e-6], [300] * 3],
        [[2e-12, 0, 0], [0.5, 0, 0]],
        [1, 0],
        [1e6],
        gamma_tolerance_cm=1e-3,
    )
    kb = 1.380649e-23 / 1.602176634e-19
    theta = 100 * 6.62607015e-34 * 299792458 / 1.380649e-23
    expected = kb * 1e6 * (np.log([1e-320, 1e-6, 1e-6]).sum() + 3 * np.log(theta / 1e6))
    np.testing.assert_allclose(free, [expected], rtol=1e-8, atol=0)
    np.testing.assert_allclose(cv, [3 * kb], rtol=1e-8, atol=0)
    free, cv = atv.vibration.phonon_thermodynamics([[300] * 6], [[0] * 3], [1], [1e-310])
    np.testing.assert_allclose(free, [0.11158577858988024], rtol=1e-8, atol=0)
    np.testing.assert_array_equal(cv, [0])


def test_folding_a_four_site_ring_doubles_both_sums():
    # At q=0, ±1/4, 1/2 a nearest-neighbor ring has s(q)=300 |sin(πq)|.
    mid = 300 / np.sqrt(2)
    primitive = atv.vibration.phonon_thermodynamics(
        [[0] * 3, [mid] * 3, [300] * 3],
        [[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]],
        [1, 2, 1],
        [0, 300],
        gamma_tolerance_cm=0,
    )
    folded = atv.vibration.phonon_thermodynamics(
        [[0] * 3 + [300] * 3, [mid] * 6], [[0, 0, 0], [0.5, 0, 0]], [1, 1], [0, 300], gamma_tolerance_cm=0
    )
    np.testing.assert_allclose(folded, 2 * np.asarray(primitive), rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "key, value",
    [
        ("frequencies_cm", []),
        ("frequencies_cm", [[]]),
        ("frequencies_cm", [[1, 2]]),
        ("frequencies_cm", [[1, 2, np.nan]]),
        ("frequencies_cm", [[1, 2, 3j]]),
        ("qfrac", [0, 0, 0]),
        ("qfrac", [[0, 0, np.inf]]),
        ("qfrac", [[0, 0, 1j]]),
        ("weights", [1, 2]),
        ("weights", [0]),
        ("weights", [-1]),
        ("weights", [np.nan]),
        ("weights", [1j]),
        ("temperatures", []),
        ("temperatures", 300),
        ("temperatures", [-1]),
        ("temperatures", [np.inf]),
        ("temperatures", [300j]),
        ("gamma_tolerance_cm", [0]),
        ("gamma_tolerance_cm", -1),
        ("gamma_tolerance_cm", np.inf),
        ("gamma_tolerance_cm", 1j),
    ],
)
def test_invalid_inputs(key, value):
    args = {"frequencies_cm": [[1, 2, 3]], "qfrac": [[0.5, 0, 0]], "weights": [1], "temperatures": [300]}
    args[key] = value
    with pytest.raises(ValueError, match=key):
        atv.vibration.phonon_thermodynamics(**args)


@pytest.mark.parametrize(
    "row, tolerance, message",
    [
        ([0, 0, 0], None, "q=0, branch=0"),
        ([0, 0, 1], 0, "q=0 requires exactly three"),
        ([0, 0, 0, 1, 0, 1], 0, "q=0 requires exactly three"),
        ([0, 0, 0, 1, -1, 1], 0, "q=0, branch=4"),
    ],
)
def test_gamma_mode_count_and_instability(row, tolerance, message):
    with pytest.raises(ValueError, match=message):
        atv.vibration.phonon_thermodynamics([row], [[0] * 3], [1], [300], gamma_tolerance_cm=tolerance)


@pytest.mark.parametrize("mode", [0, -1e-6, np.nan])
def test_invalid_mode_at_zero_weight(mode):
    with pytest.raises(ValueError, match="q=1, branch=2"):
        atv.vibration.phonon_thermodynamics(
            [[0] * 3, [1, 1, mode]], [[0] * 3, [0.5, 0, 0]], [1, 0], [0], gamma_tolerance_cm=1e-3
        )
