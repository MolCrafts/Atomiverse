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
