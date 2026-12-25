"""Synthetic checks for the GPW spectral pin and comparison formats."""

import pytest

from benchmarks.periodic.gpw_spectra import check
from benchmarks.scf.hf import HARTREE_IN_EV
from tools.cp2k_oracle.pin_gpw_bands_dos import parse_bands

BANDS = """# Set 1: 1 special points, 1 k-points, 2 bands
#  Point 1      Spin 1:    0.25 0.0 -0.25 1.0
#   Band    Energy [eV]     Occupation
    1  -2.5  1.0
    2   1.0  0.0
#  Point 1      Spin 2:    0.25 0.0 -0.25 1.0
#   Band    Energy [eV]     Occupation
    1  -1.5  1.0
    2   2.0  0.0
"""


def test_parse_bands_preserves_both_spin_rows():
    alpha, beta = parse_bands(BANDS, 2)
    assert alpha["spin"] == 1 and beta["spin"] == 2
    assert alpha["k"] == beta["k"] == [0.25, 0.0, -0.25]
    assert alpha["energy_ev"] == [-2.5, 1.0]
    assert beta["energy_ev"] == [-1.5, 2.0]
    assert beta["occupation"] == [1.0, 0.0]


@pytest.mark.parametrize(
    "text", [BANDS.replace("Spin 2", "Spin 1"), BANDS.rsplit("\n", 2)[0]]
)
def test_parse_bands_rejects_duplicate_spin_or_missing_level(text):
    with pytest.raises(ValueError):
        parse_bands(text, 2)


def test_check_rejects_a_uniform_level_shift_even_with_correct_gap():
    levels = [-1.0] * 8 + [0.893516 - 1] * 4
    pin = {"energy_ha": -10, "bands": [{"spin": 1, "k": [0] * 3, "energy_ev": levels}]}
    records = {
        "ATV_BANDS": [[-10, 0, 0.893516 / HARTREE_IN_EV, 0, 0]],
        "ATV_PATH": [[1, 0, 0, 0, *(e / HARTREE_IN_EV + 0.002 for e in levels)]],
    }
    assert check("si-path", records, pin)["failures"] == ["levels"]
