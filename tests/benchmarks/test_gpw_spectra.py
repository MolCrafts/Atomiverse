"""Synthetic checks for the GPW spectral pin and comparison formats."""

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

from benchmarks.periodic.gpw_spectra import (
    check,
    classify_failures,
    deck,
    gaussian_window,
    group_cases,
    parity,
    run,
    spectral_cases,
)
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


@pytest.mark.parametrize("count", [0, 1, 2])
def test_run_requires_one_native_iteration_count(count):
    pin = {"weight_kfrac": [[1, 0, 0, 0]]}
    with patch("benchmarks.periodic.gpw_spectra.subprocess.run") as client:
        client.return_value.stdout = "SCF_ITERATIONS 10\n" * count
        if count == 1:
            assert run("native", "si-path", pin, "cpu")["iterations"] == 10
        else:
            with pytest.raises(ValueError, match="SCF_ITERATIONS"):
                run("native", "si-path", pin, "cpu")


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
    pin["weight_kfrac"] = [[1, 0, 0, 0]]
    records = {
        "ATV_QUADRATURE": pin["weight_kfrac"],
        "ATV_EDGES": [
            [levels[i] / HARTREE_IN_EV + 0.002 for i in (7, 8)] + [0, 0, 7, 8]
        ],
        "ATV_BANDS": [[-10, 0, 0.893516 / HARTREE_IN_EV, 0, 0]],
        "ATV_PATH": [[1, 0, 0, 0, *(e / HARTREE_IN_EV + 0.002 for e in levels)]],
    }
    assert check("si-path", records, pin)["failures"] == ["levels"]


@pytest.mark.parametrize(
    "key,column",
    [
        ("ATV_EDGES", 3),
        ("ATV_QUADRATURE", 0),
        ("ATV_MESH", 0),
        ("ATV_MESH", 4),
        ("ATV_BIN", 1),
        ("ATV_BIN", 3),
        ("ATV_DOS", 4),
    ],
)
def test_parity_rejects_one_wrong_spectral_field(key, column):
    path = key == "ATV_EDGES"
    case = "si-path" if path else "uks-mesh"
    cpu = (
        {
            "ATV_EDGES": [[-1, 1, 0, 1, 7, 8]],
            "ATV_PATH": [[1, 0, 0, 0, -1, 1]],
            "ATV_BANDS": [[-10, 0, 2, 0, 1]],
        }
        if path
        else {
            "ATV_EDGES": [[-1, 1]],
            "ATV_MESH": [[1, 0, 0, 0, -1, 1]],
            "ATV_BIN": [[0, 4, 2, 2]],
            "ATV_DOS": [[-10, 0, 2, 16, 8, 8]],
        }
    )
    cpu["ATV_QUADRATURE"] = [[1, 0, 0, 0]]
    actual = deepcopy(cpu)
    assert not parity(case, actual, cpu)
    actual[key][0][column] += (
        1e-11 if key in {"ATV_EDGES", "ATV_MESH"} and column < 4 else 0.01
    )
    assert parity(case, actual, cpu) == [key]


def test_check_requires_every_crossing_and_normalized_scf_weights():
    mesh = [[0.25, 0, 0, 0], [0.75, 0.25, 0.25, 0.25]]
    pin = {"energy_ha": -95, "fermi_ha": 0, "weight_kfrac": mesh, "bands": []}
    records = {"ATV_BANDS": [[-95, 0, 0, 0, 0]], "ATV_PATH": [], "ATV_QUADRATURE": mesh}
    records["ATV_EDGES"] = [[0] * 6]
    for k, sign in enumerate((-1, 1)):
        levels = [-1] * 8 + [sign * 0.0002, sign * 0.0002] + [1] * 6
        point = [k / 2, 0, 0]
        records["ATV_PATH"].append([1, *point, *levels])
        pin["bands"].append(
            {"spin": 1, "k": point, "energy_ev": [e * HARTREE_IN_EV for e in levels]}
        )
    assert not check("na-tight-path", records, pin)["failures"]
    freeze = -92.126330608378
    assert not check("na-path", records, pin, freeze)["failures"]
    for grid_energy in (None, -95, freeze + 0.0011):
        report = check("na-path", records, pin, grid_energy)
        classify_failures("na-path", report)
        assert report["matched_failures"] == ["historical_freeze"]
    records["ATV_BANDS"][0][0] = freeze
    assert check("na-path", records, pin, freeze)["failures"] == ["energy"]
    records["ATV_BANDS"][0][0] = -95
    # Band 9 still crosses and all levels stay inside the energy tolerance.
    records["ATV_PATH"][0][4 + 9] = 0
    assert check("na-tight-path", records, pin)["failures"] == ["crossing"]
    records["ATV_PATH"][0][4 + 9] = -0.0002
    records["ATV_QUADRATURE"] = [[0.75, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]]
    assert check("na-tight-path", records, pin)["failures"] == ["quadrature"]
    mesh[0][0] = 0.5
    records["ATV_QUADRATURE"] = mesh
    assert check("na-tight-path", records, pin)["failures"] == ["quadrature"]


def test_deck_selects_cuda_without_changing_the_spectral_request():
    pin = {"weight_kfrac": [[1, 0, 0, 0]]}
    cpu = deck("uks-path", pin)
    assert cpu.startswith("gpw ")
    assert deck("uks-path", pin, "cuda") == "gpw.cuda " + cpu.split(" ", 1)[1]


@pytest.mark.parametrize("edges", [None, [], [[0]], [[0, float("nan")]], [[0, 1]] * 2])
def test_check_requires_one_finite_mesh_edge_pair(edges):
    pin = {"bands": [{"energy_ev": [0]}], "weight_kfrac": [[1, 0, 0, 0]]}
    records = {
        "ATV_DOS": [[-10, 0, 1, 16]],
        "ATV_BIN": [[i, 1] for i in range(400)],
        "ATV_MESH": [[1, 0, 0, 0] + [0] * 52],
        "ATV_QUADRATURE": pin["weight_kfrac"],
    }
    if edges is not None:
        records["ATV_EDGES"] = edges
    with pytest.raises(ValueError, match="ATV_EDGES"):
        check("si-mesh", records, pin)


def test_gaussian_window_counts_half_a_peak_at_the_cutoff():
    grid = np.linspace(-1, 1, 401)
    levels = [[0], [-0.5]]
    total, bound = gaussian_window(levels, [0.75, 0.25], grid, 0)
    assert total == pytest.approx(1.25, abs=1e-12)
    assert 0 < bound < 0.01
    assert gaussian_window(levels, [0.75, 0.25], grid[::2], 0)[1] == pytest.approx(
        4 * bound
    )


def test_group_cases_separates_only_the_known_na_inputs():
    matched = [
        "na-tight-path",
        "na-tight-long-path",
        "na-tight-mesh",
        "na-fine-mesh",
        "si-changed",
    ]
    known = ["na-mesh", "na-path", "na-long-path", "na-fine-path"]
    cases = known + matched
    assert group_cases(cases, "matched") == matched
    assert group_cases(cases, "na-discrepancies") == known


def test_spectral_cases_checks_original_grid_runs_with_the_same_pins():
    names = ("na-fine-mesh", "na-tight-path", "na-tight-long-path", "na-tight-mesh")
    cases = {name: {"weight_kfrac": []} for name in (*names, "na-path", "si-path")}
    runs = spectral_cases(cases, [])
    assert runs.keys() == cases.keys() | {name + "-grid" for name in names}
    for name in names:
        grid = name + "-grid"
        assert spectral_cases(cases, [name]) == {name: cases[name], grid: cases[name]}
        analytic = deck(name, runs[name])
        assert "analytic_local" in analytic
        assert deck(grid, runs[grid]) == analytic.replace("analytic_local ", "")


def test_classify_failures_keeps_historical_na_errors_fatal():
    for case in ("na-mesh", "na-path", "na-long-path", "na-fine-path"):
        report = {"failures": ["energy", "levels"]}
        classify_failures(case, report)
        assert "levels" in report["historical_failures"]
        assert report["matched_failures"] == report["failures"]
    report = {"failures": ["integral", "finite_window", "weighted_electrons"]}
    classify_failures("si-changed", report)
    assert report["historical_failures"] == ["integral"]
    assert report["matched_failures"] == ["finite_window", "weighted_electrons"]


def test_deck_serializes_smeared_scf_settings():
    pin = {"weight_kfrac": [[1, 0, 0, 0]]}
    analytic = deck("na-path", pin)
    assert analytic.split()[-3:] == ["0.02", "4", "0.4"]
    assert "analytic_local" in analytic
    assert deck("na-path-grid", pin) == analytic.replace("analytic_local ", "")
