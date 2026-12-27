"""Unit checks of the public periodic client without running either solver."""

import json

import pytest

from benchmarks.__main__ import capabilities

from benchmarks.periodic import pw_python
from benchmarks.scf.hf import ScientificFailure


def test_catalogue_selects_only_declared_rows_and_checks_decks():
    cases = list(pw_python.catalogue())
    feature = next(f for f in capabilities() if f["id"] == "dft.pw.periodic")
    assert [row.id for row, _ in cases] == feature["rows"]
    pins = pw_python.ROOT / "regressions/pw/pbe-family/qe-periodic-python.jsonl"
    records = [json.loads(line) for line in pins.read_text().splitlines()]
    assert [pin["case"] for pin in records] == feature["rows"]
    for (row, system), pin in zip(cases, records, strict=True):
        settings = pw_python.deck_settings(row, system)
        assert pin["settings"] == settings
        if system.id == "nc-upf-kb-force":
            assert row.model["fft_grid"] == settings["fft_grid"] == [60] * 3
            assert settings["bands"] == 6
            assert settings["ecutwfc"] == 48
            assert settings["conv_thr"] == 1e-11
            assert row.model["tol"] == 1e-8
            assert row.model["nc_potentials"][0][1] == "upf"
            continue
        assert row.model["fft_grid"] == [0, 0, 0]
        if system.id == "si2-rks":
            assert settings["fft_grid"] == [40] * 3
            assert settings["bands"] == 6
        elif system.spin:
            assert settings["fft_grid"] == [72] * 3
            assert settings["bands"] == 5
            assert settings["starting_magnetization(1)"] == 1 / 3
        else:
            assert row.id == "pw.h2o-rks.pbe"
            assert settings["bands"] == 4
            assert system.atomic_numbers == [1, 8, 1]
            assert [z for z, _, _ in row.model["nc_potentials"]] == [8, 1]


def test_deck_settings_separates_spin_channels_from_spin_imbalance():
    row, system = next(pair for pair in pw_python.catalogue() if pair[1].spin)
    # Double the electron count and imbalance at fixed starting polarization.
    # Keep the deck's five bands by reserving two empty bands.
    doubled = row.model_copy(deep=True)
    doubled.model.update(expected_electrons=6, extra_bands=2)
    settings = pw_python.deck_settings(doubled, system.model_copy(update={"spin": 2}))
    assert settings["nspin"] == 2
    assert settings["starting_magnetization(1)"] == 1 / 3


def test_catalogue_rejects_ambiguous_case(monkeypatch):
    row, _ = next(pw_python.catalogue())
    monkeypatch.setattr(pw_python.SPEC, "rows", [*pw_python.SPEC.rows, row])
    with pytest.raises(ValueError, match="too many values"):
        list(pw_python.catalogue())


def test_deck_settings_rejects_changed_cutoff():
    row, system = next(pw_python.catalogue())
    changed = row.model_copy(deep=True)
    changed.model["cutoff_ry"] += 1
    with pytest.raises(ValueError, match="ecutwfc"):
        pw_python.deck_settings(changed, system)


@pytest.mark.parametrize(
    "change",
    [
        {"stress": [1, 2, 3, 5, 4, 6]},
        {"energy_hartree": -1.25 - 0.004 / 2},  # counting -TS twice
        {"forces_hartree_per_bohr": [[1, 2], [-1, -2]]},
        {"energy_hartree": float("nan")},
    ],
)
def test_compare_rejects_malformed_measurements(change):
    row, _ = next(pw_python.catalogue())
    reference = dict(
        energy_hartree=-1.25,
        stress=[1, 2, 3, 4, 5, 6],
        forces_hartree_per_bohr=[[1, 2, 3], [-1, -2, -3]],
    )
    with pytest.raises(ScientificFailure):
        pw_python.compare(row, reference | change, reference)


def test_require_close_rejects_intensive_stress_as_virial():
    with pytest.raises(ScientificFailure, match="virial"):
        pw_python.require_close("virial", [1] * 6, [216] * 6, 1e-10)


@pytest.mark.parametrize("size", [16, 32])
def test_bulk_silicon_matches_replicated_deck(size):
    row, system = pw_python.bulk_silicon(size)
    settings = pw_python.deck_settings(row, system)
    assert system.atomic_numbers == [14] * size
    assert settings["fft_grid"] == [80, 40 * (size // 16), 40]
    assert settings["bands"] == 5 * size // 2
    assert settings["conv_thr"] == 1e-11
