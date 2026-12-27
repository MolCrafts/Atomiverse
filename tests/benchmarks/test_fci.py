"""Full CI row and energy accounting."""
import pytest

from benchmarks.scf.bench_fci import SPEC
from benchmarks.scf.hf import ScientificFailure, _correlation_observables, _correlation_totals


def test_fci_row_matches_closed_shell_pin_inputs():
    row, = SPEC.rows
    assert row.model["correlation"] == "FCI" and row.model["cartesian"]
    assert [(s.id, s.charge, s.spin) for s in row.systems] == [
        ("he", 0, 0), ("h2", 0, 0), ("water", 0, 0), ("water_dication", 2, 0)]
    assert [p.id for p in row.participants] == ["atv.cpu", "atv.cuda", "pyscf.cpu"]
    assert {c.observable: c.atol for c in row.checks} == {
        "energy_hartree": 1e-8, "hf_energy_hartree": 1e-8, "correlation_energy_hartree": 1e-8}


def test_correlation_totals_check_fci_without_decomposition():
    assert _correlation_totals(-1, -1.25, -0.25)["energy_hartree"] == -1.25
    with pytest.raises(ScientificFailure):
        _correlation_totals(-1, -1.25, -0.2)
    with pytest.raises(ScientificFailure):
        _correlation_totals(-1, float("nan"), -0.25)
    with pytest.raises(ScientificFailure):
        _correlation_observables(-1, -1.25, -0.25, first=-0.2, second=-0.1)
