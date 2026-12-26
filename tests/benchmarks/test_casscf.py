"""Closed-shell active space and energy accounting for the CASSCF row."""
import pytest

from benchmarks.scf.bench_casscf import SPEC
from benchmarks.scf.hf import ScientificFailure, _correlation_observables


def test_casscf_row_covers_full_space_and_orbital_optimization():
    row, = SPEC.rows
    assert row.model["method"] == "RHF" and row.model["correlation"] == "CASSCF"
    assert row.model["ncas"] == row.model["nelecas"] == 2
    assert row.model["orb_tol"] == 1e-8 and row.model["max_macro"] == 50
    assert [(s.id, s.charge, s.spin) for s in row.systems] == [("h2", 0, 0), ("water", 0, 0)]
    assert [p.id for p in row.participants] == ["atv.cpu", "pyscf.cpu"]
    assert {c.observable: c.atol for c in row.checks} == {
        "energy_hartree": 1e-8, "hf_energy_hartree": 1e-8, "correlation_energy_hartree": 1e-8}


def test_casscf_accounting_rejects_error_below_oracle_tolerance():
    with pytest.raises(ScientificFailure):
        _correlation_observables(-1, -1.25, -0.25 + 2e-12, accounting_atol=1e-12)
