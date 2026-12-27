"""The two NEVPT2 references exercise empty and nonempty external spaces."""
from benchmarks.scf.bench_nevpt2 import SPEC


def test_nevpt2_compares_pt2_independently_of_casscf():
    row, large = SPEC.rows
    assert large.model["basis"] == "def2-TZVPPD" and not large.model["cartesian"]
    assert row.model["ncas"] == row.model["nelecas"] == 2
    assert row.model["cartesian"] and row.model["correlation"] == "NEVPT2"
    assert [s.id for s in row.systems] == ["h2", "water"]
    assert [p.id for p in row.participants] == ["atv.cpu", "pyscf.cpu"]
    assert {c.observable: c.atol for c in row.checks} == dict.fromkeys(
        ["energy_hartree", "hf_energy_hartree", "correlation_energy_hartree",
         "casscf_correlation_hartree", "pt2_hartree"], 1e-8)
