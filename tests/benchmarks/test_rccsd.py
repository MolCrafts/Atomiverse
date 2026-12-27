"""Restricted CCSD benchmark settings and gates."""
from benchmarks.scf.bench_rccsd import SPEC


def test_rccsd_rows_match_all_electron_energy_pins():
    jacobi, diis = SPEC.rows
    for row, enabled in ((jacobi, False), (diis, True)):
        assert row.capability == "post-hf.rccsd.energy"
        assert row.model["method"] == "RHF" and row.model["correlation"] == "CCSD"
        assert row.model["basis"] == "STO-3G" and row.model["cartesian"]
        assert row.model["ccsd"] == {"diis": enabled, "tol": 1e-10, "max_iter": 100}
        assert [s.id for s in row.systems] == ["he", "h2", "water", "water_chain16"]
        assert [p.id for p in row.participants] == ["atv.cpu", "atv.cuda", "pyscf.cpu"]
        assert row.reference == "pyscf.cpu"
        assert {c.observable: c.atol for c in row.checks} == {
            "energy_hartree": 1e-6, "hf_energy_hartree": 1e-6, "correlation_energy_hartree": 1e-6}
