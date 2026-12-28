import pytest

from benchmarks.scf.dft import atv_adapter, row


def test_b2plyp_requires_both_energy_stages():
    from benchmarks.scf.bench_b2plyp import SPEC

    (item,) = SPEC.rows
    assert item.capability == "dft.b2plyp.energy"
    assert item.model["pyscf_xc"] == "0.53*HF + 0.47*GGA_X_B88 + 0.73*GGA_C_LYP"
    assert [len(s.atomic_numbers) for s in item.systems] == [3, 24, 48]
    assert {check.observable: check.atol for check in item.checks} == {
        "energy_hartree": 1e-6,
        "ks_hartree": 1e-6,
        "mp2_hartree": 1e-6,
        "pt2_hartree": 1e-6,
    }
    assert {p.id for p in item.participants if p.required} == {"atv.cpu", "pyscf.cpu"}
    with pytest.raises(ValueError, match="unsupported"):
        row("UKS", "B2PLYP", "double_hybrid", ["water"])


def test_b2plyp_adapter_rejects_inconsistent_spin_scaling(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    from benchmarks.scf.bench_b2plyp import SPEC
    from benchmarks.scf.hf import ScientificFailure

    (item,) = SPEC.rows
    cpu = next(p for p in item.participants if p.id == "atv.cpu")
    native = MagicMock()
    solver = native.RKS.return_value
    solver.xc = "B2PLYP"
    solver.energy.return_value = -10.0
    result = solver.b2plyp.return_value
    result.e_corr_os, result.e_corr_ss = -0.8, -0.2
    result.e_corr, result.e_tot = -1.0, -11.0
    monkeypatch.setitem(sys.modules, "atomiverse.scf", native)
    monkeypatch.setitem(sys.modules, "molpy", MagicMock())
    monkeypatch.setitem(sys.modules, "threadpoolctl", MagicMock())
    with pytest.raises(ScientificFailure, match="decomposition"):
        atv_adapter(item, item.systems[0], cpu, 1)()
    solver.b2plyp.assert_called_once()
    solver.run.assert_not_called()
