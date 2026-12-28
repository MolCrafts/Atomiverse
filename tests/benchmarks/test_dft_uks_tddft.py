import pytest


def test_uks_tddft_matches_spin_conserving_response_dimensions():
    from benchmarks.scf.bench_uks_tddft import SPEC

    oxygen, cluster = SPEC.rows
    assert oxygen.model["n_states"] == 5
    assert cluster.model["n_states"] == 24 * (31 - 24) + 22 * (31 - 22)
    for item in SPEC.rows:
        assert item.task == "tddft" and item.systems[0].spin == 2
        assert item.model["method"] == "UKS" and item.model["xc"] == "LSDA"
        assert {c.observable: c.atol for c in item.checks} == {
            "energy_hartree": 1e-8,
            "excitation_ev": 1e-4,
        }


def test_uks_tddft_standalone_report_uses_its_catalog_entry(monkeypatch, tmp_path):
    import runpy
    from unittest.mock import Mock

    from benchmarks.scf import bench_uks_tddft

    campaign = Mock()
    campaign.return_value.summary = {"complete": True}
    monkeypatch.setattr("benchmarks.framework.execution.run_campaign", campaign)
    monkeypatch.setattr("benchmarks.framework.reporting.report", Mock())
    monkeypatch.setattr("sys.argv", ["bench_uks_tddft", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(bench_uks_tddft.__file__, run_name="__main__")
    assert exit_info.value.code == 0
    entry, = campaign.call_args.kwargs["catalog"]["capabilities"]
    assert entry["id"] == "excited-states.uks-tddft"
    assert entry["chapter"] == "excited-states.md" and entry["scope"]
    assert entry["cpu"] == "implemented" and entry["cuda"] == "not_implemented"
