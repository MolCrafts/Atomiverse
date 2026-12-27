"""Scoped HF campaign checks with synthetic worker records."""

import pytest

from benchmarks.framework.specification import Cell, Observation
from benchmarks.scf.hf_clean import check_build, check_cells, selection


def test_selection_covers_cpu_catalogue_and_preserves_original_tiers():
    specs, catalog, policy = selection()
    rows = {r.id: r for spec in specs for r in spec.rows}
    assert len(rows) == 17
    assert set(rows) == {rid for c in catalog["capabilities"] for rid in c["cpu_rows"]}
    assert sum(len(r.systems) for r in rows.values()) == 23
    for r in rows.values():
        assert {p.id for p in r.participants} == {"atv.cpu", "pyscf.cpu"}
        assert all("performance" in s.tiers for s in r.systems)
    zinc = rows["rhf.def2tzvppd.cartesian.forces"]
    assert zinc.model["conv_tol_grad"] == 1e-11
    assert "performance" not in policy[zinc.id]["systems"][0]["tiers"]


@pytest.mark.parametrize("fault", ["duplicate", "chapter", "orphan", "cpu_rows"])
def test_selection_rejects_invalid_hf_catalogue(monkeypatch, fault):
    _, catalog, _ = selection()
    capabilities = catalog["capabilities"]
    if fault == "duplicate":
        capabilities.append(capabilities[0])
    elif fault == "chapter":
        capabilities[0]["chapter"] = "missing.md"
    elif fault == "orphan":
        capabilities[0]["rows"].append("unknown")
    else:
        capabilities[0]["cpu_rows"].pop()
    monkeypatch.setattr("benchmarks.scf.hf_clean.tomllib.load", lambda stream: catalog)
    with pytest.raises(ValueError, match="HF|chapter"):
        selection()


def test_check_build_requires_clean_source_and_cpu_receipt():
    receipt = dict(
        dirty=False,
        cmake_settings=dict(
            ATV_BUILD_HF="ON", ATV_BUILD_CUDA="OFF", ATV_BUILD_PYTHON="ON"
        ),
    )
    check_build(dict(dirty=False), receipt)
    with pytest.raises(ValueError):
        check_build(dict(dirty=True), receipt)
    with pytest.raises(ValueError):
        check_build(dict(dirty=False), dict(receipt, dirty=True))
    receipt["cmake_settings"]["ATV_BUILD_CUDA"] = "ON"
    with pytest.raises(ValueError):
        check_build(dict(dirty=False), receipt)


@pytest.mark.parametrize(
    "fault", ["empty", "missing", "duplicate", "binary", "commit", "dirty"]
)
def test_check_cells_rejects_incomplete_or_misattributed_samples(fault):
    policy = {"r": {"systems": [dict(id="s", tiers=["acceptance"])]}}
    receipt = dict(commit="a" * 40, binary_sha256="b" * 64)
    meta = dict(
        git_commit=receipt["commit"],
        git_dirty=False,
        resource_mismatch=False,
        binary_sha256=receipt["binary_sha256"],
        binaries_sha256={"libcgto": "c" * 64},
    )
    cells = [
        Cell(
            row_id="r",
            system_id="s",
            participant_id=p,
            required=True,
            numerical="pass",
            observations=[
                Observation(
                    phase="warm" if i else "cold",
                    repeat=i,
                    status="completed",
                    metadata=meta,
                )
                for i in range(6)
            ],
        )
        for p in ("atv.cpu", "pyscf.cpu")
    ]
    check_cells(cells, policy, receipt)
    obs = cells[0].observations
    if fault == "empty":
        cells.clear()
    elif fault == "missing":
        obs.pop()
    elif fault == "duplicate":
        obs[-1] = obs[1]
    elif fault == "binary":
        obs[-1].metadata["binary_sha256"] = "d" * 64
    elif fault == "commit":
        obs[-1].metadata["git_commit"] = "e" * 40
    else:
        obs[-1].metadata["git_dirty"] = True
    with pytest.raises(ValueError):
        check_cells(cells, policy, receipt)
