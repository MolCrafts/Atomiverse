"""Selected CI declaration and spin-product contracts without a solver."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.framework.comparison import compare_values
from benchmarks.scf.bench_selected_ci import SPEC
from benchmarks.scf.hf import ScientificFailure, _selected_state


def test_selection_and_pruning_pairs_preserve_the_small_system_matrix():
    assert len({row.id for row in SPEC.rows}) == 6
    assert [
        (row.model["ci"]["select_cutoff"], row.model["ci"]["ci_coeff_cutoff"])
        for row in SPEC.rows
    ] == [
        (0.1, 0.01),
        (0.008, 0.0001),
        (0.002, 0.0001),
        (0.001, 0.0001),
        (0.0001, 0.00001),
        (0, 0),
    ]
    for row in SPEC.rows:
        assert [s.id for s in row.systems if "acceptance" in s.tiers] == [
            "H2",
            "H6",
            "H8",
        ]
        assert [s.id for s in row.systems if "smoke" in s.tiers] == ["H2"]
        assert any(p.id == "atv.cuda" and p.available for p in row.participants)
        assert [p.id for p in row.participants if p.required] == [
            "atv.cpu",
            "pyscf.cpu",
        ]
        assert row.model["conv_tol"] == row.model["ci"]["tol"] == 1e-12
        assert row.reference == "pyscf.cpu"
        checks = {c.observable: c for c in row.checks}
        assert checks["energy_hartree"].atol == 1e-8
        for spin in ("alpha", "beta"):
            check = checks[spin]
            assert not compare_values([2, 1], [1, 2], check.atol, check.rtol)["pass"]
    assert [
        s.id for row in SPEC.rows for s in row.systems if "performance" in s.tiers
    ] == ["H8", "H14"]


@pytest.mark.parametrize(
    "norm,residual,missing",
    [
        (1.00001, 0, False),
        (1, 1.1e-6, False),
        (1, np.nan, False),
        (1, 0, True),
    ],
)
def test_selected_state_rejects_bad_results_and_incomplete_settings(
    norm, residual, missing
):
    row = SPEC.rows[0].model_copy(deep=True)
    solver = SimpleNamespace(**row.model["ci"])
    if missing:
        del row.model["ci"]["start_tol"]
    with pytest.raises(ScientificFailure):
        _selected_state(
            row,
            solver,
            -1,
            np.array([[norm]]),
            np.array([1]),
            np.array([1]),
            converged=True,
            tol=solver.tol,
            residual=residual,
        )
