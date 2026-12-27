"""Unit checks for the block uncertainty and independent moment gates."""

import numpy as np
import pytest

from benchmarks.compare.csvr.compare import (
    BLOCKS,
    STEPS,
    comparisons,
    moments,
    paired_error,
)


def test_moments_uses_unbiased_variance_and_independent_blocks():
    widths = np.arange(1, BLOCKS + 1, dtype=float)
    samples = widths[:, None] * np.tile([0.0, 2.0], len(STEPS) // 2)
    estimates, errors = moments(samples)
    expected = np.stack([widths, widths**2 * 128 / 127])
    np.testing.assert_allclose(estimates, expected.mean(axis=1))
    np.testing.assert_allclose(errors, expected.std(axis=1, ddof=1) / 8)


@pytest.mark.parametrize(
    "bad", [np.ones((64, 127)), np.ones((64, 128)), np.full((64, 128), np.nan)]
)
def test_moments_rejects_invalid_samples(bad):
    with pytest.raises(ValueError):
        moments(bad)


def test_comparisons_detects_shift_and_combines_independent_errors():
    samples = np.random.default_rng(71).gamma(10.5, size=(64, 128))
    results = list(comparisons(samples + 1.5, samples, 10.5))
    failures = {(r["statistic"], r["check"]) for r in results if not r["passed"]}
    assert failures == {("mean", "cpu-canonical"), ("mean", "cpu-lammps")}
    pair = next(r for r in results if r["check"] == "cpu-lammps")
    assert pair["threshold"] == pytest.approx(5 * np.sqrt(2) * pair["cpu_se"])


def test_comparisons_labels_cuda_and_detects_shift():
    samples = np.random.default_rng(71).gamma(10.5, size=(64, 128))
    results = list(comparisons(samples + 1.5, samples, 10.5, "cuda"))
    assert all("cuda" in row and "cuda_se" in row for row in results)
    assert {r["check"] for r in results if not r["passed"]} == {
        "cuda-canonical",
        "cuda-lammps",
    }


def test_paired_error_detects_one_wrong_step_even_with_identical_moments():
    samples = np.random.default_rng(71).gamma(10.5, size=(64, 128))
    assert paired_error(samples, samples) == 0
    changed = samples.copy()
    changed[0, :2] = samples[0, 1::-1]
    with pytest.raises(ValueError, match="mismatch"):
        paired_error(changed, samples)
