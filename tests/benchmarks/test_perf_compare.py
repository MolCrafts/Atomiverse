"""Eligibility rules and verdicts of perf compare (synthetic samples)."""

from __future__ import annotations

import json

import pytest
from perf_helpers import result, snapshot

from benchmarks.framework.perf import compare, compare_paths, comparison_table, merge

BASE = [0.0230, 0.0231, 0.0229, 0.0230, 0.0232, 0.0230, 0.0231]


def test_regressed():
    row = compare(result(BASE), result([s * 1.20 for s in BASE]))
    assert row.verdict == "regressed"
    assert row.ratio == pytest.approx(1.20, rel=1e-3) and row.ci_low > 1.03


def test_improved():
    row = compare(result(BASE), result([s * 0.80 for s in BASE]))
    assert row.verdict == "improved" and row.ci_high < 0.97


def test_unchanged():
    row = compare(result(BASE), result(list(reversed(BASE))))
    assert row.verdict == "unchanged" and 0.97 <= row.ci_low <= row.ci_high <= 1.03


def test_inconclusive_when_noise_straddles_the_threshold():
    noisy = [0.020, 0.030, 0.022, 0.029, 0.021, 0.031, 0.025]
    assert compare(result(BASE), result(noisy)).verdict == "inconclusive"


def test_difference_below_the_noise_floor_is_not_material():
    row = compare(result(BASE), result([s * 1.20 for s in BASE]), floor_seconds=0.01)
    assert row.verdict == "inconclusive"


def test_ineligible_on_gpu_mismatch():
    row = compare(result(BASE), result(BASE, name="NVIDIA GeForce RTX 5090"))
    assert row.verdict == "ineligible" and "GPU differs" in row.reason and row.ratio is None


def test_wrong_answer_never_gets_a_ratio():
    for a, b in (
        (result(BASE, status="wrong_answer"), result(BASE)),
        (result(BASE), result(BASE, status="wrong_answer")),
    ):
        row = compare(a, b)
        assert row.verdict == "ineligible" and "wrong_answer" in row.reason
        assert row.ratio is None and row.ci_low is None and row.median_a_s is None


def test_throttle_is_ineligible():
    row = compare(result(BASE), result(BASE, reasons=0x4))
    assert row.verdict == "ineligible" and "sw_power_cap" in row.reason


def test_sm_clock_change_between_runs_is_ineligible():
    row = compare(result(BASE), result(BASE, sm=1200.0))
    assert row.verdict == "ineligible" and "SM clock differs" in row.reason


def test_clock_ramp_before_the_samples_is_not_contamination():
    assert compare(result(BASE, setup_reasons=0x4), result(BASE)).verdict == "unchanged"


def test_readings_between_merged_rounds_do_not_count():
    rounds = [result(BASE[:3]), result(BASE[3:])]
    rounds[1].gpu_clocks.during.append(snapshot(2.45, 1100.0, 0x8))  # outside every sample interval
    for s in rounds[1].samples:
        s.start_unix_s, s.end_unix_s = s.start_unix_s + 2.0, s.end_unix_s + 2.0
    assert compare(merge(rounds), result(BASE)).verdict == "unchanged"


def test_no_clock_reading_inside_the_samples_is_ineligible():
    short = result(BASE)
    for s in short.samples:
        s.start_unix_s, s.end_unix_s = 0.1, 0.2
    row = compare(short, result(BASE))
    assert row.verdict == "ineligible" and "no GPU clock reading" in row.reason


def test_idle_and_clock_settings_are_not_contamination():
    assert compare(result(BASE, reasons=0x2), result(BASE, reasons=0x100)).verdict == "unchanged"


def test_fewer_than_five_samples_is_ineligible():
    row = compare(result(BASE[:4]), result(BASE))
    assert row.verdict == "ineligible" and "4 samples" in row.reason


def test_without_twin_or_oracle_check_is_unverified():
    row = compare(result(BASE, twin=False), result([s * 1.2 for s in BASE], twin=False))
    assert row.verdict == "unverified" and row.ratio is None and row.median_b_s is not None


def test_precision_mode_mismatch_is_ineligible():
    b = result(BASE)
    b.build.cuda_prec_mode = "mixed"
    assert "cuda_prec_mode differs" in compare(result(BASE), b).reason


def test_results_pair_by_case_variant_and_params(tmp_path):
    for side, seconds in (("a", BASE), ("b", [s * 1.2 for s in BASE])):
        (tmp_path / side).mkdir()
        (tmp_path / side / "md.residency--lj-nve.json").write_text(json.dumps(result(seconds).dump()))
    comparison = compare_paths(tmp_path / "a", tmp_path / "b")
    assert [r.verdict for r in comparison.rows] == ["regressed"]
    assert "regressed" in comparison_table(comparison)
    other = result(BASE)
    other.case.params.steps = 800
    (tmp_path / "b" / "md.residency--lj-nve.json").write_text(json.dumps(other.dump()))
    with pytest.raises(ValueError, match="no result in A pairs"):
        compare_paths(tmp_path / "a", tmp_path / "b")


def test_case_options_are_part_of_the_pairing_key(tmp_path):
    a, b = result(BASE), result(BASE)
    b.case.params.options = {"input": "other.input"}
    assert a.key() != b.key()
    b.case.params.options = {}
    assert a.key() == b.key()


def test_merge_pools_rounds_and_keeps_the_worst_status():
    merged = merge([result(BASE[:3]), result(BASE[3:], status="wrong_answer")])
    assert len(merged.samples) == len(BASE) and merged.status == "wrong_answer"
    assert merged.statistics.n == len(BASE)
