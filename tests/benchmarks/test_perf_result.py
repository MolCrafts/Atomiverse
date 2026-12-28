"""PerfResult: the schema contract between atv_perf and the Python layer."""

from __future__ import annotations

import copy

import pytest
from perf_helpers import RAW
from pydantic import ValidationError

from benchmarks.framework.perf import PerfResult, Sample, summarize


def test_raw_harness_object_validates_and_round_trips():
    r = PerfResult.model_validate(copy.deepcopy(RAW))
    assert r.case.id == "md.residency" and r.checks[0].passed
    assert r.device.cc == "8.0" and r.build.cuda_prec_mode == "double"
    dumped = r.dump()
    assert dumped["schema"] == "atomiverse.perf-result/1" and dumped["checks"][0]["pass"] is True
    assert PerfResult.model_validate(dumped) == r


@pytest.mark.parametrize(
    "path,value",
    [
        (("status",), "fast"),
        (("schema",), "atomiverse.perf-result/2"),
        (("case", "scope"), "whole_program"),
        (("checks", 0, "kind"), "self_consistency"),
        (("samples", 0, "units"), 0),
    ],
)
def test_contract_violations_are_rejected(path, value):
    raw = copy.deepcopy(RAW)
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        PerfResult.model_validate(raw)


def test_unknown_fields_are_rejected():
    raw = copy.deepcopy(RAW) | {"speedup": 2.0}
    with pytest.raises(ValidationError):
        PerfResult.model_validate(raw)


def test_cpu_result_has_no_device():
    raw = copy.deepcopy(RAW)
    raw["case"]["backend"], raw["device"] = "cpu", None
    assert PerfResult.model_validate(raw).device is None


def test_statistics_are_seeded_and_robust():
    samples = [
        Sample(seconds=s, units=400, unit="step", start_unix_s=0, end_unix_s=s) for s in (1.0, 1.1, 0.9, 1.05, 5.0)
    ]
    s = summarize(samples)
    assert s.n == 5 and s.median_s == 1.05 and s.min_s == 0.9 and s.max_s == 5.0
    assert s.mad_s == pytest.approx(0.05)
    assert s.median_per_unit_s == pytest.approx(1.05 / 400)
    assert s.ci_low_s <= s.median_s <= s.ci_high_s
    assert summarize(samples) == s  # same seed, same interval


def test_statistics_refuse_mixed_units():
    with pytest.raises(ValueError, match="same units"):
        summarize(
            [
                Sample(seconds=1, units=400, unit="step", start_unix_s=0, end_unix_s=1),
                Sample(seconds=1, units=200, unit="step", start_unix_s=1, end_unix_s=2),
            ]
        )
