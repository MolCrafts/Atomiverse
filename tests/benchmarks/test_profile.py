"""Chrome trace export of an atomiverse.profile/1 document."""

from __future__ import annotations

import json

import pytest

from benchmarks.framework.profile import to_chrome_trace, write_chrome_trace

PROFILE = {
    "schema": "atomiverse.profile/1",
    "backend": "cpu",
    "level": "trace",
    "clock": "steady_clock",
    "ranks": 1,
    "steps": 2,
    "loop_seconds": 1e-5,
    "dropped_samples": 0,
    "incomplete": False,
    "sites": [
        {
            "key": "md/force/lj/cut",
            "node": "md",
            "phase": "force",
            "component": "lj/cut",
            "scope": "",
            "category": "pair",
        },
        {
            "key": "md/final_integrate/nve",
            "node": "md",
            "phase": "final_integrate",
            "component": "nve",
            "scope": "",
            "category": "modify",
        },
    ],
    "gauges": {"nlocal": 8, "nghost": 0},
    "trace": [
        {"site": 0, "step": 1, "t0_ns": 1000, "t1_ns": 3000, "stream": "main"},
        {"site": 1, "step": 1, "t0_ns": 3000, "t1_ns": 3500, "stream": "main"},
    ],
}


def test_trace_events_become_complete_events_in_microseconds():
    trace = to_chrome_trace(PROFILE)
    events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert [(e["name"], e["ts"], e["dur"], e["cat"]) for e in events] == [
        ("md/force/lj/cut", 1.0, 2.0, "pair"),
        ("md/final_integrate/nve", 3.0, 0.5, "modify"),
    ]
    assert events[0]["args"]["step"] == 1


def test_a_perf_result_carries_its_profile(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps([{"schema": "atomiverse.perf-result/1", "profile": PROFILE}]))
    assert write_chrome_trace(path, tmp_path / "trace.json") == 4


def test_a_profile_without_trace_events_is_refused():
    with pytest.raises(ValueError, match="--timing trace"):
        to_chrome_trace(PROFILE | {"level": "components", "trace": []})
