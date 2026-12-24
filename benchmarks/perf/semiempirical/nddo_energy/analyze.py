"""Summarize an NDDO energy run and its full-process Nsight captures.

Usage: python -m benchmarks.perf.semiempirical.nddo_energy.analyze RAW_DIRECTORY > summary.json
Required: energy.json, provenance.json, executable.sha256, CMakeCache.txt,
          numerical-sources.sha256 and {am1,rm1}-48-full{.sqlite,.nsys-rep,-profile.json}.
Only the Python standard library is used. SQLite files are opened read-only.
The trace-window SQL lives in benchmarks/framework/nsight.py.
Environment metadata is deliberately selected, never copied wholesale.
"""

import hashlib
import json
import sqlite3
import statistics
import sys
from pathlib import Path

from benchmarks.framework.nsight import BOUNDARY_QUERY, QUERIES, WINDOW_QUERIES


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def result_delta(a, b):
    assert len(a["charges_e"]) == len(b["charges_e"])
    return {
        "energy_ev": abs(a["energy_ev"] - b["energy_ev"]),
        "max_charge_e": max(abs(x-y) for x, y in zip(a["charges_e"], b["charges_e"])),
    }


def samples_summary(samples):
    if not samples:
        return None
    seconds = [x["seconds"] for x in samples]
    iterations = [x["iterations"] for x in samples]
    return {
        "calls": len(samples),
        "seconds_min": min(seconds),
        "seconds_median": statistics.median(seconds),
        "seconds_max": max(seconds),
        "iterations": iterations,
        "iterations_total": sum(iterations),
    }


def main(raw):
    energy = json.loads((raw / "energy.json").read_text())
    report = {
        **json.loads((raw / "provenance.json").read_text()),
        "metadata": {k: v for k, v in energy.items() if k != "series"},
        "file_sha256": {},
        "timings_unprofiled": [],
        "scientific_comparisons": [],
        "full_process_traces": {},
        "sql_queries": QUERIES,
        "full_process_boundary_query": BOUNDARY_QUERY,
        "full_process_window_queries": WINDOW_QUERIES,
        "limitations": [
            "One job, fixed geometry; no repeated/reversed revision experiment or speedup claim.",
            "Resident output vectors are checked only after the timed range; per-step vectors are unavailable.",
            "Only captured runtime API allocation/free names are counted; no allocator callchains, host malloc/new trace or separate driver API table.",
            "GPU memory usage and UVM page-fault collection were off; peak/live memory and implicit migrations cannot be determined.",
            "Absence of visible allocation calls cannot identify application versus library allocation ownership.",
        ],
    }
    lookup = {}
    for series in energy["series"]:
        key = (series["method"], series["atoms"], series["backend"], series["scope"])
        lookup[key] = series
        report["timings_unprofiled"].append({
            **{k: series[k] for k in ("method", "atoms", "backend", "scope")},
            "cold": samples_summary(series["cold"]),
            "warm": samples_summary(series["warm"]),
        })
    for method in ("am1", "rm1"):
        for atoms in (3, 12, 24, 48):
            cpu = lookup[method, atoms, "cpu", "host_frame_energy_charge"]
            for scope in ("host_frame_energy_charge", "resident_evaluate_energy_intent"):
                gpu = lookup[method, atoms, "cuda", scope]
                comparison = {"method": method, "atoms": atoms, "cuda_scope": scope,
                              "final_delta": result_delta(cpu["final_result"], gpu["final_result"])}
                if scope == "host_frame_energy_charge":
                    pairs = [result_delta(a["result"], b["result"])
                             for kind in ("cold", "warm")
                             for a, b in zip(cpu[kind], gpu[kind])]
                    comparison["all_25_paired_calls_max_delta"] = {
                        k: max(row[k] for row in pairs) for k in pairs[0]}
                for delta in ([comparison["final_delta"]]
                              + ([comparison["all_25_paired_calls_max_delta"]]
                                 if scope == "host_frame_energy_charge" else [])):
                    assert delta["energy_ev"] <= energy["compare_energy_tol_ev"]
                    assert delta["max_charge_e"] <= energy["compare_charge_tol_e"]
                report["scientific_comparisons"].append(comparison)
    for filename in ("energy.json", "provenance.json", "executable.sha256",
                     "CMakeCache.txt", "numerical-sources.sha256"):
        report["file_sha256"][filename] = sha256(raw / filename)
    for method in ("am1", "rm1"):
        for suffix in (".sqlite", ".nsys-rep", "-profile.json"):
            filename = f"{method}-48-full{suffix}"
            report["file_sha256"][filename] = sha256(raw / filename)
        database = raw / f"{method}-48-full.sqlite"
        connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        boundaries = [dict(row) for row in connection.execute(BOUNDARY_QUERY)]
        assert len(boundaries) == 2 and boundaries[0]["api"].startswith("cudaProfilerStart")
        assert boundaries[1]["api"].startswith("cudaProfilerStop")
        assert all(row["returnValue"] == 0 for row in boundaries)
        parameters = {"lo": boundaries[0]["end"], "hi": boundaries[1]["start"]}
        schema = {row[0]: row[1] for row in connection.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name")}
        trace = {"schema": {name: schema[name] for name in (
                     "CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_MEMCPY",
                     "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMSET",
                     "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")},
                 "profiler_api_boundaries": boundaries, "window_parameters_ns": parameters,
                 "window": {name: [dict(row) for row in connection.execute(query, parameters)]
                            for name, query in WINDOW_QUERIES.items()},
                 "whole_process": {name: [dict(row) for row in connection.execute(QUERIES[name])]
                                   for name in ("allocation_apis", "diagnostic_warnings_errors",
                                                "capture_flags", "export_metadata")}}
        connection.close()
        window = trace["window"]
        assert not trace["whole_process"]["diagnostic_warnings_errors"]
        assert window["duplicate_runtime_correlations"][0]["duplicate_ids"] == 0
        assert all(row["nonzero_return_values"] == 0 for row in window["runtime"])
        final_sync = window["final_sync"][0]
        assert final_sync["returnValue"] == 0
        for activity in ("kernel", "memcpy", "memset", "synchronization"):
            assert window[activity + "_api_correlated"][0]["events_outside_window"] == 0
            assert window[activity + "_overlapping_other_api"][0]["events"] == 0
            assert window[activity + "_api_correlated"][0]["last_end_ns"] <= final_sync["end"]
        profile = json.loads((raw / f"{method}-48-full-profile.json").read_text())
        resident = next(s for s in profile["series"]
                        if s["scope"] == "resident_evaluate_energy_intent")
        trace["profiled_warm_samples"] = samples_summary(resident["warm"])
        trace["final_delta_vs_unprofiled_resident"] = result_delta(
            lookup[method, 48, "cuda", "resident_evaluate_energy_intent"]["final_result"],
            resident["final_result"])
        trace["host_to_device_events"] = sum(
            row["events"] for row in window["memcpy"] if row["direction"] == "Host-to-Device")
        trace["visible_allocator_api_calls"] = sum(row["calls"] for row in window["allocation_apis"])
        report["full_process_traces"][method] = trace
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
