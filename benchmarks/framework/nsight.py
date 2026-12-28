"""Nsight Systems / Nsight Compute captures of atv_perf cases, and their analysis.

`profile nsys` runs one atv_perf case under `nsys profile` with the capture
window the harness opens (cudaProfilerStart/Stop around its samples, each
sample an NVTX range `atv_perf/sample/<k>`), exports SQLite and summarizes:

* top kernels by total time, count and share of the window;
* NVTX ranges of the `atomiverse` domain by key (the Profile site keys);
* memcpy bytes by direction; runtime API calls per step;
* optional audits: `residency` (iron law 10: the stepping thread neither
  synchronizes, allocates nor copies to pageable memory before its last
  launch of the sample) and `window` (a full-process capture: profiler
  boundaries, failed APIs, activity crossing the window, logical GPU memory
  events; the resident-window checks of the NDDO harnesses).

`profile ncu` runs the case under `ncu` (capture from cudaProfilerStart,
optionally filtered to one NVTX key) and tabulates per kernel: duration,
SM and DRAM throughput as % of peak, achieved occupancy, registers per
thread and shared memory per block.

Standard library only; SQLite files are opened read-only.
"""

from __future__ import annotations

import collections
import csv
import io
import itertools
import json
import re
import sqlite3
import subprocess
from pathlib import Path

SAMPLE_RANGE = "atv_perf/sample/0"
DOMAIN = "atomiverse"
NVTX_PUSH_POP = 59
NVTX_DOMAIN_CREATE = 75
FORBIDDEN = {
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
    "cudaDeviceSynchronize",
    "cudaMemcpy",
    "cudaMemset",
    "cudaMemcpyToSymbol",
    "cudaMemcpyFromSymbol",
    "cudaMalloc",
    "cudaFree",
    "cudaMallocHost",
    "cudaFreeHost",
    "cudaHostAlloc",
    "cudaMallocManaged",
}
LAUNCHES = {"cudaLaunchKernel", "cudaLaunchKernelExC", "cudaGraphLaunch"}
AUDITS = ("residency", "window")

QUERIES = {
    "memcpy": """
SELECT e.label AS direction, m.bytes AS bytes_per_copy,
       COUNT(*) AS events, SUM(m.bytes) AS total_bytes,
       SUM(m.end-m.start) AS summed_duration_ns
FROM CUPTI_ACTIVITY_KIND_MEMCPY m
JOIN ENUM_CUDA_MEMCPY_OPER e ON e.id=m.copyKind
GROUP BY e.label,m.bytes ORDER BY e.label,m.bytes
""",
    "runtime": """
SELECT s.value AS api, COUNT(*) AS calls,
       SUM(r.end-r.start) AS summed_duration_ns,
       COUNT(r.callchainId) AS calls_with_callchain,
       SUM(r.returnValue != 0) AS nonzero_return_values
FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
GROUP BY s.value ORDER BY s.value
""",
    "allocation_apis": """
SELECT s.value AS api, COUNT(*) AS calls,
       SUM(r.end-r.start) AS summed_duration_ns
FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
WHERE LOWER(s.value) LIKE '%alloc%' OR LOWER(s.value) LIKE '%free%'
GROUP BY s.value ORDER BY s.value
""",
    "runtime_bounds": """
SELECT MIN(start) AS first_start_ns, MAX(end) AS last_end_ns,
       MAX(end)-MIN(start) AS observed_api_span_ns
FROM CUPTI_ACTIVITY_KIND_RUNTIME
""",
    "kernels": """
SELECT COUNT(*) AS events, COUNT(DISTINCT streamId) AS distinct_streams
FROM CUPTI_ACTIVITY_KIND_KERNEL
""",
    "diagnostic_warnings_errors": """
SELECT d.severity, d.text FROM DIAGNOSTIC_EVENT d
JOIN ENUM_DIAGNOSTIC_SEVERITY_LEVEL e ON e.id=d.severity
WHERE e.label IN ('Warning','Error') ORDER BY d.timestamp
""",
    "capture_flags": """
SELECT name,value FROM META_DATA_CAPTURE
WHERE name IN ('DEVICE_DISPLAY_NAME','PROCESS_0:COLLECT_CUDA_TRACE',
'PROCESS_0:COLLECT_CPU_TRACE','PROCESS_0:COLLECT_GPU_MEMORY_USAGE',
'PROCESS_0:COLLECT_UVM_CPU_PAGE_FAULTS','PROCESS_0:COLLECT_UVM_GPU_PAGE_FAULTS',
'PROCESS_0:CUDA_SKIP_SOME_API_CALLS','SHOW_BACKTRACE') ORDER BY name
""",
    "export_metadata": """
SELECT name,value FROM META_DATA_EXPORT
WHERE name IN ('EXPORT_PRODUCT_VERSION','EXPORT_SCHEMA_VERSION',
'EXPORT_TIME_UTC','EXPORT_HOST') ORDER BY name
""",
}

BOUNDARY_QUERY = """
SELECT s.value AS api,r.start,r.end,r.correlationId,r.returnValue
FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
WHERE s.value LIKE 'cudaProfilerStart%' OR s.value LIKE 'cudaProfilerStop%'
ORDER BY r.start
"""
WINDOW_RUNTIME = """WITH scoped_runtime AS (
SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=:lo AND end<=:hi
) """
WINDOW_QUERIES = {
    name: WINDOW_RUNTIME + QUERIES[name].replace("CUPTI_ACTIVITY_KIND_RUNTIME r", "scoped_runtime r")
    for name in ("runtime", "allocation_apis")
}
WINDOW_QUERIES["memcpy"] = """WITH scoped_memcpy AS (
SELECT g.* FROM CUPTI_ACTIVITY_KIND_MEMCPY g
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=g.correlationId
WHERE r.start>=:lo AND r.end<=:hi
) """ + QUERIES["memcpy"].replace("CUPTI_ACTIVITY_KIND_MEMCPY m", "scoped_memcpy m")
WINDOW_QUERIES["final_sync"] = """
SELECT r.start,r.end,r.returnValue FROM CUPTI_ACTIVITY_KIND_RUNTIME r
JOIN StringIds s ON s.id=r.nameId
WHERE r.start>=:lo AND r.end<=:hi
AND (s.value LIKE 'cudaStreamSynchronize%' OR s.value LIKE 'cudaDeviceSynchronize%')
ORDER BY r.end DESC LIMIT 1
"""
WINDOW_QUERIES["duplicate_runtime_correlations"] = """
SELECT COUNT(*) AS duplicate_ids FROM (
SELECT correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME
GROUP BY correlationId HAVING COUNT(*)>1)
"""
for activity in ("KERNEL", "MEMCPY", "MEMSET", "SYNCHRONIZATION"):
    table = "CUPTI_ACTIVITY_KIND_" + activity
    WINDOW_QUERIES[activity.lower() + "_api_correlated"] = f"""
SELECT COUNT(*) AS events,MIN(g.start) AS first_start_ns,
       MAX(g.end) AS last_end_ns,COUNT(DISTINCT g.streamId) AS distinct_streams,
       SUM(g.start<:lo OR g.end>:hi) AS events_outside_window
FROM {table} g
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=g.correlationId
WHERE r.start>=:lo AND r.end<=:hi
"""
    WINDOW_QUERIES[activity.lower() + "_overlapping_other_api"] = f"""
SELECT COUNT(*) AS events FROM {table} g
LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=g.correlationId
WHERE g.start<:hi AND g.end>:lo
AND (r.start<:lo OR r.end>:hi OR r.correlationId IS NULL)
"""


def rows(db, query, parameters=()):
    return [dict(row) for row in db.execute(query, parameters)]


def api_summary(db, table, parameters=None):
    clause = "WHERE r.start>=:lo AND r.end<=:hi" if parameters else ""
    columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    callchains = "COUNT(r.callchainId)" if "callchainId" in columns else "NULL"
    failures = "SUM(r.returnValue!=0)" if "returnValue" in columns else "NULL"
    return rows(
        db,
        f"""
SELECT s.value api, COUNT(*) calls, SUM(r.end-r.start) summed_duration_ns,
       {failures} nonzero_return_values,
       {callchains} calls_with_callchain
FROM {table} r JOIN StringIds s ON s.id=r.nameId {clause}
GROUP BY s.value ORDER BY summed_duration_ns DESC
""",
        parameters or {},
    )


def memory_usage(db, schema, bounds):
    """Reconstruct observed live logical allocations, not reserved VRAM.

    Schema/enum labels come from the exported trace, not hard-coded enum IDs.
    See https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html
    CUDA_GPU_MEMORY_USAGE_EVENTS. Unsupported schemas fail explicitly.
    """
    table = "CUDA_GPU_MEMORY_USAGE_EVENTS"
    if table not in schema:
        raise ValueError("missing CUDA memory events: capture with --cuda-memory-usage=true")
    columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    required = {"start", "globalPid", "deviceId", "contextId", "address", "bytes", "memKind", "memoryOperationType"}
    if not required <= columns:
        raise ValueError(f"unsupported memory event schema: {columns}")
    events = rows(
        db,
        f"""
SELECT m.*, o.label operation, o.name operation_symbol, k.label memory_kind
FROM {table} m
LEFT JOIN ENUM_CUDA_DEV_MEM_EVENT_OPER o ON o.id=m.memoryOperationType
LEFT JOIN ENUM_CUDA_MEM_KIND k ON k.id=m.memKind ORDER BY m.start,m.rowid
""",
    )
    if not events:
        raise ValueError("memory collection produced no allocation events")
    if len(events) != db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]:
        raise ValueError("memory event enum join changed the raw event count")
    groups = {}
    window_events = {}
    for event in events:
        if event["operation"] is None or event["memory_kind"] is None:
            raise ValueError("memory event references an unknown enum value")
        if event["bytes"] < 0:
            raise ValueError("memory allocation/release size must be nonnegative")
        key = (event["globalPid"], event["deviceId"], event["memory_kind"])
        state = groups.setdefault(
            key,
            {
                "global_pid": key[0],
                "device_id": key[1],
                "memory_kind": key[2],
                "events": 0,
                "allocations": 0,
                "releases": 0,
                "observed_allocated_bytes": 0,
                "observed_released_bytes": 0,
                "observed_peak_live_bytes": 0,
                "observed_live_at_window_start_bytes": 0,
                "observed_peak_live_in_window_bytes": 0,
                "observed_live_at_window_end_bytes": 0,
                "first_event_ns": event["start"],
                "last_event_ns": event["start"],
                "issues": [],
                "live": {},
                "bytes_live": 0,
            },
        )
        time = event["start"]
        if bounds["lo"] <= time <= bounds["hi"]:
            event_key = (event["memory_kind"], event["operation"], event.get("name"), event["bytes"])
            summary = window_events.setdefault(
                event_key,
                {
                    "memory_kind": event["memory_kind"],
                    "operation": event["operation"],
                    "name": event.get("name"),
                    "bytes_per_event": event["bytes"],
                    "events": 0,
                    "total_bytes": 0,
                    "first_event_ns": time,
                    "last_event_ns": time,
                },
            )
            summary["events"] += 1
            summary["total_bytes"] += event["bytes"]
            summary["last_event_ns"] = time
        if time >= bounds["lo"]:
            state["observed_peak_live_in_window_bytes"] = (
                max(state["observed_peak_live_in_window_bytes"], state["bytes_live"])
                if time <= bounds["hi"]
                else state["observed_peak_live_in_window_bytes"]
            )
        address = (event["contextId"], event["address"])
        operation = (str(event["operation"]) + " " + str(event["operation_symbol"])).lower()
        size = event["bytes"]
        if "release" in operation or "free" in operation or "dealloc" in operation:
            state["releases"] += 1
            previous = state["live"].pop(address, None)
            if previous is None:
                state["issues"].append({"event_ns": time, "unmatched_release": event["address"], "bytes": size})
            else:
                if size not in (0, previous):
                    state["issues"].append({"event_ns": time, "release_size": size, "allocation_size": previous})
                state["bytes_live"] -= previous
                state["observed_released_bytes"] += previous
        elif "alloc" in operation:
            state["allocations"] += 1
            if address in state["live"]:
                state["issues"].append({"event_ns": time, "duplicate_live_allocation": event["address"]})
                state["bytes_live"] -= state["live"][address]
            state["live"][address] = size
            state["bytes_live"] += size
            state["observed_allocated_bytes"] += size
        else:
            raise ValueError(f"unsupported memory operation: {operation}")
        state["events"] += 1
        state["last_event_ns"] = time
        state["observed_peak_live_bytes"] = max(state["observed_peak_live_bytes"], state["bytes_live"])
        if time < bounds["lo"]:
            state["observed_live_at_window_start_bytes"] = state["bytes_live"]
            state["observed_peak_live_in_window_bytes"] = state["bytes_live"]
        if time <= bounds["hi"]:
            state["observed_live_at_window_end_bytes"] = state["bytes_live"]
            if time >= bounds["lo"]:
                state["observed_peak_live_in_window_bytes"] = max(
                    state["observed_peak_live_in_window_bytes"], state["bytes_live"]
                )
    for state in groups.values():
        state["observed_live_at_capture_end_bytes"] = state.pop("bytes_live")
        state["live_allocations_at_capture_end"] = len(state.pop("live"))
        state["allocation_pairing_complete"] = not state["issues"]
    return {
        "schema": schema[table],
        "event_count": len(events),
        "resident_window_event_count": sum(row["events"] for row in window_events.values()),
        "resident_window_events_by_kind_operation_name_size": list(window_events.values()),
        "operation_labels": rows(db, "SELECT * FROM ENUM_CUDA_DEV_MEM_EVENT_OPER"),
        "groups": list(groups.values()),
        "scope": "Observed logical allocations per process/device/memory kind; not driver reservations, complete VRAM, or application ownership.",
        "capture_covers_allocations_before_resident_window": events[0]["start"] < bounds["lo"],
    }


def window_report(db) -> dict:
    """Full-process capture: the window between cudaProfilerStart and Stop.
    Raises ValueError on the first violated window property."""
    schema = {
        row[0]: row[1] for row in db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name")
    }
    boundaries = rows(db, BOUNDARY_QUERY)
    if (
        len(boundaries) != 2
        or not boundaries[0]["api"].startswith("cudaProfilerStart")
        or not boundaries[1]["api"].startswith("cudaProfilerStop")
    ):
        raise ValueError("expected exactly one profiler interval (capture the whole process)")
    if any(row["returnValue"] for row in boundaries):
        raise ValueError("profiler marker API failed")
    bounds = {"lo": boundaries[0]["end"], "hi": boundaries[1]["start"]}
    whole, window = {}, {}
    for kind in ("RUNTIME", "DRIVER"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if table in schema:
            whole[kind.lower() + "_apis"] = api_summary(db, table)
            window[kind.lower() + "_apis"] = api_summary(db, table, bounds)
            for target in (whole, window):
                target[kind.lower() + "_allocation_apis"] = [
                    row
                    for row in target[kind.lower() + "_apis"]
                    if any(part in row["api"].lower() for part in ("alloc", "free", "memmap", "memunmap", "mempool"))
                ]
        else:
            whole[kind.lower() + "_apis"] = None
            window[kind.lower() + "_apis"] = None
    for name, query in WINDOW_QUERIES.items():
        window[name] = rows(db, query, bounds)
    kernel_query = """
SELECT s.value kernel, COUNT(*) calls, SUM(k.end-k.start) summed_duration_ns,
       MIN(k.end-k.start) min_duration_ns, MAX(k.end-k.start) max_duration_ns
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
{clause} GROUP BY s.value ORDER BY summed_duration_ns DESC
"""
    whole["kernels"] = rows(db, kernel_query.format(clause=""))
    window["kernels"] = rows(db, kernel_query.format(clause="WHERE k.start>=:lo AND k.end<=:hi"), bounds)
    for name in ("diagnostic_warnings_errors", "capture_flags", "export_metadata", "runtime_bounds"):
        whole[name] = rows(db, QUERIES[name])
    if whole["diagnostic_warnings_errors"]:
        raise ValueError(f"trace diagnostics require review: {whole['diagnostic_warnings_errors']}")
    if window["duplicate_runtime_correlations"][0]["duplicate_ids"]:
        raise ValueError("runtime correlations are not unique")
    sync = window["final_sync"]
    if not sync or sync[0]["returnValue"]:
        raise ValueError("window lacks a successful final synchronization")
    for activity in ("kernel", "memcpy", "memset", "synchronization"):
        event = window[activity + "_api_correlated"][0]
        if event["events_outside_window"] or window[activity + "_overlapping_other_api"][0]["events"]:
            raise ValueError(f"{activity} crosses the capture window boundary")
        if event["last_end_ns"] is not None and event["last_end_ns"] > sync[0]["end"]:
            raise ValueError(f"{activity} not completed by the final synchronization")
    whole["capture_settings"] = rows(
        db,
        "SELECT name,value FROM META_DATA_CAPTURE WHERE "
        "UPPER(name) LIKE '%CUDA%' OR UPPER(name) LIKE '%MEMORY%' "
        "OR UPPER(name) LIKE '%UVM%' ORDER BY name",
    )
    for kind in ("runtime", "driver"):
        if any(row["nonzero_return_values"] for row in (window[kind + "_apis"] or [])):
            raise ValueError(f"failed {kind} API inside the window")
    memory = memory_usage(db, schema, bounds)
    faults = {}
    for table, sql in schema.items():
        if "PAGE_FAULT" in table and not table.startswith("ENUM_"):
            cols = {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}
            fields = "COUNT(*) events"
            if "numberOfPageFaults" in cols:
                fields += ",SUM(numberOfPageFaults) reported_page_faults"
            faults[table] = {"schema": sql, "whole_process": rows(db, f'SELECT {fields} FROM "{table}"')}
    return {
        "profiler_boundaries": boundaries,
        "window_parameters_ns": bounds,
        "whole_process": whole,
        "window": window,
        "memory": memory,
        "page_fault_events": faults,
    }


def audit_window(db) -> dict:
    try:
        report = window_report(db)
    except ValueError as error:
        return {"passed": False, "errors": [str(error)]}
    return {"passed": True, "errors": [], **report}


# ──────────────────────────────────────────────────────── capture queries ──


def open_ro(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def table_names(db) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def base_api(name: str | None) -> str:
    return re.sub(r"_v\d+$", "", name or "")


def nvtx_ranges(db) -> list[dict]:
    """Push/pop ranges with their message and domain name."""
    domains = {
        r["domainId"]: r["text"]
        for r in db.execute("SELECT domainId, text FROM NVTX_EVENTS WHERE eventType=?", (NVTX_DOMAIN_CREATE,))
    }
    return [
        dict(r) | {"domain": domains.get(r["domainId"], "")}
        for r in db.execute(
            """
        SELECT n.start, n.end, n.globalTid, n.domainId, COALESCE(n.text, s.value) AS text
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
        WHERE n.eventType = ? AND n.end IS NOT NULL ORDER BY n.start""",
            (NVTX_PUSH_POP,),
        )
    ]


def sample_window(db) -> dict:
    """The NVTX range the harness opens around its first captured sample."""
    found = [r for r in nvtx_ranges(db) if r["text"] == SAMPLE_RANGE and not r["domain"]]
    if len(found) != 1:
        raise ValueError(
            f"capture holds {len(found)} '{SAMPLE_RANGE}' ranges, expected 1 "
            "(run atv_perf with --profile --repeats 1 and trace nvtx)"
        )
    return {"lo": found[0]["start"], "hi": found[0]["end"], "globalTid": found[0]["globalTid"]}


def kernel_summary(db, window: dict, top: int = 15) -> list[dict]:
    rs = rows(
        db,
        """
        SELECT s.value AS kernel, COUNT(*) AS count, SUM(k.end - k.start) AS total_ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
        WHERE k.start >= :lo AND k.end <= :hi GROUP BY s.value ORDER BY total_ns DESC""",
        window,
    )
    total = sum(r["total_ns"] for r in rs) or 1
    return [r | {"share": r["total_ns"] / total} for r in rs[:top]]


def nvtx_summary(db, window: dict, domain: str = DOMAIN) -> list[dict]:
    acc = collections.defaultdict(lambda: [0, 0])
    for r in nvtx_ranges(db):
        if r["domain"] == domain and r["start"] >= window["lo"] and r["end"] <= window["hi"]:
            acc[r["text"]][0] += 1
            acc[r["text"]][1] += r["end"] - r["start"]
    return [
        {"key": k, "count": c, "total_ns": t, "mean_ns": t / c}
        for k, (c, t) in sorted(acc.items(), key=lambda kv: -kv[1][1])
    ]


def memcpy_summary(db, window: dict) -> list[dict]:
    return rows(
        db,
        """
        SELECT e.label AS direction, COUNT(*) AS count, SUM(m.bytes) AS bytes
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN ENUM_CUDA_MEMCPY_OPER e ON e.id = m.copyKind
        WHERE m.start >= :lo AND m.end <= :hi GROUP BY e.label ORDER BY bytes DESC""",
        window,
    )


def runtime_calls(db, window: dict) -> list[dict]:
    return [
        dict(r) | {"api": base_api(r["name"])}
        for r in db.execute(
            """
        SELECT r.start, r.end, r.globalTid, r.correlationId, s.value AS name
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
        WHERE r.start >= :lo AND r.start <= :hi ORDER BY r.start""",
            window,
        )
    ]


def runtime_per_step(db, window: dict, steps: float) -> dict[str, float]:
    counts = collections.Counter(c["api"] for c in runtime_calls(db, window))
    return {api: n / steps for api, n in counts.most_common()}


def audit_residency(db, window: dict, steps: float) -> dict:
    """Iron law 10 on the sample: the thread that opened the sample range may
    not synchronize, allocate or copy D2H into pageable memory before its
    last launch; the retrieve after it may synchronize."""
    tables = table_names(db)
    calls = [c for c in runtime_calls(db, window) if c["globalTid"] == window["globalTid"]]
    launches = [c for c in calls if c["api"] in LAUNCHES]
    if not launches:
        return {"passed": False, "errors": ["the sample contains no launches"]}
    last = max(c["start"] for c in launches)
    loop = [c for c in calls if c["start"] <= last]
    violations = [c for c in loop if c["api"] in FORBIDDEN]
    per_api = collections.Counter(c["api"] for c in loop)
    d2h = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        kinds = (
            {r[0]: r[1] for r in db.execute("SELECT id, name FROM ENUM_CUDA_MEM_KIND")}
            if "ENUM_CUDA_MEM_KIND" in tables
            else {}
        )
        loop_ids = {c["correlationId"]: c["api"] for c in loop}
        for m in db.execute("SELECT bytes, copyKind, dstKind, correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            if m["copyKind"] == 2 and m["correlationId"] in loop_ids:
                d2h.append(
                    {
                        "bytes": m["bytes"],
                        "dst": kinds.get(m["dstKind"], str(m["dstKind"])),
                        "api": loop_ids[m["correlationId"]],
                    }
                )
    unsafe = [c for c in d2h if c["api"] != "cudaMemcpyAsync" or "PINNED" not in c["dst"].upper()]
    errors = []
    if violations:
        errors.append(
            f"{len(violations)} forbidden runtime calls in the step loop: "
            + ", ".join(sorted({c["api"] for c in violations}))
        )
    if unsafe:
        errors.append(f"{len(unsafe)} D2H copies not async into pinned memory")
    host_ns = sum(c["end"] - c["start"] for c in loop)
    return {
        "passed": not errors,
        "errors": errors,
        "steps": steps,
        "forbidden": [{"api": c["api"], "start": c["start"]} for c in violations],
        "loop_runtime_calls": dict(sorted(per_api.items())),
        "launches_per_step": sum(per_api[a] for a in LAUNCHES) / steps,
        "runtime_calls_per_step": len(loop) / steps,
        "host_api_us_per_step": host_ns / steps / 1e3,
        "loop_wall_us_per_step": (last - loop[0]["start"]) / steps / 1e3,
        "d2h_in_loop": {"count": len(d2h), "bytes": sum(c["bytes"] for c in d2h), "unsafe": unsafe},
        "graph_instantiations_in_loop": per_api.get("cudaGraphInstantiate", 0),
        **gpu_gaps(db, window, steps),
    }


def gpu_gaps(db, window: dict, steps: float) -> dict:
    """GPU idle time between consecutive device activities in the sample,
    attributed to the (previous, next) pair: where a step waits on the host."""
    tables = table_names(db)
    acts = [
        (r[0], r[1], r[2])
        for r in db.execute(
            """
        SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id = k.shortName WHERE k.start >= :lo AND k.end <= :hi""",
            window,
        )
    ]
    for table, label in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        if table in tables:
            acts += [
                (r[0], r[1], f"{label}:{r[2]}B")
                for r in db.execute(f"SELECT start, end, bytes FROM {table} WHERE start >= :lo AND end <= :hi", window)
            ]
    acts.sort()
    if not acts:
        return {}
    gaps = collections.defaultdict(lambda: [0, 0])
    frontier = acts[0][1]
    for (_, e0, n0), (s1, _, n1) in itertools.pairwise(acts):
        frontier = max(frontier, e0)
        if s1 > frontier:
            g = gaps[(n0[:48], n1[:48])]
            g[0] += s1 - frontier
            g[1] += 1
    return {
        "gpu_span_us_per_step": (max(a[1] for a in acts) - acts[0][0]) / steps / 1e3,
        "gpu_idle_us_per_step": sum(g[0] for g in gaps.values()) / steps / 1e3,
        "top_gaps_us_per_step": [
            {"after": k[0], "before": k[1], "us_per_step": v[0] / steps / 1e3, "count": v[1]}
            for k, v in sorted(gaps.items(), key=lambda kv: -kv[1][0])[:8]
        ],
    }


def summarize(sqlite: Path, steps: float, audits: tuple[str, ...] = ()) -> dict:
    """Summary of one exported capture; @p steps normalizes per-step numbers."""
    unknown = set(audits) - set(AUDITS)
    if unknown:
        raise ValueError(f"unknown audits {sorted(unknown)}; choose from {AUDITS}")
    db = open_ro(sqlite)
    try:
        missing = {"StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME", "NVTX_EVENTS"} - table_names(db)
        if missing:
            raise ValueError(f"capture lacks {sorted(missing)}: trace cuda and nvtx")
        window = sample_window(db)
        kernels = kernel_summary(db, window) if "CUPTI_ACTIVITY_KIND_KERNEL" in table_names(db) else []
        memcpy = memcpy_summary(db, window) if "CUPTI_ACTIVITY_KIND_MEMCPY" in table_names(db) else []
        summary = {
            "schema": "atomiverse.nsys-summary/1",
            "input": str(sqlite),
            "steps": steps,
            "window_ns": window["hi"] - window["lo"],
            "window_us_per_step": (window["hi"] - window["lo"]) / steps / 1e3,
            "kernels": kernels,
            "nvtx": nvtx_summary(db, window),
            "memcpy": memcpy,
            "runtime_per_step": runtime_per_step(db, window, steps),
            "audits": {},
        }
        if "residency" in audits:
            summary["audits"]["residency"] = audit_residency(db, window, steps)
        if "window" in audits:
            summary["audits"]["window"] = audit_window(db)
    finally:
        db.close()
    summary["passed"] = all(a["passed"] for a in summary["audits"].values())
    return summary


def summary_markdown(s: dict) -> str:
    out = [
        f"Window: {s['window_us_per_step']:.2f} us/step over {s['steps']:g} steps",
        "",
        "| kernel | count | total [us] | share |",
        "| --- | --- | --- | --- |",
    ]
    out += [
        f"| {k['kernel'][:60]} | {k['count']} | {k['total_ns'] / 1e3:.1f} | {k['share']:.1%} |" for k in s["kernels"]
    ]
    out += ["", f"| NVTX key ({DOMAIN}) | count | total [us] | mean [us] |", "| --- | --- | --- | --- |"]
    out += [f"| {n['key']} | {n['count']} | {n['total_ns'] / 1e3:.1f} | {n['mean_ns'] / 1e3:.2f} |" for n in s["nvtx"]]
    out += ["", "| memcpy | count | bytes |", "| --- | --- | --- |"]
    out += [f"| {m['direction']} | {m['count']} | {m['bytes']} |" for m in s["memcpy"]]
    out += ["", "| runtime API | calls/step |", "| --- | --- |"]
    out += [f"| {api} | {n:.2f} |" for api, n in list(s["runtime_per_step"].items())[:12]]
    for name, audit in s["audits"].items():
        out += ["", f"Audit {name}: {'PASS' if audit['passed'] else 'FAIL'}"]
        out += [f"- {e}" for e in audit["errors"]]
        if name == "residency" and audit.get("launches_per_step") is not None:
            out += [
                (
                    f"- launches/step {audit['launches_per_step']:.2f}, runtime calls/step "
                    f"{audit['runtime_calls_per_step']:.2f}, host API {audit['host_api_us_per_step']:.2f}"
                    f" us/step, D2H in loop {audit['d2h_in_loop']['count']}"
                )
            ]
    return "\n".join(out) + "\n"


# ────────────────────────────────────────────────────────────── commands ──


def harness_argv(
    binary: Path,
    case: str,
    variant: str | None,
    perf_json: Path,
    *,
    size: int | None,
    steps: int | None,
    threads: int,
    device: int,
    params: tuple[str, ...] = (),
) -> list[str]:
    argv = [
        str(binary),
        "run",
        "--case",
        case,
        "--profile",
        "--repeats",
        "1",
        "--threads",
        str(threads),
        "--device",
        str(device),
        "--json",
        str(perf_json),
    ]
    argv += ["--variant", variant] if variant else []
    argv += ["--size", str(size)] if size is not None else []
    argv += ["--steps", str(steps)] if steps is not None else []
    for p in params:
        argv += ["--param", p]
    return argv


def nsys_argv(output: Path, harness: list[str], *, full_process: bool = False) -> list[str]:
    argv = ["nsys", "profile", "--force-overwrite=true", "--sample=none", "-o", str(output)]
    if full_process:
        argv += [
            "--trace=cuda,nvtx,osrt",
            "--cuda-memory-usage=true",
            "--cuda-trace-all-apis=true",
            "--cuda-um-cpu-page-faults=true",
            "--cuda-um-gpu-page-faults=true",
            "--cuda-graph-trace=node",
        ]
    else:
        argv += [
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--trace=cuda,nvtx,osrt",
            "--cuda-graph-trace=node",
        ]
    return argv + harness


def export_argv(report: Path, sqlite: Path) -> list[str]:
    return ["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "--output", str(sqlite), str(report)]


def ncu_argv(
    output: Path, harness: list[str], *, nvtx_range: str | None, domain: str, section_set: str, launch_count: int
) -> list[str]:
    argv = [
        "ncu",
        "--profile-from-start",
        "off",
        "--set",
        section_set,
        "--launch-count",
        str(launch_count),
        "-f",
        "-o",
        str(output),
    ]
    if nvtx_range:
        argv += ["--nvtx", "--nvtx-include", f"{domain}${nvtx_range}/"]
    return argv + harness


def sample_steps(perf_json: Path) -> float:
    docs = json.loads(perf_json.read_text())
    if len(docs) != 1 or len(docs[0]["samples"]) != 1:
        raise ValueError(f"{perf_json}: expected one case with one profiled sample")
    if docs[0]["status"] != "ok":
        raise ValueError(f"{perf_json}: the profiled run is {docs[0]['status']}: {docs[0]['reason']}")
    return float(docs[0]["samples"][0]["units"])


def profile_nsys(
    binary: Path,
    case: str,
    variant: str | None,
    out: Path,
    *,
    size: int | None,
    steps: int | None,
    threads: int,
    device: int,
    audits: tuple[str, ...],
    full_process: bool,
    env: dict[str, str],
    params: tuple[str, ...] = (),
) -> dict:
    if "window" in audits and not full_process:
        raise ValueError("--audit window needs --full-process (profiler boundaries and memory events)")
    out.mkdir(parents=True, exist_ok=True)
    perf_json, report, sqlite = out / "perf.json", out / "capture", out / "capture.sqlite"
    harness = harness_argv(
        binary, case, variant, perf_json, size=size, steps=steps, threads=threads, device=device, params=params
    )
    subprocess.run(nsys_argv(report, harness, full_process=full_process), check=True, env=env)
    subprocess.run(export_argv(report.with_suffix(".nsys-rep"), sqlite), check=True, capture_output=True)
    summary = summarize(sqlite, sample_steps(perf_json), audits)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    (out / "summary.md").write_text(summary_markdown(summary))
    return summary


NCU_METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_throughput_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "registers_per_thread": "launch__registers_per_thread",
    "static_shared_bytes": "launch__shared_mem_per_block_static",
    "dynamic_shared_bytes": "launch__shared_mem_per_block_dynamic",
}


def parse_ncu_raw(text: str) -> list[dict]:
    """`ncu --import --csv --page raw`: a header row, a units row, one row
    per profiled launch. Aggregated per kernel: launches, total and mean
    duration, mean of the other metrics (None where the set lacks them)."""
    table = list(csv.reader(io.StringIO(text)))
    header = next((i for i, r in enumerate(table) if "Kernel Name" in r), None)
    if header is None:
        raise ValueError("ncu raw page has no 'Kernel Name' column")
    names, units = table[header], table[header + 1]
    col = {n: i for i, n in enumerate(names)}
    scale = 1.0
    if NCU_METRICS["duration_ns"] in col:
        unit = units[col[NCU_METRICS["duration_ns"]]]
        scale = {"nsecond": 1.0, "ns": 1.0, "usecond": 1e3, "us": 1e3, "msecond": 1e6, "ms": 1e6}.get(unit, None)
        if scale is None:
            raise ValueError(f"unknown ncu duration unit {unit!r}")
    acc: dict[str, dict] = {}
    for r in table[header + 2 :]:
        if len(r) != len(names):
            continue
        k = acc.setdefault(r[col["Kernel Name"]], {"launches": 0} | {m: [] for m in NCU_METRICS})
        k["launches"] += 1
        for metric, name in NCU_METRICS.items():
            if name in col and r[col[name]] not in ("", "n/a"):
                v = float(r[col[name]].replace(",", ""))
                k[metric].append(v * scale if metric == "duration_ns" else v)
    out = []
    for name, k in acc.items():
        row = {"kernel": name, "launches": k["launches"]}
        for metric in NCU_METRICS:
            vals = k[metric]
            row[metric] = (sum(vals) / len(vals)) if vals else None
        row["total_duration_ns"] = sum(k["duration_ns"]) if k["duration_ns"] else None
        out.append(row)
    return sorted(out, key=lambda r: -(r["total_duration_ns"] or 0))


def ncu_markdown(rows_: list[dict]) -> str:
    out = [
        "| kernel | launches | mean [us] | SM % | DRAM % | occupancy % | regs | smem [B] |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    fmt = lambda v, f: f.format(v) if v is not None else "-"
    for r in rows_:
        smem = (
            None if r["static_shared_bytes"] is None else (r["static_shared_bytes"] + (r["dynamic_shared_bytes"] or 0))
        )
        out.append(
            f"| {r['kernel'][:60]} | {r['launches']} | "
            f"{fmt(r['duration_ns'] and r['duration_ns'] / 1e3, '{:.2f}')} | "
            f"{fmt(r['sm_throughput_pct'], '{:.1f}')} | {fmt(r['dram_throughput_pct'], '{:.1f}')} | "
            f"{fmt(r['achieved_occupancy_pct'], '{:.1f}')} | "
            f"{fmt(r['registers_per_thread'], '{:.0f}')} | {fmt(smem, '{:.0f}')} |"
        )
    return "\n".join(out) + "\n"


def profile_ncu(
    binary: Path,
    case: str,
    variant: str | None,
    out: Path,
    *,
    size: int | None,
    steps: int | None,
    threads: int,
    device: int,
    nvtx_range: str | None,
    section_set: str,
    launch_count: int,
    env: dict[str, str],
    params: tuple[str, ...] = (),
) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    report = out / "capture"
    harness = harness_argv(
        binary, case, variant, out / "perf.json", size=size, steps=steps, threads=threads, device=device, params=params
    )
    subprocess.run(
        ncu_argv(
            report, harness, nvtx_range=nvtx_range, domain=DOMAIN, section_set=section_set, launch_count=launch_count
        ),
        check=True,
        env=env,
    )
    raw = subprocess.run(
        ["ncu", "--import", str(report.with_suffix(".ncu-rep")), "--csv", "--page", "raw"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    table = parse_ncu_raw(raw)
    (out / "kernels.json").write_text(json.dumps(table, indent=1) + "\n")
    (out / "kernels.md").write_text(ncu_markdown(table))
    return table
