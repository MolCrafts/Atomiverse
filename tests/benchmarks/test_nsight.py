"""Nsight capture analysis on a synthetic SQLite export (no GPU, no nsys)."""

from __future__ import annotations

import sqlite3

import pytest

from benchmarks.framework import nsight

SCHEMA = """
CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, eventClass INT, globalTid INT,
    correlationId INT, nameId INT, returnValue INT, callchainId INT);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT, streamId INT,
    correlationId INT, demangledName INT, shortName INT);
CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, streamId INT, correlationId INT,
    bytes INT, copyKind INT, srcKind INT, dstKind INT);
CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INT, name TEXT, label TEXT);
CREATE TABLE ENUM_CUDA_MEM_KIND (id INT, name TEXT, label TEXT);
CREATE TABLE NVTX_EVENTS (start INT, end INT, eventType INT, rangeId INT, category INT, color INT,
    text TEXT, globalTid INT, endGlobalTid INT, textId INT, domainId INT);
"""
TID = 7
STRINGS = {
    1: "cudaLaunchKernel_v7000",
    2: "cudaGraphLaunch_v10000",
    3: "cudaStreamSynchronize_v3020",
    4: "cudaMemcpyAsync_v3020",
    5: "pair_lj_cut_kernel",
    6: "integrate_kernel",
    7: "md/force/lj/cut",
    8: "cudaDeviceSynchronize_v3020",
}


def capture(*, sync_in_loop: bool = False, pageable_d2h: bool = False) -> sqlite3.Connection:
    """Two steps: per step a graph launch and a kernel launch; one D2H after
    the last launch (the retrieve), the harness device sync before the
    sample range."""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO StringIds VALUES (?, ?)", STRINGS.items())
    db.executemany(
        "INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (?, ?, ?)",
        [(1, "CUDA_MEMCPY_KIND_HTOD", "Host-to-Device"), (2, "CUDA_MEMCPY_KIND_DTOH", "Device-to-Host")],
    )
    db.executemany(
        "INSERT INTO ENUM_CUDA_MEM_KIND VALUES (?, ?, ?)",
        [
            (0, "CUDA_MEMOPR_MEMORY_KIND_PAGEABLE", "Pageable"),
            (1, "CUDA_MEMOPR_MEMORY_KIND_PINNED", "Pinned"),
            (2, "CUDA_MEMOPR_MEMORY_KIND_DEVICE", "Device"),
        ],
    )
    runtime = [
        (50, 60, TID, 1, 8),  # harness sync, before the sample range
        (100, 110, TID, 2, 2),
        (120, 130, TID, 3, 1),
        (300, 310, TID, 4, 2),
        (320, 330, TID, 5, 1),
        (500, 510, TID, 6, 4),
        (520, 600, TID, 7, 3),
    ]  # retrieve after the last launch
    if sync_in_loop:
        runtime.append((200, 250, TID, 8, 8))
    if pageable_d2h:
        runtime.append((255, 258, TID, 9, 4))
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, 0, ?, ?, ?, 0, NULL)", runtime)
    db.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, 1, ?, ?, ?)",
        [(140, 180, 3, 5, 5), (185, 190, 2, 6, 6), (340, 380, 5, 5, 5), (385, 390, 4, 6, 6)],
    )
    db.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (515, 540, 1, 6, 4096, 2, 2, ?)", (0 if pageable_d2h else 1,)
    )
    if pageable_d2h:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (260, 270, 1, 9, 64, 2, 2, 0)")
    nvtx = [
        (-10, None, 75, "atomiverse", TID, None, 1),
        (95, 640, 59, "atv_perf/sample/0", TID, None, 0),
        (135, 182, 59, None, TID, 7, 1),
        (335, 382, 59, None, TID, 7, 1),
    ]
    db.executemany(
        "INSERT INTO NVTX_EVENTS (start, end, eventType, text, globalTid, textId, domainId) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        nvtx,
    )
    db.commit()
    return db


def test_sample_window_is_the_harness_range():
    assert nsight.sample_window(capture()) == {"lo": 95, "hi": 640, "globalTid": TID}


def test_missing_sample_range_is_an_error():
    db = capture()
    db.execute("DELETE FROM NVTX_EVENTS WHERE text = 'atv_perf/sample/0'")
    with pytest.raises(ValueError, match="atv_perf/sample/0"):
        nsight.sample_window(db)


def test_residency_passes_a_clean_loop():
    db = capture()
    audit = nsight.audit_residency(db, nsight.sample_window(db), steps=2)
    assert audit["passed"], audit["errors"]
    assert audit["launches_per_step"] == 2 and audit["d2h_in_loop"]["count"] == 0


def test_residency_flags_a_synchronize_inside_the_loop():
    db = capture(sync_in_loop=True)
    audit = nsight.audit_residency(db, nsight.sample_window(db), steps=2)
    assert not audit["passed"] and "cudaDeviceSynchronize" in audit["errors"][0]


def test_residency_flags_pageable_device_to_host_copies():
    db = capture(pageable_d2h=True)
    audit = nsight.audit_residency(db, nsight.sample_window(db), steps=2)
    assert not audit["passed"] and "pinned" in audit["errors"][-1]


def test_kernel_nvtx_and_memcpy_summaries():
    db = capture()
    window = nsight.sample_window(db)
    kernels = nsight.kernel_summary(db, window)
    assert kernels[0]["kernel"] == "pair_lj_cut_kernel" and kernels[0]["count"] == 2
    assert kernels[0]["share"] == pytest.approx(80 / 90)
    assert nsight.nvtx_summary(db, window) == [{"key": "md/force/lj/cut", "count": 2, "total_ns": 94, "mean_ns": 47.0}]
    assert nsight.memcpy_summary(db, window) == [{"direction": "Device-to-Host", "count": 1, "bytes": 4096}]
    assert nsight.runtime_per_step(db, window, 2)["cudaLaunchKernel"] == 1.0


def test_summarize_reads_an_export_and_renders_a_table(tmp_path):
    path = tmp_path / "capture.sqlite"
    capture().backup(target := sqlite3.connect(path))
    target.close()
    summary = nsight.summarize(path, steps=2, audits=("residency",))
    assert summary["passed"] and summary["window_us_per_step"] == pytest.approx(0.2725)
    table = nsight.summary_markdown(summary)
    assert "Audit residency: PASS" in table and "md/force/lj/cut" in table
    with pytest.raises(ValueError, match="unknown audits"):
        nsight.summarize(path, steps=2, audits=("speed",))


def test_window_audit_needs_profiler_boundaries():
    audit = nsight.audit_window(capture())
    assert not audit["passed"] and "profiler interval" in audit["errors"][0]


def test_nsys_command_captures_the_profiler_window():
    argv = nsight.nsys_argv(nsight.Path("out/capture"), ["atv_perf", "run"])
    assert "--capture-range=cudaProfilerApi" in argv and "--cuda-graph-trace=node" in argv
    full = nsight.nsys_argv(nsight.Path("out/capture"), ["atv_perf", "run"], full_process=True)
    assert "--cuda-memory-usage=true" in full and not any("capture-range" in a for a in full)


def test_harness_command_passes_case_options():
    argv = nsight.harness_argv(
        nsight.Path("atv_perf"),
        "md.gaff-pme",
        "all",
        nsight.Path("p.json"),
        size=None,
        steps=10,
        threads=1,
        device=0,
        params=("input=x.input", "twin=0"),
    )
    assert argv[-4:] == ["--param", "input=x.input", "--param", "twin=0"]


def test_ncu_raw_page_is_tabulated_per_kernel():
    raw = (
        '"ID","Kernel Name","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed",'
        '"launch__registers_per_thread"\n'
        '"","","usecond","%","register/thread"\n'
        '"0","pair","2.00","50.0","64"\n"1","pair","4.00","70.0","64"\n"2","scan","1.00","10.0","32"\n'
    )
    rows = nsight.parse_ncu_raw(raw)
    assert [r["kernel"] for r in rows] == ["pair", "scan"]
    assert rows[0]["launches"] == 2 and rows[0]["duration_ns"] == 3000.0
    assert rows[0]["total_duration_ns"] == 6000.0 and rows[0]["sm_throughput_pct"] == 60.0
    assert rows[0]["dram_throughput_pct"] is None
    assert "| pair | 2 | 3.00 | 60.0 | - |" in nsight.ncu_markdown(rows)
