"""Synthetic atv_perf results for the perf framework tests (no harness run)."""

from __future__ import annotations

import copy

from benchmarks.framework.perf import PerfResult

DEVICE = {
    "index": 0,
    "name": "NVIDIA A100 80GB PCIe",
    "uuid": "GPU-c7424081-f827-33da-e2ae-9bc7a9a2738d",
    "pci_bus_id": "00000000:22:00.0",
    "cc": "8.0",
    "sm_count": 108,
    "memory_bytes": 85094825984,
    "cuda_runtime": 13000,
    "cuda_driver": 13010,
    "sass_embedded": True,
    "ecc": True,
}

RAW = {
    "schema": "atomiverse.perf-result/1",
    "case": {
        "id": "md.residency",
        "variant": "lj-nve",
        "backend": "cuda",
        "scope": "steady_loop",
        "summary": "steady-state CUDA MD steps",
        "params": {"size": 16, "steps": 400, "warmup": 1, "repeats": 5, "threads": 1, "options": {}},
        "threshold": 0.03,
        "floor_seconds": 2e-5,
    },
    "status": "ok",
    "reason": None,
    "timing": "off",
    "profiled": False,
    "samples": [{"seconds": 0.0232, "units": 400, "unit": "step", "start_unix_s": 1.9, "end_unix_s": 1.95}],
    "checks": [
        {
            "name": "initial_potential_energy",
            "kind": "cpu_twin",
            "value": -190.48480413477273,
            "reference": -190.48480413477265,
            "atol": 0,
            "rtol": 1e-9,
            "unit": "eV",
            "pass": True,
            "justification": "same force field on cpu::Evaluate",
        },
        {
            "name": "nve_drift",
            "kind": "invariant",
            "value": -3.7e-08,
            "bound": 1e-4,
            "unit": "eV/atom/ps",
            "pass": True,
            "justification": "bounded random walk",
        },
    ],
    "metrics": {"neighbor_rebuilds": {"value": 21, "unit": "count"}},
    "device": DEVICE,
    "host": {
        "cpu_model": "AMD EPYC 9654 96-Core Processor",
        "logical_cpus": 384,
        "omp_threads": 1,
        "openblas_threads": 1,
        "threads_pinned": True,
    },
    "build": {
        "git_sha": "fea746c34",
        "dirty": True,
        "build_type": "Release",
        "cuda_architectures": "80",
        "cuda_prec_mode": "double",
        "real_storage": "double",
        "real_work": "double",
        "id_size": "bigbig",
        "mpi": False,
        "domains": {"MD": True, "KSPACE": True},
        "cxx": "GNU 13.3.0",
        "nvcc": "13.0.88",
    },
    "profile": None,
    "artifacts": {"final_state": "md.residency--lj-nve.final_state"},
}


def snapshot(t: float, sm: float = 1410.0, reasons: int = 0x0, uuid: str = DEVICE["uuid"]) -> dict:
    return {
        "time": t,
        "name": DEVICE["name"],
        "uuid": uuid,
        "compute_cap": "8.0",
        "clocks_sm": sm,
        "clocks_max_sm": 1410.0,
        "clocks_mem": 1512.0,
        "power_limit": 300.0,
        "persistence_mode": "Enabled",
        "temperature": 40.0,
        "event_reasons": reasons,
        "utilization": 90.0,
    }


def result(
    seconds: list[float],
    *,
    name: str = DEVICE["name"],
    sm: float = 1410.0,
    reasons: int = 0x0,
    status: str = "ok",
    twin: bool = True,
    setup_reasons: int = 0x1,
) -> PerfResult:
    """Samples run from t = 1.9 s, 0.6 s apart; nvidia-smi reads at t = 1 s
    (setup, @p setup_reasons) and t = 2..5 s (loaded, @p sm and @p reasons)."""
    raw = copy.deepcopy(RAW)
    raw["samples"] = [
        {"seconds": s, "units": 400, "unit": "step", "start_unix_s": 1.9 + 0.6 * i, "end_unix_s": 2.4 + 0.6 * i}
        for i, s in enumerate(seconds)
    ]
    raw["device"]["name"] = name
    raw["status"] = status
    if status == "wrong_answer":
        raw["checks"][0]["pass"] = False
        raw["reason"] = "check failed: initial_potential_energy"
    if not twin:
        raw["checks"] = raw["checks"][1:]
    raw["gpu_clocks"] = {
        "before": snapshot(0.0, 210.0, 0x1),
        "after": snapshot(9.0, 1410.0, 0x1),
        "during": [snapshot(1.0, 1335.0, setup_reasons)] + [snapshot(2.0 + i, sm, reasons) for i in range(4)],
    }
    return PerfResult.model_validate(raw)
