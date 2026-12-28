"""--cluster dispatch: the atv_devbox.py invocations it builds (subprocess mocked)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from benchmarks.framework import remote

ARGV = [
    "perf",
    "run",
    "--build-dir",
    "build/cuda-perf",
    "--case",
    "md.residency",
    "--cluster",
    "atv-a100",
    "--out",
    "build/perf/demo",
    "--remote-python",
    "/opt/py",
]


def test_plan_syncs_runs_under_the_gpu_lock_and_pulls():
    sync, run, pull = remote.plan("atv-a100", ARGV, "build/perf/demo", timeout=600, python="/opt/py")
    tool = [sys.executable, str(remote.DEVBOX)]
    assert sync == [*tool, "sync", "a100"]
    assert run == [
        *tool,
        "run",
        "a100",
        "--gpu-lock",
        "--timeout",
        "600",
        "--",
        (
            "/opt/py -m benchmarks perf run --build-dir build/cuda-perf --case md.residency "
            "--out build/perf/demo --source-manifest ../Atomiverse.source.json"
        ),
    ]
    assert pull == [*tool, "pull", "a100", "build/perf/demo", str(remote.ROOT / "build/perf/demo")]


def test_an_absolute_out_inside_the_repository_travels_relative():
    absolute = str(remote.ROOT / "build/perf/demo")
    argv = [*ARGV[:-4], "--out", absolute]
    _, run, pull = remote.plan("a100", argv, absolute, timeout=60, python="/opt/py")
    assert "--out build/perf/demo " in run[-1] and pull[-2:] == ["build/perf/demo", absolute]


def test_list_has_nothing_to_pull():
    steps = remote.plan("a100", ["perf", "list", "--build-dir", "b", "--cluster", "a100"], None, timeout=60)
    assert [s[2] for s in steps] == ["sync", "run"]


def test_plan_verifies_only_timed_runs_against_the_source_manifest():
    profile = ["profile", "nsys", "--build-dir", "b", "--case", "c", "--out", "build/p"]
    _, run, _ = remote.plan("a100", profile, "build/p", timeout=60)
    assert "--source-manifest" not in run[-1]
    ab = ["perf", "ab", "--binary-a", "x", "--binary-b", "y", "--case", "c", "--out", "build/p"]
    _, run, _ = remote.plan("a100", ab, "build/p", timeout=60)
    assert run[-1].endswith("--source-manifest ../Atomiverse.source.json")


def test_output_outside_the_repository_is_refused():
    with pytest.raises(ValueError, match="inside the repository"):
        remote.plan("a100", ARGV, "../elsewhere", timeout=60)


def test_dispatch_returns_the_remote_exit_code_after_pulling(monkeypatch):
    calls = []

    def fake_run(argv, cwd=None, check=False):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1 if argv[2] == "run" else 0)

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    assert remote.dispatch("atv-a100", ARGV, "build/perf/demo", timeout=600, python="/opt/py") == 1
    assert [c[2] for c in calls] == ["sync", "run", "pull"]


def test_dispatch_stops_when_sync_fails(monkeypatch):
    monkeypatch.setattr(
        remote.subprocess, "run", lambda argv, cwd=None, check=False: subprocess.CompletedProcess(argv, 3)
    )
    with pytest.raises(ValueError, match="sync a100 failed"):
        remote.dispatch("atv-a100", ARGV, "build/perf/demo", timeout=600)
