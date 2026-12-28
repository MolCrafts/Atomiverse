"""Run a benchmark command on a GPU devbox through devbox/atv_devbox.py.

`--cluster NAME` on `perf list|run|ab` and `profile nsys|ncu` reuses the devbox
tool instead of duplicating it: (1) `sync` mirrors this checkout and its source manifest, (2) `run
--gpu-lock` executes the same benchmark command in the synced tree under the
devbox's GPU lock (two timing runs never share a GPU), (3) `pull` copies the
output directory back to the same relative path here. NAME is the devbox
name (`a100`) or its molq cluster (`atv-a100`).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
DEVBOX = Path(__file__).with_name("devbox") / "atv_devbox.py"
REMOTE_PYTHON = os.environ.get("ATV_REMOTE_PYTHON", "/opt/atv-venv/bin/python")
# The source identity `atv_devbox.py sync` places beside the synced tree, as
# seen from its working directory: a synced linked worktree has no git, so
# the remote verifies its files against this manifest instead.
SOURCE_MANIFEST = "../Atomiverse.source.json"


def devbox_name(cluster: str) -> str:
    return cluster.removeprefix("atv-")


def strip_cluster(argv: list[str]) -> list[str]:
    """The local command line without --cluster/--remote-python and their values."""
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg in ("--cluster", "--remote-python"):
            skip = True
            continue
        if arg.startswith(("--cluster=", "--remote-python=")):
            continue
        out.append(arg)
    return out


def relative_out(out: str | Path | None) -> str | None:
    """Output directories travel as paths relative to the repository."""
    if out is None:
        return None
    path = (
        PurePosixPath(Path(out).resolve().relative_to(ROOT).as_posix())
        if Path(out).is_absolute()
        else PurePosixPath(str(out))
    )
    if ".." in path.parts:
        raise ValueError(f"--out {out}: with --cluster it must lie inside the repository")
    return str(path)


def devbox(*args: str) -> list[str]:
    return [sys.executable, str(DEVBOX), *args]


def plan(
    cluster: str, argv: list[str], out: str | Path | None, *, timeout: int, python: str = REMOTE_PYTHON
) -> list[list[str]]:
    """The devbox invocations of one remote benchmark command."""
    name = devbox_name(cluster)
    rel = relative_out(out)
    args = strip_cluster(argv)
    if rel is not None:  # the remote writes to the same repository-relative path
        args = [f"--out={rel}" if a.startswith("--out=") else a for a in args]
        args = [rel if i and args[i - 1] == "--out" else a for i, a in enumerate(args)]
    if args[:2] in (["perf", "run"], ["perf", "ab"]):
        args += ["--source-manifest", SOURCE_MANIFEST]
    remote = shlex.join([python, "-m", "benchmarks", *args])
    steps = [devbox("sync", name), devbox("run", name, "--gpu-lock", "--timeout", str(timeout), "--", remote)]
    if rel is not None:
        steps.append(devbox("pull", name, rel, str(ROOT / rel)))
    return steps


def dispatch(
    cluster: str, argv: list[str], out: str | Path | None, *, timeout: int, python: str = REMOTE_PYTHON
) -> int:
    """Sync, run under the GPU lock, pull; the remote exit code is returned
    (the output is pulled even when the remote command reports a failure)."""
    sync, run, *pull = plan(cluster, argv, out, timeout=timeout, python=python)
    if subprocess.run(sync, cwd=ROOT, check=False).returncode != 0:
        raise ValueError(f"atv_devbox.py sync {devbox_name(cluster)} failed")
    code = subprocess.run(run, cwd=ROOT, check=False).returncode
    for step in pull:
        if subprocess.run(step, cwd=ROOT, check=False).returncode != 0:
            if code != 0:  # the remote failure is the error to report, not the missing output
                print(
                    f"benchmark: nothing to pull from {devbox_name(cluster)} after the remote failure", file=sys.stderr
                )
                return code
            raise ValueError(f"atv_devbox.py pull from {devbox_name(cluster)} failed")
    return code
