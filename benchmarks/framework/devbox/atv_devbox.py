#!/usr/bin/env python3
"""Long-lived GPU devboxes for Atomiverse on Lavas, driven through molq.

A devbox is a Lavas "llm devbox": a persistent container on one GPU node with
SSH access. This tool owns its whole life cycle and nothing else:

    image                 build the devbox image (Dockerfile beside this file) with molq-image
    pools [--gpus N]      GPU resource groups that can host a devbox now
    up NAME [--pool P]    create a devbox, install an SSH key, register molq
                          cluster "atv-NAME" (SSH transport, shell scheduler)
    sync NAME             mirror this checkout (and ../molpy) onto it with
                          molq transfer (rsync over the molq SSH transport),
                          and its source identity (git, read here) as
                          REMOTE_ROOT/Atomiverse.source.json
    pull NAME REMOTE LOCAL
                          copy REMOTE (relative to the synced tree) back into
                          LOCAL with molq transfer (the reverse of sync)
    run NAME -- CMD...    run CMD in the synced tree as a molq job; waits and
                          prints its stdout/stderr, exits with its exit code;
                          --gpu-lock holds /tmp/atv-gpu.lock around CMD so two
                          timing runs never share the GPU
    ssh NAME [-- CMD...]  interactive shell (or one command) on the devbox
    list                  devboxes this tool created, with state and GPU
    down NAME             delete the devbox and unregister its molq cluster

Pool choice is "whatever is free": Atomiverse CUDA code is architecture-
general, so any sm_80+ GPU is acceptable. Devboxes run as
PREEMPTION_CLASS_PROTECTED, so they must fit the group/user *min* quotas.

State lives in ~/.molcrafts/atv-devbox/<NAME>.json; the SSH key is
~/.ssh/atv_devbox and the host alias block is kept in ~/.ssh/config.
Environment: LAVAS_API_KEY (lavas CLI), MOLQ (molq executable, default: the
one next to this interpreter, then PATH), LAVAS_CLUSTER_FILE for "image".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
IMAGE_CONTEXT = Path(__file__).resolve().parent
STATE = Path.home() / ".molcrafts" / "atv-devbox"
SSH_DIR = Path.home() / ".ssh"
KEY = SSH_DIR / "atv_devbox"
SSH_CONFIG = SSH_DIR / "config"
USER_GROUP = "reproduction"
GPU_POOLS = ("g5090-base", "a100-base", "g5090-1t-base", "h200-3t-base", "h100-base")
REMOTE_ROOT = "/root/work"
# Source identity of the last sync, beside the synced Atomiverse tree.
SOURCE_MANIFEST = "Atomiverse.source.json"
EXCLUDE_MOUNTS = ["/mdata", "/mdata_ec", "/WillRawData4"]
PROXY = "http://172.169.24.13:18119"
NO_PROXY = "localhost,127.0.0.1,::1,.will,.wq"
SYNC_EXCLUDES = (
    "/build*/",
    "/.venv/",
    "/dist/",
    "/site/",
    "/target/",
    "node_modules/",
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    ".ruff_cache/",
    "/benchmarks/**/results/",
)


class Failure(SystemExit):
    """A step failed; the message says which and why."""

    def __init__(self, message: str) -> None:
        super().__init__(f"atv-devbox: {message}")


def run(
    argv: list[str],
    *,
    capture: bool = True,
    check: bool = True,
    env: dict[str, str] | None = None,
    stdin: str | None = None,
) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        argv, text=True, capture_output=capture, input=stdin, env={**os.environ, **(env or {})}, check=False
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-2000:] if capture else ""
        raise Failure(f"{shlex.join(argv[:4])}... exited {proc.returncode}\n{detail}")
    return proc


def molq_bin() -> str:
    beside = Path(sys.executable).with_name("molq")
    found = os.environ.get("MOLQ") or (str(beside) if beside.exists() else shutil.which("molq"))
    if not found:
        raise Failure("molq not found: install it in Atomiverse/.venv or set MOLQ")
    return found


def molq(*args: str, check: bool = True) -> dict:
    proc = run([molq_bin(), "--json", *args], check=False)
    try:
        reply = json.loads(proc.stdout)
    except ValueError as error:
        raise Failure(
            f"molq {' '.join(args[:2])}: unreadable reply: {proc.stdout[-500:]}{proc.stderr[-500:]}"
        ) from error
    if check and "error" in reply:
        raise Failure(f"molq {' '.join(args[:2])}: {json.dumps(reply['error'])[:1500]}")
    return reply


# ----------------------------------------------------------------- state ---


def state_path(name: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,30}", name):
        raise Failure("NAME must be lowercase letters, digits and '-' (max 31)")
    return STATE / f"{name}.json"


def load(name: str) -> dict:
    path = state_path(name)
    if not path.exists():
        raise Failure(f"no devbox named {name!r} (see: list)")
    return json.loads(path.read_text())


def save(name: str, record: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    state_path(name).write_text(json.dumps(record, indent=2) + "\n")


def alias(name: str) -> str:
    return f"atv-{name}"


# ---------------------------------------------------------------- lavas ---


def allocation(pool: str) -> dict | None:
    proc = run(
        ["lavas", "resource-group", "allocation", "--user-group", USER_GROUP, "--resource-group", pool, "--json"],
        check=False,
    )
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None


def usable_gpus(report: dict, need: int) -> int:
    """GPUs a PROTECTED request can get now: free node capacity capped by the
    group min quota and the user min/max quotas."""

    def gpu(block: dict | None) -> float:
        block = block or {}
        return float((block.get("Resources") or block).get("Gpu") or 0)

    nodes = next(
        (v for v in report.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "NodeName" in v[0]), []
    )
    free = sum(
        int(n["RemainResources"]["Gpu"])
        for n in nodes
        if n.get("State") == "available" and (n.get("RemainResources") or {}).get("Gpu", 0) >= need
    )
    free = min(free, gpu(report.get("GroupQuotaMin")) - gpu(report.get("GroupQuotaMinUsed")))
    if report.get("UserQuotaMin") is not None:
        free = min(free, gpu(report["UserQuotaMin"]) - gpu(report.get("UserQuotaMinUsed")))
    if report.get("UserQuotaMax") is not None and gpu(report["UserQuotaMax"]) != -1:
        free = min(free, gpu(report["UserQuotaMax"]) - gpu(report.get("UserQuotaUsed")))
    return max(int(free), 0)


def pools(need: int) -> list[tuple[int, str, str]]:
    rows = []
    for pool in GPU_POOLS:
        report = allocation(pool)
        if report is None:
            continue
        kinds = ",".join(m["MachineType"] for m in report.get("MachineTypes", []))
        rows.append((usable_gpus(report, need), pool, kinds))
    return sorted(rows, reverse=True)


def devbox_get(devbox_id: str) -> str:
    return run(["lavas", "llm", "devbox", "get", devbox_id]).stdout


def field(text: str, label: str) -> str | None:
    match = re.search(rf"^\s*{re.escape(label)}:\s*(\S.*)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def image_tag() -> str:
    """The repo:tag Lavas pulls for the newest built devbox image."""
    registry = Path(os.environ.get("ATV_DEVBOX_BUILT_IMAGES", Path.home() / ".molcrafts/molq/lavas-built-images.json"))
    images = json.loads(registry.read_text())["images"] if registry.exists() else {}
    tags = [entry["tag"] for ref, entry in images.items() if "/molq-atomiverse-devbox@" in ref]
    if not tags:
        raise Failure(f"no atomiverse-devbox image in {registry}; run: image")
    receipts = {entry["tag"]: Path(entry.get("receipt", "")) for entry in images.values()}
    return max(tags, key=lambda t: receipts[t].stat().st_mtime if receipts[t].exists() else 0)


# ------------------------------------------------------------------ ssh ---


def ensure_key() -> str:
    SSH_DIR.mkdir(mode=0o700, exist_ok=True)
    if not KEY.exists():
        run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "atv-devbox", "-f", str(KEY)])
    return KEY.with_suffix(".pub").read_text().strip()


def write_ssh_alias(name: str, host: str, port: int) -> None:
    begin, end = f"# >>> {alias(name)} (atv_devbox.py)", f"# <<< {alias(name)}"
    block = (
        f"{begin}\nHost {alias(name)}\n  HostName {host}\n  Port {port}\n  User root\n"
        f"  IdentityFile {KEY}\n  IdentitiesOnly yes\n  StrictHostKeyChecking accept-new\n"
        f"  UserKnownHostsFile {SSH_DIR / 'known_hosts_atv_devbox'}\n  ServerAliveInterval 30\n"
        f"  ControlMaster auto\n  ControlPath ~/.ssh/cm-%C\n  ControlPersist 10m\n"
        f"  SendEnv -LC_* -LANG\n  SetEnv LANG=C.UTF-8\n{end}\n"
    )
    text = SSH_CONFIG.read_text() if SSH_CONFIG.exists() else ""
    text = re.sub(rf"{re.escape(begin)}.*?{re.escape(end)}\n", "", text, flags=re.DOTALL)
    SSH_CONFIG.write_text(block + text)
    SSH_CONFIG.chmod(0o600)


def drop_ssh_alias(name: str) -> None:
    if SSH_CONFIG.exists():
        begin, end = f"# >>> {alias(name)} (atv_devbox.py)", f"# <<< {alias(name)}"
        SSH_CONFIG.write_text(
            re.sub(rf"{re.escape(begin)}.*?{re.escape(end)}\n", "", SSH_CONFIG.read_text(), flags=re.DOTALL)
        )


def install_key(host: str, port: int, secret: str, public: str) -> None:
    """Authorize our key once, using the devbox password through SSH_ASKPASS."""
    with tempfile.TemporaryDirectory() as tmp:
        askpass = Path(tmp) / "askpass"
        askpass.write_text(f"#!/bin/sh\nprintf '%s\\n' {shlex.quote(secret)}\n")
        askpass.chmod(0o700)
        remote = (
            "umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; "
            f"grep -qxF {shlex.quote(public)} ~/.ssh/authorized_keys || "
            f"echo {shlex.quote(public)} >> ~/.ssh/authorized_keys"
        )
        argv = [
            "setsid",
            "-w",
            "ssh",
            "-p",
            str(port),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={SSH_DIR / 'known_hosts_atv_devbox'}",
            "-o",
            "PubkeyAuthentication=no",
            "-o",
            "NumberOfPasswordPrompts=1",
            "-o",
            "ConnectTimeout=15",
            f"root@{host}",
            remote,
        ]
        env = {"SSH_ASKPASS": str(askpass), "SSH_ASKPASS_REQUIRE": "force", "DISPLAY": ":0"}
        for _ in range(20):  # sshd starts a little after RUNNING
            if run(argv, check=False, env=env).returncode == 0:
                return
            time.sleep(10)
        raise Failure(f"could not authorize the SSH key on root@{host}:{port}")


# ------------------------------------------------------------- commands ---


def cmd_image(args: argparse.Namespace) -> None:
    cluster = os.environ.get("LAVAS_CLUSTER_FILE")
    if not cluster:
        raise Failure("set LAVAS_CLUSTER_FILE to the molq Lavas cluster definition")
    target = json.loads(Path(cluster).read_text())["name"]
    profile = json.dumps({"context": str(IMAGE_CONTEXT), "family": "atomiverse-devbox"})
    image_cli = Path(sys.executable).with_name("molq-image")
    proc = run(
        [
            str(image_cli if image_cli.exists() else "molq-image"),
            "prepare",
            "--preparer",
            "lavas",
            "--target",
            target,
            "--profile",
            profile,
        ],
        capture=True,
    )
    print(json.loads(proc.stdout)["result"]["reference"])


def cmd_pools(args: argparse.Namespace) -> None:
    for free, pool, kinds in pools(args.gpus):
        print(f"{free:4d}  {pool:16s} {kinds}")


def cmd_up(args: argparse.Namespace) -> None:
    name = args.name
    if state_path(name).exists():
        raise Failure(f"{name!r} exists already (down it first)")
    pool = args.pool
    if pool == "auto":
        ranked = [row for row in pools(args.gpus) if row[0] >= args.gpus]
        if not ranked:
            raise Failure(f"no GPU pool can host {args.gpus} GPU(s) as PROTECTED now")
        pool = ranked[0][1]
    public = ensure_key()
    spec = {
        "name": alias(name),
        "containerSpec": {
            "image": args.image or image_tag(),
            "env": {
                "https_proxy": PROXY,
                "http_proxy": PROXY,
                "HTTPS_PROXY": PROXY,
                "HTTP_PROXY": PROXY,
                "no_proxy": NO_PROXY,
                "NO_PROXY": NO_PROXY,
            },
        },
        "priority": 10,
        "mode": "MODE_WORKSPACE",
        "resourceGroup": [pool],
        "resources": {"cpu": args.cpus, "gpu": args.gpus, "memory": args.memory},
        "userGroup": USER_GROUP,
        "storageSpec": {"withStorageTypes": [], "excludeMountPaths": EXCLUDE_MOUNTS},
        "enableSshAccess": True,
        "preemptionClass": "PREEMPTION_CLASS_PROTECTED",
        "labels": {"managed-by": "atv-devbox", "atv-devbox": name},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        json.dump(spec, handle)  # JSON is YAML
    created = run(["lavas", "llm", "devbox", "create", "-f", handle.name]).stdout
    os.unlink(handle.name)
    match = re.search(r"llm-devbox-[a-z0-9]+", created)
    if not match:
        raise Failure(f"devbox create gave no id:\n{created}")
    record = {
        "name": name,
        "id": match.group(0),
        "pool": pool,
        "gpus": args.gpus,
        "cluster": alias(name),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save(name, record)
    print(f"created {record['id']} in {pool}; waiting for RUNNING ...", flush=True)
    deadline = time.time() + args.wait
    while True:
        text = devbox_get(record["id"])
        state, uri = field(text, "State"), field(text, "SSH")
        if state == "RUNNING" and uri:
            break
        if state in {"FAILED", "CANCELLED", "DELETED"} or time.time() > deadline:
            raise Failure(f"devbox {record['id']} is {state}; see: lavas llm devbox get {record['id']}")
        time.sleep(15)
    host, port = re.match(r"ssh://[^@]+@([^:]+):(\d+)", uri).groups()
    record.update(host=host, port=int(port), node=field(text, "Node Name"))
    save(name, record)
    install_key(host, int(port), field(text, "Secret") or "", public)
    write_ssh_alias(name, host, int(port))
    gpu = run(
        ["ssh", alias(name), "nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader"]
    ).stdout.strip()
    record["gpu"] = gpu
    molq(
        "cluster",
        "register",
        "--definition",
        json.dumps({"name": alias(name), "scheduler": "shell", "transport": {"kind": "ssh", "alias": alias(name)}}),
    )
    run(["ssh", alias(name), f"mkdir -p {REMOTE_ROOT}"])
    save(name, record)
    print(f"{alias(name)}: {gpu} on {record['node']} ({pool}); molq cluster {alias(name)} registered")


def cmd_sync(args: argparse.Namespace) -> None:
    record = load(args.name)
    trees = [(ROOT, "Atomiverse")]
    molpy = Path(os.environ.get("ATV_MOLPY_PATH", ROOT.parent / "molpy")).resolve()
    if molpy.is_dir() and not args.no_molpy:
        trees.append((molpy, "molpy"))
    for source, dest in trees:
        options = ["-a", "--delete", "--info=stats1"]
        options += [f"--exclude={pattern}" for pattern in SYNC_EXCLUDES]
        with tempfile.TemporaryDirectory() as tmp:
            if (source / ".gitignore").exists():
                # Every source file git lists is included before .gitignore
                # filters the rest (force-added oracle outputs, `!` rules).
                rules = Path(tmp) / "source.rules"
                rules.write_text(source_file_rules(source))
                options += [f"--filter=merge {rules}", "--filter=:- .gitignore"]
            reply = molq(
                "transfer",
                "--transfer-deadline",
                str(args.deadline),
                *options,
                f"{source}/",
                f"{record['cluster']}:{REMOTE_ROOT}/{dest}/",
            )
        stats = (reply.get("result") or {}).get("output", "")
        sent = re.search(r"Total transferred file size: ([\d,]+)", stats)
        print(
            f"{dest}: synced to {record['cluster']}:{REMOTE_ROOT}/{dest}"
            + (f" ({sent.group(1)} bytes transferred)" if sent else "")
        )
    send_source_manifest(record, args.deadline)


def source_file_rules(source: Path) -> str:
    """rsync include rules for every file git counts as source in `source`
    (tracked, plus untracked and not ignored: the source manifest's list),
    with their parent directories. rsync's `:- .gitignore` reading drops
    tracked files a pattern matches and misreads `!` re-includes."""
    listed = run(["git", "-C", str(source), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]).stdout
    rules: list[str] = []
    for name in filter(None, listed.split("\0")):
        parts = PurePosixPath(name).parts
        rules += ["+ /" + "/".join(parts[:k]) + "/" for k in range(1, len(parts))]
        rules.append("+ /" + name)
    return "\n".join(dict.fromkeys(rules)) + "\n"


def source_manifest() -> dict:
    """The checkout's source identity (benchmarks/framework/provenance.py),
    read here where git works: the synced copy of a linked worktree carries
    only a `.git` file pointing at this host."""
    sys.path.insert(0, str(ROOT))
    try:
        from benchmarks.framework.provenance import source_info
    finally:
        sys.path.remove(str(ROOT))
    return source_info(ROOT)


def send_source_manifest(record: dict, deadline: int) -> None:
    """Place the source manifest beside the synced tree
    (`REMOTE_ROOT/SOURCE_MANIFEST`); `perf run|ab --cluster` verifies the
    remote files against it (`--source-manifest`)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / SOURCE_MANIFEST
        path.write_text(json.dumps(source_manifest()))
        molq(
            "transfer",
            "--transfer-deadline",
            str(deadline),
            "-a",
            str(path),
            f"{record['cluster']}:{REMOTE_ROOT}/{SOURCE_MANIFEST}",
        )
    print(f"source manifest: {record['cluster']}:{REMOTE_ROOT}/{SOURCE_MANIFEST}")


def cmd_pull(args: argparse.Namespace) -> None:
    record = load(args.name)
    remote = PurePosixPath(args.remote)
    if remote.is_absolute() or ".." in remote.parts:
        raise Failure("REMOTE is a path inside the synced Atomiverse tree, e.g. build/perf/run1")
    local = Path(args.local).resolve()
    local.mkdir(parents=True, exist_ok=True)
    reply = molq(
        "transfer",
        "--transfer-deadline",
        str(args.deadline),
        "-a",
        "--info=stats1",
        f"{record['cluster']}:{REMOTE_ROOT}/Atomiverse/{remote}/",
        f"{local}/",
    )
    stats = (reply.get("result") or {}).get("output", "")
    sent = re.search(r"Total transferred file size: ([\d,]+)", stats)
    print(
        f"{record['cluster']}:{REMOTE_ROOT}/Atomiverse/{remote} pulled to {local}"
        + (f" ({sent.group(1)} bytes transferred)" if sent else "")
    )


GPU_LOCK = "/tmp/atv-gpu.lock"


def cmd_run(args: argparse.Namespace) -> None:
    record = load(args.name)
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        raise Failure("give the command after --")
    command = shlex.join(args.command) if len(args.command) > 1 else args.command[0]
    if args.gpu_lock:
        # One timing run per GPU: flock waits for the holder, then runs the
        # command under the lock (released when the command exits).
        command = shlex.join(["flock", GPU_LOCK, "bash", "-lc", command])
    script = f"cd {REMOTE_ROOT}/Atomiverse && {command}"
    # The shell scheduler takes no scheduling block: a devbox is one machine.
    spec = {"execution": {"units": [{"id": "main", "command": {"kind": "argv", "argv": ["bash", "-lc", script]}}]}}
    reply = molq(
        "job", "submit", record["cluster"], "--project-root", f"{REMOTE_ROOT}/Atomiverse", "--spec", json.dumps(spec)
    )
    ref = json.dumps(reply["result"]["ref"])
    print(f"submitted {reply['result']['ref']['run_id']} on {record['cluster']}", file=sys.stderr, flush=True)
    if args.detach:
        print(ref)
        return
    final = molq("job", "wait", "--ref", ref, "--timeout", str(args.timeout), check=False)
    snapshot = ((final.get("result") or {}).get("snapshots") or [final.get("result") or {}])[0]
    for stream in ("stdout", "stderr"):
        offset = 0
        while True:
            chunk = (
                molq("job", "logs", "--ref", ref, "--stream", stream, "--offset", str(offset), check=False).get(
                    "result"
                )
                or {}
            )
            text = chunk.get("text") or ""
            (sys.stdout if stream == "stdout" else sys.stderr).write(text)
            if not chunk.get("bytes_read"):
                break
            offset = chunk["next_offset"]
    code = snapshot.get("exit_code")
    sys.exit(code if isinstance(code, int) else 1)


def cmd_ssh(args: argparse.Namespace) -> None:
    load(args.name)
    os.execvp("ssh", ["ssh", alias(args.name), *args.command])


def cmd_list(args: argparse.Namespace) -> None:
    for path in sorted(STATE.glob("*.json")) if STATE.exists() else []:
        record = json.loads(path.read_text())
        state = field(devbox_get(record["id"]), "State") or "?"
        print(
            f"{record['name']:12s} {state:10s} {record.get('gpu', '-'):40s} "
            f"{record['pool']:14s} {record['id']}  ssh {record['cluster']}"
        )


def cmd_down(args: argparse.Namespace) -> None:
    record = load(args.name)
    run(["lavas", "llm", "devbox", "delete", record["id"]], check=False)
    cluster = molq("cluster", "get", record["cluster"], check=False).get("result")
    if cluster:
        molq("cluster", "remove", record["cluster"], "--revision", str(cluster["revision"]), check=False)
    drop_ssh_alias(args.name)
    state_path(args.name).unlink()
    print(f"deleted {record['id']} and molq cluster {record['cluster']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="atv_devbox.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("image").set_defaults(func=cmd_image)
    p = sub.add_parser("pools")
    p.add_argument("--gpus", type=int, default=1)
    p.set_defaults(func=cmd_pools)
    p = sub.add_parser("up")
    p.add_argument("name")
    p.add_argument("--pool", default="auto")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--cpus", type=int, default=32)
    p.add_argument("--memory", type=int, default=192, help="GiB")
    p.add_argument("--image", help="repo:tag (default: newest built devbox image)")
    p.add_argument("--wait", type=int, default=1800, help="seconds to wait for RUNNING")
    p.set_defaults(func=cmd_up)
    p = sub.add_parser("sync")
    p.add_argument("name")
    p.add_argument("--no-molpy", action="store_true")
    p.add_argument("--deadline", type=int, default=1800)
    p.set_defaults(func=cmd_sync)
    p = sub.add_parser("pull")
    p.add_argument("name")
    p.add_argument("remote")
    p.add_argument("local")
    p.add_argument("--deadline", type=int, default=1800)
    p.set_defaults(func=cmd_pull)
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("--detach", action="store_true")
    p.add_argument("--gpu-lock", action="store_true", help=f"run the command under flock {GPU_LOCK}")
    p.add_argument("--timeout", type=int, default=86400, help="seconds to wait for the job")
    p.add_argument("command", nargs="*", help="after --")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("ssh")
    p.add_argument("name")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_ssh)
    sub.add_parser("list").set_defaults(func=cmd_list)
    p = sub.add_parser("down")
    p.add_argument("name")
    p.set_defaults(func=cmd_down)
    args = parser.parse_args(argv)
    if getattr(args, "command", None) and args.command[:1] == ["--"]:
        args.command = args.command[1:]
    args.func(args)


if __name__ == "__main__":
    main()
