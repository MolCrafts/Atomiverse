"""Advance a copper job to an absolute macro step in a trusted local directory."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

SNAPSHOT = struct.Struct("<3975d")
LIMIT = 128 * 1024


def crystal():
    """A reproducible strained FCC cluster with a hot top and a fixed bottom."""
    rng = random.Random(29)
    bottom, top = [], []
    tag = 0
    for i in range(9):
        for j in range(9):
            for k in range(-4, 7):
                if (i + j + k) % 2:
                    continue
                tag += 1
                x, y, z = (s * 3.61 / 2 for s in (i, j, k))
                position = [x, y, z + 0.006 * (z + 7.22)]
                # Maxwellian component width in angstroms per femtosecond.
                width = math.sqrt(8.617333262e-5 * (450 if k > 0 else 300) / (63.546 * 103.64269653))
                velocity = [rng.gauss(0, width) for _ in range(3)] if k > -4 else [0.0] * 3
                if k <= 0:
                    bottom.extend([tag, x, y, z, *position, *velocity])
                else:
                    contact = k == 1 and 0 < i < 8 and 0 < j < 8
                    top.extend([tag, contact, *position, *velocity])
    return SNAPSHOT.pack(0.5, *bottom, *top)


def read_exact(path, size):
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError(f"wrong length for {path}")
    return data


def encode(index):
    return (json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n").encode()


def previous(job, identity):
    try:
        stream = (job / "CURRENT").open("rb")
    except FileNotFoundError:
        return None, b""
    with stream:
        raw = stream.read(1025)
    index = json.loads(raw)
    if (
        len(raw) > 1024
        or not isinstance(index, dict)
        or set(index) != identity.keys() | {"step", "checksum", "size", "file"}
        or any(type(index[k]) is not int for k in ("version", "step", "checksum", "size"))
        or any(index[k] != v for k, v in identity.items())
        or not 0 <= index["step"] < 2**63
        or not 0 <= index["checksum"] < 2**64
        or not 0 < index["size"] < LIMIT
        or not isinstance(index["file"], str)
        or not re.fullmatch(r"endpoint-[a-zA-Z0-9_-]+", index["file"])
        or raw != encode(index)
    ):
        raise ValueError("invalid CURRENT or different executable or starting state")
    return index, read_exact(job / index["file"], index["size"])


def store(job, prefix, data):
    fd, path = tempfile.mkstemp(dir=job, prefix=prefix)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if not written:
                raise OSError("write made no progress")
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return Path(path)


def advance(args, directory):
    origin = crystal() if args.input is None else read_exact(args.input, SNAPSHOT.size)
    executable = args.executable.resolve(strict=True)
    with executable.open("rb") as stream:
        identity = {
            "version": 1,
            "input": hashlib.sha256(origin).hexdigest(),
            "executable": hashlib.file_digest(stream, "sha256").hexdigest(),
        }
    index, saved = previous(args.job, identity)
    command = [executable, str(args.target)]
    if index:
        if args.target < index["step"]:
            raise ValueError("target precedes CURRENT")
        command.extend([str(index["step"]), str(index["checksum"])])
    result = subprocess.run(command, input=origin + saved, stdout=subprocess.PIPE, check=True)
    header, _, data = result.stdout.partition(b"\n")
    step, checksum, size, heat, loss, temperature = header.split()
    if (
        int(step) != args.target
        or not 0 <= int(checksum) < 2**64
        or not 0 < int(size) == len(data) < LIMIT
        or not all(math.isfinite(float(x)) for x in (heat, loss, temperature))
    ):
        raise ValueError("invalid reply from embedded-copper")

    if index and index["step"] == args.target:
        if data != saved or index["checksum"] != int(checksum):
            raise ValueError("changed endpoint on retry")
    else:
        record = store(args.job, "endpoint-", data)
        os.fsync(directory)
        update = dict(identity, step=args.target, checksum=int(checksum), size=len(data), file=record.name)
        pending = store(args.job, ".current-", encode(update))
        os.replace(pending, args.job / "CURRENT")
    try:
        os.fsync(directory)
    except OSError as error:
        raise OSError("CURRENT is visible but durability is uncertain. Retry this target.") from error
    print(
        f"step {args.target}  heat {float(heat):.12g} eV  loss {float(loss):.12g} eV  T_last {float(temperature):.12g} K"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("target", type=int)
    parser.add_argument("--input", type=Path, help="little-endian initial snapshot")
    args = parser.parse_args()
    if not 0 <= args.target < 2**63:
        parser.error("expected a nonnegative 64-bit step")
    directory = os.open(args.job, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        advance(args, directory)
    finally:
        os.close(directory)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
