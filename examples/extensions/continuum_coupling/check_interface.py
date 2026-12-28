"""Noncoplanar faces, mixed stencil sizes and protocol rejection checks."""

import math
import subprocess
import sys

from elastic_block import check, dot

EXE = sys.argv[1]
NODES = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 2.0]
ATOMS = [0.6, 0.4, 0.2, 1.6, 0.4, 0.2]
ROWS = [[0.5, 0.25, 0.25, 0.0, 0.0], [0.0, 0.75, 0.0, 0.0, 0.25]]
INIT = """ATV-SOLID 1 lj 3
2 5 2 1 1 .01 3
.6 .4 .2 0 0 0 1
1.6 .4 .2 0 0 0 1
0 1
1 2 1 .75 4 .25
0 3 0 .5 1 .25 2 .25
"""
FRAME = " ".join(map(str, NODES))


def moment(x, f):
    return [
        sum(a * b - c * d for a, b, c, d in zip(x[i::3], f[j::3], x[j::3], f[i::3], strict=True))
        for i, j in ((1, 2), (2, 0), (0, 1))
    ]


def query(nodes):
    request = INIT + "0 " + " ".join(map(str, nodes)) + "\n1 " + FRAME + "\n"
    lines = subprocess.check_output([EXE], input=request, text=True, timeout=3).splitlines()
    check(len(lines) == 3, "step count")
    row = list(map(float, lines[1].split()))
    check(len(row) == 29 and all(map(math.isfinite, row)), "shape")
    return row[1], row[2:17]


energy, force = query(NODES)
sites = [dot(row, NODES[k::3]) for row in ROWS for k in range(3)]
reaction = [3 * (a - b) for a, b in zip(ATOMS, sites, strict=True)]
check(abs(energy - dot(reaction, reaction) / 6) < 1e-13, "link energy")
for k in range(3):
    check(abs(sum(force[k::3]) - sum(reaction[k::3])) < 1e-12, "resultant")
    check(abs(moment(NODES, force)[k] - moment(ATOMS, reaction)[k]) < 1e-12, "torque")
direction = [math.sin(i + 0.3) for i in range(15)]
lo, hi = [query([x + h * v for x, v in zip(NODES, direction, strict=True)])[0] for h in (-1e-5, 1e-5)]
error = abs((hi - lo) / 2e-5 + dot(force, direction))
check(error < 1e-9, "virtual work")
print("virtual work error", error)
for bad in (
    INIT.replace("lj", "metal"),
    INIT.replace("4 .25", "5 .25"),
    INIT.replace("1 .75", "1 .65"),
    INIT.replace("1 2 1", "0 2 1"),
    INIT + "0 nan",
    INIT + "0 0 0",
    INIT + "1 " + FRAME,
):
    result = subprocess.run([EXE], input=bad, text=True, capture_output=True, timeout=3, check=False)
    check(result.returncode == 1 and len(result.stdout.splitlines()) <= 1, "invalid input accepted")

# A short line must fail while the writer is still waiting for the reply.
# Closing stdin here would turn a protocol deadlock into an ordinary EOF.
with subprocess.Popen([EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as md:
    try:
        print(INIT + "0 0 0", file=md.stdin, flush=True)
        check(md.wait(timeout=2) == 1, "short frame accepted")
        check(md.stdout.read().splitlines() == ["ATV-SOLID-READY 1 lj 3"], "partial reply")
    finally:
        if md.poll() is None:
            md.kill()

frames = f"0 {FRAME}\n1 {FRAME}\n"
for request in (
    INIT.replace("1 lj", "1lj") + frames,
    INIT.replace("1.6 .4", ".6 .4") + frames,
    INIT + f"0 {FRAME} 1\n1 {FRAME}\n",
    INIT + frames.rstrip() + "bad\n",
):
    result = subprocess.run([EXE], input=request, text=True, capture_output=True, timeout=3, check=False)
    check(result.returncode == 1 and len(result.stdout.splitlines()) < 3, "record framing")
