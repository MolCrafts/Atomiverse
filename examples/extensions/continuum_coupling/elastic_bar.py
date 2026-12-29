"""One fixed-free bar element coupled to a two-atom chain in LJ units.

A one-dimensional partner of the same protocol: one node, y = z = 0.
"""

import math
import subprocess
import sys


def check(ok):
    if not ok:
        raise ValueError("unexpected chain response or balance error")


# Fields of a reply along y and z: the node force, then each atom.
ACROSS = [3, 4, 6, 7, 9, 10, 12, 13, 15, 16]


def setup(dt, steps):
    # Atoms one unit apart; the free left end has half the mass.
    return f"""ATV-SOLID 1 lj 3
2 1 1 1 {steps} {dt} 1
0 0 0 .1 0 0 .5
1 0 0 0 0 0 1
0 1
1 1 0 1"""


def coupled(exe, dt):
    steps = round(4 / dt)
    x, v = [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]
    face = velocity = work = drift = prev = last_face = last_b = 0.0
    with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as md:
        print(setup(dt, steps), file=md.stdin, flush=True)
        check(md.stdout.readline().split() == ["ATV-SOLID-READY", "1", "lj", "3"])
        for step in range(steps + 1):
            print(step, 1 + face, 0, 0, file=md.stdin, flush=True)
            data = list(map(float, md.stdout.readline().split()))
            check(len(data) == 17 and not any(data[i] for i in ACROSS))
            index, _, force = data[:3]
            a, va, b, vb = data[5], data[8], data[11] - 1, data[14]
            check(index == step and abs(force - (b - face)) < 1e-12)
            acc = 2 * (force - face)
            if step:
                velocity += dt * acc / 2
                work += (prev + force) * (face - last_face - b + last_b) / 2
            check(abs(work + force**2 / 2) < 1e-12)
            energy = (va**2 + velocity**2) / 4 + (vb**2 + (b - a) ** 2 + force**2 + face**2) / 2
            drift = max(drift, abs(energy - 0.0025))
            error = [a - x[0], b - x[1], face - x[2], va - v[0], vb - v[1], velocity - v[2]]
            check(all(math.isfinite(e) and abs(e) < 1e-10 for e in error))
            prev, last_face, last_b = force, face, b
            velocity += dt * acc / 2
            face += dt * velocity
            # Independent monolithic mass-lumped system, including the clamp.
            for half in range(2):
                p, q, r = x
                f = (2 * (q - p), p - 2 * q + r, 2 * (q - 2 * r))
                v = [u + dt * g / 2 for u, g in zip(v, f, strict=True)]
                if not half:
                    x = [y + dt * u for y, u in zip(x, v, strict=True)]
        check(md.wait(timeout=3) == 0)
    return drift


if __name__ == "__main__":
    exe = sys.argv[1]
    coarse, fine = (coupled(exe, h) for h in (0.04, 0.02))
    check(3.8 < coarse / fine < 4.2 and fine < 2e-6)
    print("peak energy errors", coarse, fine)
