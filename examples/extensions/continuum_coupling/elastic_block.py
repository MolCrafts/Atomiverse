"""A linear tetrahedron coupled to a five-atom cluster in reduced units."""

import math
import subprocess
import sys

D = range(3)
FACE = [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0, 0.0]
# The fourth vertex (0,0,-4) is fixed. Gradients for the free nodes.
GRAD = ((-0.25, -0.25, 0.25), (0.25, 0.0, 0.0), (0.0, 0.25, 0.0))
VOLUME = 64 / 6
ATOMS = [0.5, 0.5, 0.0, 1.5, 0.5, 0.0, 1.5, 1.5, 0.0, 0.5, 1.5, 0.0, 0.5, 0.5, 1.0]
BONDS = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4)]
MASS = [1.0, 2.0, 1.0, 1.0, 0.5]
VELOCITY = [0.01, -0.02, 0.03] + [0.0] * 9 + [0.04, 0.05, -0.08]
H = [(1 - (x + y) / 4, x / 4, y / 4) for x, y in zip(ATOMS[:12:3], ATOMS[1:12:3], strict=True)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def advance(a, rate, h):
    return [x + h * y for x, y in zip(a, rate, strict=True)]


def elastic(u):
    # Unit density, lambda = mu = 1. Constant strain in a linear tetrahedron.
    g = [[dot(u[i::3], [r[j] for r in GRAD]) for j in D] for i in D]
    trace = sum(g[i][i] for i in D)
    stress = [[g[i][j] + g[j][i] + (trace if i == j else 0.0) for j in D] for i in D]
    return [VOLUME * dot(row, grad) for grad in GRAD for row in stress]


def setup(dt, steps):
    lines = ["ATV-SOLID 1 lj 3", f"5 3 4 5 {steps} {dt} 2"]
    for i, mass in enumerate(MASS):
        row = slice(3 * i, 3 * i + 3)
        lines.append(" ".join(map(str, ATOMS[row] + VELOCITY[row] + [mass])))
    lines.extend(f"{a} {b}" for a, b in BONDS)
    for i in (3, 0, 2, 1):
        a, b, c = H[i]
        lines.append(f"{i} 3 0 {a} 1 {b} 2 {c}")
    return "\n".join(lines)


def atom_forces(x, face):
    # Reference assembled directly from pair lengths and triangle coordinates.
    force, reaction, energy = [0.0] * 15, [0.0] * 9, 0.0
    for a, b in BONDS:
        r = [x[3 * a + k] - x[3 * b + k] for k in D]
        length = math.sqrt(dot(r, r))
        energy += 0.5 * (length - 1) ** 2
        for k in D:
            f = (1 / length - 1) * r[k]
            force[3 * a + k] += f
            force[3 * b + k] -= f
    link = 0.0
    for i, weights in enumerate(H):
        for k in D:
            gap = x[3 * i + k] - dot(weights, face[k::3])
            link += gap**2
            force[3 * i + k] -= 2 * gap
            for j in D:
                reaction[3 * j + k] += 2 * gap * weights[j]
    return force, reaction, energy, link


def run(exe, dt, internal=elastic):
    steps = round(1 / dt)
    masses = [m for m in MASS for _ in D]
    u, v = [0.0] * 9, [0.0] * 9
    # Advance a separate reference trajectory without feeding back MD replies.
    ur, wr = [0.0] * 9, [0.0] * 9
    xr, vr = ATOMS, VELOCITY
    initial = 0.5 * dot(masses, [a * a for a in vr])
    drift = error = 0.0
    with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as md:
        print(setup(dt, steps), file=md.stdin, flush=True)
        check(md.stdout.readline().split() == ["ATV-SOLID-READY", "1", "lj", "3"], "handshake")
        for step in range(steps + 1):
            face = advance(FACE, u, 1.0)
            print(step, *face, file=md.stdin, flush=True)
            data = list(map(float, md.stdout.readline().split()))
            check(len(data) == 41 and data[0] == step and all(map(math.isfinite, data)), "frame")
            f, state = data[2:11], data[11:]
            x = [a for i, a in enumerate(state) if i % 6 < 3]
            vel = [a for i, a in enumerate(state) if i % 6 >= 3]
            force, expected, _, link = atom_forces(xr, advance(FACE, ur, 1.0))
            bonds = atom_forces(x, face)[2]
            acc = [a / m for a, m in zip(force, masses, strict=True)]
            ref_acc = [4 * (a - b) / VOLUME for a, b in zip(expected, elastic(ur), strict=True)]
            restoring = internal(u)
            fe_acc = [4 * (a - b) / VOLUME for a, b in zip(f, restoring, strict=True)]
            if step:
                vr = advance(vr, acc, dt / 2)
                wr = advance(wr, ref_acc, dt / 2)
                v = advance(v, fe_acc, dt / 2)
            error = max(
                error,
                *(
                    abs(a - b)
                    for a, b in zip(x + vel + f + u + v + [data[1]], xr + vr + expected + ur + wr + [link], strict=True)
                ),
            )
            total = (
                bonds
                + data[1]
                + 0.5 * dot(masses, [a * a for a in vel])
                + 0.5 * dot(u, restoring)
                + VOLUME * dot(v, v) / 8
            )
            drift = max(drift, abs(total - initial))
            if step < steps:
                vr = advance(vr, acc, dt / 2)
                xr = advance(xr, vr, dt)
                wr = advance(wr, ref_acc, dt / 2)
                v = advance(v, fe_acc, dt / 2)
                ur = advance(ur, wr, dt)
                u = advance(u, v, dt)
        check(md.wait(timeout=3) == 0, "MD exit")
    check(error < 1e-10 and all(max(map(abs, u[k::3])) > 1e-5 for k in D), "3D response")
    print("dt, peak state/force/link error, energy drift", dt, error, drift)
    return drift, u


if __name__ == "__main__":
    coarse, _ = run(sys.argv[1], 0.02)
    fine, _ = run(sys.argv[1], 0.01)
    check(3.8 < coarse / fine < 4.2 and fine < 1e-6, "energy convergence")
