"""Parry (1975, 1976), Gaussian subtraction per Reed et al. (2007).
Affine derivatives adapt the point-only parry_2d.py arithmetic deck.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import mpmath
from mpmath import mp


def evaluate(task):
    (box, atoms), (digits, real, modes, alpha), axis = task
    mp.dps = digits
    a = mp.mpf(alpha)
    ke = mp.mpf("8.9875517923e9") * mp.mpf("1.602176634e-9")
    pi = mp.pi
    root = mp.sqrt(pi)
    n = len(atoms)
    m = sum(row[3] > 0 for row in atoms)

    @lru_cache(None)
    def wave(g, z):
        return [mp.exp(g * u) * mp.erfc(g / (2 * a) + a * u) for u in (z, -z)]

    def solve(step):
        strain = [mp.zero] * 6
        strain[axis] = step
        xx, yy, zz, xy, xz, yz = strain
        lx, ly, tilt = box[0] * (1 + xx), box[1] * (1 + yy), box[1] * xy
        area = lx * ly
        rows = []
        for row in atoms:
            x, y, z, e, v = map(lambda x: mp.mpf(str(x)), row)
            rows.append(
                (
                    x * (1 + xx) + y * xy + z * xz,
                    y * (1 + yy) + z * yz,
                    z * (1 + zz),
                    e,
                    v,
                )
            )
        K = mp.matrix(n)
        pairs = []
        for i, (x, y, z, e, _) in enumerate(rows):
            for j, (X, Y, Z, E, _) in enumerate(rows[: i + 1]):
                dx, dy, dz = x - X, y - Y, z - Z
                beta = (
                    1 / mp.sqrt(sum(1 / t**2 for t in (e, E) if t)) if e or E else None
                )
                k = (
                    -2
                    * pi
                    / area
                    * (dz * mp.erf(a * dz) + mp.exp(-((a * dz) ** 2)) / (a * root))
                )
                f = mp.matrix([0, 0, 2 * pi / area * mp.erf(a * dz)])
                for h, l in product(range(-real, real + 1), repeat=2):
                    d = mp.matrix([dx + h * lx + l * tilt, dy + l * ly, dz])
                    r = mp.norm(d)
                    if not r:
                        k += 2 * ((beta or 0) - a) / root
                        continue
                    for c, sign in ((a, 1), (beta, -1)):
                        if c:
                            u = sign * mp.erfc(c * r) / r
                            k += u
                            if axis < 0:
                                f += d * (
                                    (u + sign * 2 * c / root * mp.exp(-((c * r) ** 2)))
                                    / r**2
                                )
                for h, l in product(range(modes + 1), range(-modes, modes + 1)):
                    if not h and l <= 0:
                        continue
                    gx = 2 * pi * h / lx
                    gy = (2 * pi * l - tilt * gx) / ly
                    g = mp.sqrt(gx**2 + gy**2)
                    plus, minus = wave(g, dz)
                    phase = gx * dx + gy * dy
                    w = 2 * pi / area
                    k += w * mp.cos(phase) * (plus + minus) / g
                    if axis < 0:
                        t = w * mp.sin(phase) * (plus + minus) / g
                        f += mp.matrix(
                            [gx * t, gy * t, -w * mp.cos(phase) * (plus - minus)]
                        )
                K[i, j] = K[j, i] = ke * k
                pairs.append((i, j, ke * f))
        q = mp.matrix([r[4] if not r[3] else 0 for r in rows])
        psi = mp.matrix([r[4] for r in rows[:m]])
        b = (K * q)[:m, :]
        A = K[:m, :m]
        border = mp.matrix(m + 1)
        border[:m, :m] = A
        for i in range(m):
            border[i, m] = border[m, i] = -1
        sol = mp.lu_solve(border, mp.matrix([*list(psi - b), sum(q)]))
        Q = sol[:m, :]
        ion = mp.fdot(q, K * q) / 2
        q[:m, :] = Q
        U = mp.fdot(q, K * q) / 2
        omega = U - mp.fdot(psi, Q)
        if axis >= 0:
            return omega
        forces = mp.matrix(n, 3)
        for i, j, f in pairs:
            for c in range(3):
                forces[i, c] += q[i] * q[j] * f[c]
                forces[j, c] -= q[i] * q[j] * f[c]
        return dict(
            A=list(A),
            b=list(b),
            Q=list(Q),
            offset=[sol[m]],
            potential=list(A * Q + b),
            terms=[mp.fdot(Q, A * Q) / 2, mp.fdot(Q, b), ion],
            U=[U],
            omega=[omega],
            forces=list(forces),
            net=[sum(q)],
            balance=[sum(forces[:, c]) for c in range(3)],
        )

    if axis < 0:
        return solve(mp.zero)
    h = mp.power(10, -digits // 3)
    return (solve(-h) - solve(h)) / (2 * h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    for key in ("digits", "check-digits"):
        parser.add_argument("--" + key, type=int, required=True)
    for key in ("check-shells", "check-alpha"):
        parser.add_argument("--" + key, action="store_true", required=True)
    args = parser.parse_args()
    mp.dps = args.check_digits
    settings = [
        (args.digits, 3, 9, "0.5"),
        (args.check_digits, 3, 9, "0.5"),
        (args.check_digits, 4, 9, "0.5"),
        (args.check_digits, 4, 11, "0.5"),
        (args.check_digits, 4, 11, "0.56"),
    ]
    with open(args.cases) as source:
        cases = json.load(source)
    tasks = [
        (case, s, i) for case in cases.values() for s in settings for i in range(-1, 6)
    ]
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        results = pool.map(evaluate, tasks)
        for name, case in cases.items():
            previous = None
            for s in settings:
                data = next(results)
                data["virial"] = [next(results) for _ in range(6)]
                if previous:
                    for key, values in data.items():
                        for x, y in zip(values, previous[key], strict=True):
                            if abs(x - y) > (
                                mp.mpf("1e-18")
                                if abs(x) < mp.mpf("1e-18")
                                else abs(x) * mp.mpf("1e-12")
                            ):
                                raise ValueError((name, s, key, x, y))
                previous = data
            print(
                json.dumps(
                    dict(
                        name=name,
                        inputs=case,
                        units="metal",
                        mpmath=mpmath.__version__,
                        settings=settings,
                        values={
                            k: [float(x) if abs(x) > 1e-18 else 0 for x in v]
                            for k, v in data.items()
                        },
                    )
                ),
                flush=True,
            )
