"""Conducting periodic Green function. Run with Python and mpmath."""

import argparse
import itertools
import json
import sys
from functools import cache

import mpmath as mp

axes = range(3)
length = (10, 10, 20)
strain = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def pin(deck, beta, displacement=0, shear=0):
    c = mp.mpf("8.9875517923e9") * mp.mpf("1.602176634e-9")
    xyz = [(0, 0, 8), (0, 0, 12), (0, 0, 2), (0, 0, 18)]
    if deck == "offset":
        xyz = [(2, 3, 8), (3, 4, 10), (1, 2, 2), (4, 1, 18)]
    if deck == "image":
        xyz[1] = (10, 0, 12)
    # Optional displacement of ion 0 or volume-preserving xy shear.
    xyz[0] = (xyz[0][0] + displacement, *xyz[0][1:])
    alpha = [1, mp.mpf("1.5")] if deck != "bare" else []
    n = 2 + 3 * len(alpha)
    perm = [1, mp.mpf("-0.5") if deck == "offset" else -1]
    modes = []
    for h in itertools.product(range(-10, 11), range(-10, 11), range(21)):
        if h[::-1] <= (0, 0, 0):
            continue
        k = [2 * mp.pi * h[a] / length[a] for a in axes]
        k[1] -= shear * k[0]
        s = dot(k, k)
        if s < 200 * beta**2:
            modes.append((k, mp.pi / 250 * mp.exp(-s / (4 * beta**2)) / s))

    @cache
    def green(r, electrodes, polar, self_pair):
        # Differentiate the scalar lattice potential before contracting moments.
        base = -mp.pi / (2000 * beta**2)
        g = base
        grad = mp.matrix(3, 1)
        hess = mp.matrix(3)
        gamma = 2 / mp.sqrt(electrodes) if electrodes else 0
        if self_pair:
            g += 2 * (gamma - beta) / mp.sqrt(mp.pi)
            hess += mp.eye(3) * 4 * (beta**3 - gamma**3) / (3 * mp.sqrt(mp.pi))
        images = []
        for t in itertools.product(range(-4, 5), repeat=3):
            d = [r[a] + t[a] * length[a] for a in axes]
            d[0] += shear * d[1]
            u = dot(d, d)
            if not u or u > 625:
                continue

            def radial(v):
                x = mp.sqrt(v)
                return (mp.erfc(beta * x) - (mp.erfc(gamma * x) if gamma else 0)) / x

            g += radial(u)
            p = 2 * mp.diff(radial, u)
            q = 4 * mp.diff(radial, u, 2)
            if polar:
                z = mp.mpf(".39") ** 3 * u ** mp.mpf("1.5") / mp.sqrt(polar)
                p += mp.exp(-z) / mp.sqrt(u) ** 3
                q -= 3 * (1 + z) * mp.exp(-z) / mp.sqrt(u) ** 5
            v = mp.matrix(d)
            grad += v * p
            hess += mp.eye(3) * p + v * v.T * q
            images.append(d)
        for k, w in modes:
            co, si = mp.cos_sin(dot(r, k) + shear * r[1] * k[0])
            g += w * co
            for a in axes:
                grad[a] -= w * si * k[a]
                for b in axes:
                    hess[a, b] -= w * co * k[a] * k[b]
        return g, grad, hess, images

    pairs = []
    for i in range(4):
        for j in range(i + 1):
            r = tuple(x - y for x, y in zip(xyz[i], xyz[j], strict=True))
            e = int(i >= 2) + int(j >= 2)
            pol = alpha[i] * alpha[j] if i < len(alpha) else 0
            pairs.append((i, j, e, pol, green(r, e, pol, i == j)))

    def unpack(x):
        return perm + [x[0], x[1]], [
            mp.matrix([x[2 + 3 * i + a] if i < len(alpha) else 0 for a in axes])
            for i in range(4)
        ]

    def omega(x):
        charges, mu = unpack(x)
        value = sum(dot(mu[i], mu[i]) / (2 * al) for i, al in enumerate(alpha))
        for i, j, _, _, (g, grad, hess, _) in pairs:
            value += (
                charges[i] * charges[j] * g
                + dot(grad, mu[i] * charges[j] - mu[j] * charges[i])
                - dot(mu[i], hess * mu[j])
            ) / (2 if i == j else 1)
        return c * value - x[1]

    zero = mp.matrix(n, 1)
    matrix = mp.matrix(n + 1)
    rhs = mp.matrix(n + 1, 1)
    for i in range(n):
        a = mp.eye(n)[:, i]
        rhs[i] = (omega(-a) - omega(a)) / 2
        for j in range(n):
            b = mp.eye(n)[:, j]
            matrix[i, j] = omega(a + b) - omega(a) - omega(b) + omega(zero)
    for i in (0, 1):
        matrix[n, i] = matrix[i, n] = 1
    rhs[n] = -sum(perm)
    x = mp.lu_solve(matrix, rhs)
    if displacement or shear:
        return omega(x)
    charges, mu = unpack(x)
    force = mp.matrix(4, 3)
    virial = mp.matrix(6, 1)
    for i, j, e, pol, (_, _, _, images) in pairs:
        gamma = 2 / mp.sqrt(e) if e else 0

        def energy(d, gamma=gamma, pol=pol, i=i, j=j):
            u = dot(d, d)

            def scalar(v):
                r = mp.sqrt(v)
                return (mp.erfc(beta * r) - (mp.erfc(gamma * r) if gamma else 0)) / r

            p = 2 * mp.diff(scalar, u)
            q = 4 * mp.diff(scalar, u, 2)
            if pol:
                z = mp.mpf(".39") ** 3 * u ** mp.mpf("1.5") / mp.sqrt(pol)
                p += mp.exp(-z) / mp.sqrt(u) ** 3
                q -= 3 * (1 + z) * mp.exp(-z) / mp.sqrt(u) ** 5
            return (
                charges[i] * charges[j] * scalar(u)
                + p
                * (dot(d, mu[i] * charges[j] - mu[j] * charges[i]) - dot(mu[i], mu[j]))
                - q * dot(d, mu[i]) * dot(d, mu[j])
            )

        for d in images:
            for a in axes:
                step = mp.mpf("1e-25")
                f = (
                    -c
                    * mp.im(energy([d[b] + 1j * step * (a == b) for b in axes]))
                    / step
                )
                force[i, a] += f
                force[j, a] -= f
                for l, (b, m) in enumerate(strain):
                    if b == a:
                        virial[l] += f * d[m] / (2 if i == j else 1)
    for k, w in modes:
        phase = [mp.exp(1j * dot(k, r)) for r in xyz]
        terms = [(charges[i] + 1j * dot(k, mu[i])) * phase[i] for i in range(4)]
        s = sum(terms)
        for i in range(4):
            for a in axes:
                force[i, a] += c * w * k[a] * mp.im(terms[i] * mp.conj(s))
        for l, (a, b) in enumerate(strain):
            ds = sum(phase[i] * mu[i][b] for i in range(4))
            scale = int(a == b) - 2 * k[a] * k[b] * (1 / dot(k, k) + 1 / (4 * beta**2))
            virial[l] += (
                c * w * (scale * abs(s) ** 2 / 2 - k[a] * mp.im(ds * mp.conj(s)))
            )
    return {
        "deck": deck,
        "beta": float(beta),
        "python": sys.version.split()[0],
        "mpmath": mp.__version__,
        "dps": mp.mp.dps,
        "residual": float(mp.norm(matrix * x - rhs)),
        "q": list(map(float, charges)),
        "mu": [list(map(float, v)) for v in mu],
        "force": [[float(force[i, a]) for a in axes] for i in range(4)],
        "virial": list(map(float, virial)),
        "omega": float(omega(x)),
        "work": float(-x[1]),
        "electrostatic": float(omega(x) + x[1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dps", type=int, default=60)
    parser.add_argument("--splits", nargs="+", default=["0.30", "0.40"])
    parser.add_argument("--deck", nargs="+", default=["e5", "offset", "bare", "image"])
    args = parser.parse_args()
    mp.mp.dps = args.dps
    for case in args.deck:
        for split in args.splits:
            beta = mp.mpf(split)
            record = pin(case, beta)
            if case == "offset":
                h = mp.mpf("1e-7")
                for key in ("displacement", "shear"):
                    record[key] = float(
                        (pin(case, beta, **{key: -h}) - pin(case, beta, **{key: h}))
                        / (2 * h)
                    )
            print(json.dumps(record), flush=True)
