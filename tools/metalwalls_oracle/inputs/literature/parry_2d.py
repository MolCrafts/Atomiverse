"""D. E. Parry, Surf. Sci. 49 (1975) 433 and 54 (1976) 195.
Arbitrary precision arithmetic deck for a rectangular 12 by 10 surface.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import mpmath
from mpmath import mp


def evaluate(task):
    name, atoms, digits, shell, alpha, variable = task
    mp.dps = digits
    a = mp.mpf(alpha)
    ke = mp.mpf("8.9875517923e9") * mp.mpf("1.602176634e-9") if name == "metal" else 1
    pi = mp.pi
    n = len(atoms)

    @lru_cache(None)
    def wave(g, z):
        return (
            pi / g * sum(mp.exp(g * u) * mp.erfc(g / (2 * a) + a * u) for u in (z, -z))
        )

    def energy(step):
        perturb = [mp.zero] * (3 * n + 6)
        perturb[variable] = step
        xx, yy, zz, xy, xz, yz = perturb[-6:]
        lx, ly, tilt = 12 * (1 + xx), 10 * (1 + yy), 10 * xy
        area = lx * ly
        rows = [
            (
                x * (1 + xx) + y * xy + z * xz + perturb[3 * i],
                y * (1 + yy) + z * yz + perturb[3 * i + 1],
                z * (1 + zz) + perturb[3 * i + 2],
                q,
            )
            for i, (x, y, z, q) in enumerate(atoms)
        ]
        total = -a * sum(row[3] ** 2 for row in rows) / mp.sqrt(pi)
        zero = mp.zero
        for i, (x, y, z, q) in enumerate(rows):
            for j, (X, Y, Z, Q) in enumerate(rows[: i + 1]):
                dx, dy, dz = x - X, y - Y, z - Z
                w = mp.mpf(q) * Q / (2 if i == j else 1)
                for h, k in product(range(-shell, shell + 1), repeat=2):
                    if i == j and h == k == 0:
                        continue
                    r = mp.sqrt(
                        (dx + h * lx + k * tilt) ** 2 + (dy + k * ly) ** 2 + dz**2
                    )
                    total += w * mp.erfc(a * r) / r
                zero -= (
                    w
                    * 2
                    * pi
                    / area
                    * (
                        dz * mp.erf(a * dz)
                        + mp.exp(-((a * dz) ** 2)) / (a * mp.sqrt(pi))
                    )
                )
                for h, k in product(
                    range(2 * shell + 1), range(-2 * shell, 2 * shell + 1)
                ):
                    if h == 0 and k <= 0:
                        continue
                    gx = 2 * pi * h / lx
                    gy = (2 * pi * k - tilt * gx) / ly
                    g = mp.sqrt(gx**2 + gy**2)
                    total += 2 * w * mp.cos(gx * dx + gy * dy) * wave(g, dz) / area
        return ke * (total + zero), ke * zero

    if variable < 0:
        return energy(mp.zero)
    # Hold the integer lattice sets fixed during symmetric differentiation.
    h = mp.power(10, -(digits // 3))
    return -(energy(h)[0] - energy(-h)[0]) / (2 * h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--digits", type=int, required=True)
    parser.add_argument("--check-digits", type=int, required=True)
    parser.add_argument("--check-alpha", action="store_true")
    parser.add_argument("--check-shells", action="store_true")
    args = parser.parse_args()
    mp.dps = args.digits
    with open(args.cases) as source:
        cases = json.load(source)
    settings = [
        (args.digits, 3, "0.24"),
        (args.check_digits, 4 if args.check_shells else 3, "0.24"),
    ]
    if args.check_alpha:
        settings.append((args.check_digits, 4, "0.28"))
    tasks = [
        (name, atoms, *setting, var)
        for name, atoms in cases.items()
        for setting in settings
        for var in range(-1, 3 * len(atoms) + 6)
    ]
    with ProcessPoolExecutor(max_workers=32) as pool:
        results = iter(pool.map(evaluate, tasks))
        for name, atoms in cases.items():
            for index, (_, _, alpha) in enumerate(settings):
                energy, zero = next(results)
                values = [energy] + [next(results) for _ in range(3 * len(atoms) + 6)]
                if index == 0:
                    ref, mode = values, zero
                else:
                    for x, y in zip(values, ref):
                        if abs(x - y) > (
                            abs(y) * mp.mpf("1e-12")
                            if abs(y) > mp.mpf("1e-18")
                            else mp.mpf("1e-18")
                        ):
                            raise ValueError((name, x, y))
                    if alpha == settings[0][2] and not mp.almosteq(
                        mode, zero, rel_eps=mp.mpf("1e-12")
                    ):
                        raise ValueError(name)
            print(
                json.dumps(
                    {
                        "name": name,
                        "mpmath": mpmath.__version__,
                        "settings": settings,
                        "zero": mp.nstr(mode, 20),
                        "values": [mp.nstr(x, 20) for x in ref],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
