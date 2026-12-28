"""Independent Legendre Green function for a spherical dielectric boundary."""

import argparse
import json
from pathlib import Path

import mpmath as mp


def modes(ei, eo, x, order):
    for l in range(order + 1):

        def exterior(r):
            if x == 0:
                return r ** (-l - 1)
            return mp.besselk(l + mp.mpf("0.5"), x * r) / mp.sqrt(x * r)

        value = exterior(mp.mpf(1))
        derivative = mp.diff(exterior, 1)
        d = derivative / value if x else -(l + 1)

        def reaction(e):
            return (ei * (l + 1) + e * d) / (ei * l - e * d)

        b = reaction(eo)
        amplitude = (1 + b) / value
        assert abs(1 + b - amplitude * value) < mp.mpf("1e-60")
        assert abs(ei * (-l - 1 + l * b) - eo * amplitude * derivative) < mp.mpf(
            "1e-60"
        )
        assert abs(reaction(ei + mp.mpf("1e-40")) - reaction(ei)) < mp.mpf("1e-39")
        yield b


def observables(rows, a, ei, coefficients):
    k = mp.mpf("8.9875517923e9") * mp.mpf("1.602176634e-19") / mp.mpf("1e-10")
    q = [mp.mpf(str(row[0])) for row in rows]
    coords = [mp.mpf(v) for row in rows for v in row[1:]]

    def energy(*xyz):
        u = [[v / a for v in xyz[i : i + 3]] for i in range(0, len(xyz), 3)]
        total = 0
        for i, p in enumerate(u):
            for j in range(i + 1):
                r = u[j]
                s = mp.sqrt(mp.fdot(p, p) * mp.fdot(r, r))
                dot = mp.fdot(p, r)
                # l=1 is a Cartesian dot product, even at the origin.
                g = coefficients[0] + coefficients[1] * dot
                if s:
                    g += mp.fsum(
                        b * s**l * mp.legendre(l, dot / s)
                        for l, b in enumerate(coefficients[2:], 2)
                    )
                total += (1 if i == j else 2) * q[i] * q[j] * g
        return k * total / (2 * ei * a)

    forces = [
        -mp.diff(lambda v: energy(*coords[:i], v, *coords[i + 1 :]), t)
        for i, t in enumerate(coords)
    ]
    virial = [
        mp.fdot(coords[i::3], forces[j::3])
        for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    ]
    return [energy(*coords), *forces, *virial]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dps", type=int, default=80)
    parser.add_argument("--order", type=int, default=96)
    parser.add_argument("--check-order", type=int, default=128)
    parser.add_argument("--production-order", type=int, default=48)
    args = parser.parse_args()
    mp.mp.dps = args.dps
    deck = json.loads(args.input.read_text())
    a, ei = deck["radius"], mp.mpf(deck["solute_dielectric"])
    orders = [args.production_order, args.order, args.check_order]
    for eo in deck["solvent_dielectrics"]:
        for kappa in deck["kappas"]:
            b = list(modes(ei, mp.mpf(eo), mp.mpf(kappa) * a, max(orders)))
            for name, rows in deck["charges_and_offsets"].items():
                low, ref, high = [observables(rows, a, ei, b[: n + 1]) for n in orders]
                for v, w, z in zip(low, ref, high, strict=True):
                    assert max(abs(v - w), abs(z - w)) <= abs(w) * mp.mpf("1e-12")
                print(
                    json.dumps(
                        dict(
                            mpmath=mp.__version__,
                            dps=args.dps,
                            units="metal",
                            orders=orders,
                            name=name,
                            center=deck["center"],
                            radius=a,
                            solute_dielectric=deck["solute_dielectric"],
                            solvent_dielectric=eo,
                            kappa=kappa,
                            rows=rows,
                            energy=float(ref[0]),
                            forces=list(map(float, ref[1:-6])),
                            virial=list(map(float, ref[-6:])),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
