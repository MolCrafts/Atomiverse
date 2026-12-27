"""Cartesian elimination over QQ. No closure angles or engine dependencies."""

import json
import math
import platform

import sympy as sp
from sympy import Matrix, Rational as Q

X, Y, Z = Matrix([1, 0, 0]), Matrix([0, 1, 0]), Matrix([0, 0, 1])
h = Q(1, 8)


def roots(p, flip, parallel):
    t = sp.Symbol("t")
    variables = sp.symbols("x:3" if parallel else "x:9")
    q = p.copy()
    if flip:
        q[2] = p[2] - 2 * h * Z
    for i in range(3, 6):
        k = 3 * (i - 3)
        q[i] = (
            q[3] + p[i] - p[3] if parallel and i > 3 else Matrix(variables[k : k + 3])
        )
    eq = []
    for i in range(len(p)):
        for j in range(max(0, i - 2), i):
            a, b = p[i] - p[j], q[i] - q[j]
            eq.append((a.dot(a) - b.dot(b)).expand())
    # A separating linear form distinguishes multiple lifts of one coordinate.
    # Compute the lex shape basis in the quotient via powers of t.
    g = sp.groebner(eq, *variables, domain=sp.QQ, order="grevlex")
    if list(g) == [1]:
        return []
    assert g.is_zero_dimensional
    form = sum((i * i + 1) * x for i, x in enumerate(variables))
    powers = [sp.Integer(1)]
    for degree in range(1, 18):
        powers.append(g.reduce(powers[-1] * form)[1])
        monomials = [sp.Poly(x, *variables).as_dict() for x in powers]
        matrix = Matrix(
            [[d.get(k, 0) for d in monomials] for k in set().union(*monomials)]
        )
        null = matrix.nullspace()
        if null:
            break
    poly = sum(c * t**i for i, c in enumerate(null[0]))
    coords = [g.reduce(x)[1] for x in variables]
    ids = list(set().union(*monomials))
    rhs = Matrix(
        [[sp.Poly(x, *variables).as_dict().get(k, 0) for x in coords] for k in ids]
    )
    coeff = matrix[:, :-1].gauss_jordan_solve(rhs)[0]
    lift = list(Matrix([[t**i for i in range(degree)]]) * coeff)
    for x, f in zip(coords, lift, strict=True):
        assert (
            x
            == sum(
                c * powers[i]
                for i, c in enumerate(reversed(sp.Poly(f, t).all_coeffs()))
            ).expand()
        )
    lift = [sp.Poly(f, t) for f in lift]
    out = []
    for (a, b), m in sp.intervals(poly, eps=Q(1, 10**90)):
        assert m in (1, 2)
        vals = []
        for f in lift:
            # Interval Horner bounds enclose each exact Cartesian lift.
            lo = hi = 0
            for c in f.all_coeffs():
                v = [u * w + c for u in (a, b) for w in (lo, hi)]
                lo, hi = min(v), max(v)
            assert hi - lo < Q(1, 10**30)
            vals.append(((lo + hi) / 2).evalf(45))
        sub = dict(zip(variables, vals, strict=True))
        r = [v.subs(sub).evalf(40) for v in q]
        axes = [(b - a).normalized() for a, b in zip(r[1:], r[2:])]
        cols = (
            axes[:3]
            if parallel
            else [u.col_join(x.cross(u)) for x, u in zip(r[1:], axes)]
        )
        d = abs(float(Matrix.hstack(*cols).det()))
        out.append(dict(points=[list(map(float, v)) for v in r], det=d, multiplicity=m))
    return out


def case(name, bonds, parallel=False):
    p = [Matrix([4, 4, 4])]
    for b in [X, Y + h * Z, *bonds]:
        p.append(p[-1] + b)
    sides = [roots(p, s, parallel) for s in (False, True)]
    for side in sides:
        side.sort(
            key=lambda r: [round(x * 1e8) for point in r["points"][3:6] for x in point]
        )
    if name == "images":
        for side in sides:
            side[:] = [
                r
                for r in side
                if all(
                    abs(x - y) < 1.003
                    for a, b in zip(r["points"], r["points"][1:])
                    for x, y in zip(a, b)
                )
            ]
    counts = list(map(len, sides))
    if min(counts) and all(r["det"] > 0 for side in sides for r in side):
        for side in sides:
            for r in side:
                p0, p1, _, p3 = r["points"][:4]
                if name == "asymmetric":
                    r["energy"] = 1 + (p1[0] - p3[0]) / math.dist(p1, p3)
                else:
                    r["energy"] = 0.75 * sum(
                        (math.dist(a, b) - 1) ** 2
                        for a, b in zip(r["points"], r["points"][1:])
                    )
                r["weight"] = math.exp(-r["energy"]) / r["det"]
        total = sum(r["weight"] for side in sides for r in side)
        for side, other in (sides, sides[::-1]):
            for r in side:
                r["pi"] = r["weight"] / total
                r["selection"] = 1 / len(other)
                r["ratios"] = [
                    r["det"] / v["det"] * len(other) / len(side) for v in other
                ]
                r["flux"] = [
                    min(r["weight"] / len(other), v["weight"] / len(side)) / total
                    for v in other
                ]
                r["self_flux"] = r["pi"] - sum(r["flux"])
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                sympy=sp.__version__,
                name=name,
                parallel=parallel,
                input=[list(map(str, v)) for v in p],
                counts=counts,
                sides=sides,
            )
        )
    )


if __name__ == "__main__":
    case("parallel", [X, Y + Z, Z], True)
    case("local", [X - h * Z, Y, Z, X, Y])
    case("near", [Z + X / 10000, Y, Z], True)
    case("asymmetric", [X + Z, Y - X, Z + X, X + Y, Y + Z])

    case("images", [X - h * Z, Y, Z, X, Y])
    case("empty", [X / 4 + Y + Z, Z, X], True)
    case("tangent", [Z, Y, Z], True)
