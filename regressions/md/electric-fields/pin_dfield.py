"""Print independent static and harmonic constant-D fixtures as JSON lines."""

import json
from decimal import Decimal
from math import cos, pi, sqrt

E = Decimal("1.602176634e-19")
NA = Decimal("6.02214076e23")
K = Decimal("8.9875517923e9") * E / Decimal("1e-10")
PI = Decimal("3.14159265358979323846264338328")
SOURCE = "Zhang-Sprik PRB 93 144201 (2016), Cox-Sprik JCP 151 064506 (2019)"


def pin(style, q, xyz, images, field, feedback):
    c = E * NA / 4184 if style == "real" else 1
    k = 1 if style == "lj" else K * c
    charges = [Decimal(str(a)) for a in q]
    mx, my, mz = [
        sum(a * (r[j] + 10 * i[j]) for a, r, i in zip(charges, xyz, images))
        for j in range(3)
    ]
    dx, dy, dz = [c * Decimal(str(d)) for d in field]
    pz = mz / 1000
    ez = dz - 4 * PI * k * pz if feedback else dz
    axial = 1000 * ez**2 / (8 * PI * k) if feedback else -dz * mz
    print(
        json.dumps(
            dict(
                reference=SOURCE,
                units=style,
                q=q,
                xyz=xyz,
                images=images,
                field=field,
                feedback=feedback,
                Pz=pz,
                Ez=ez / c,
                energy=axial - dx * mx - dy * my,
                forces=[[a * dx, a * dy, a * ez] for a in charges],
            ),
            default=float,
        )
    )


if __name__ == "__main__":
    pin("lj", [1], [[1, 1, 1]], [[0] * 3], [0.1, 0, 0], False)
    for feedback in (False, True):
        for style in ("lj", "metal"):
            pin(
                style,
                [1, -1],
                [[5, 5, 6], [5, 5, 4]],
                [[0] * 3] * 2,
                [0, 0, 0.5],
                feedback,
            )
        for style in ("lj", "real", "metal"):
            pin(
                style,
                [1, -0.5, 0],
                [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                [[1, -1, 1], [-1, 1, -1], [0] * 3],
                [0.125, -0.25, 0.375],
                feedback,
            )
    ftm2v = float(E * NA / 10)
    K = float(K)
    omega = sqrt(4 * pi * K * ftm2v / (0.5 * 1000))
    for steps in (266, 532):
        print(
            json.dumps(
                dict(
                    reference=SOURCE,
                    units="metal",
                    steps=steps,
                    dt=0.0001,
                    separation=2 * cos(steps * 0.0001 * omega),
                    total=8 * pi * K / 1000,
                    ftm2v=ftm2v,
                    k=K,
                )
            )
        )
