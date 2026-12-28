"""Exact constrained minima, independent of Atomiverse."""

import json
import platform
from fractions import Fraction as F


def record(case, inputs, q, energy, gap, gradient, normal):
    multiplier = -sum(g * n for g, n in zip(gradient, normal, strict=True)) / sum(
        n * n for n in normal
    )
    residual = sum(
        (g + multiplier * n) ** 2 for g, n in zip(gradient, normal, strict=True)
    )
    assert gap == residual == 0
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                case=case,
                inputs=inputs,
                q=q,
                energy_a=energy + gap / 2,
                energy_b=energy - gap / 2,
                gap=gap,
                projected_force_squared=residual,
            ),
            default=str,
        )
    )


if __name__ == "__main__":
    h = [2, 4, 6, 2, 4, 6]
    a = [1, 2, 0, 1, 0, 0]
    b = 3
    for count in (6, 3):
        fixed = [] if count == 6 else [1, 0, 0]
        d = b - sum(a[count + i] * v for i, v in enumerate(fixed))
        s = sum(F(a[i] ** 2, h[i]) for i in range(count))
        q = [F(a[i], h[i]) * d / s for i in range(count)] + list(map(F, fixed))
        record(
            "free" if count == 6 else "fixed",
            dict(h=h, a=a, b=b, fixed=fixed),
            q,
            sum(h[i] * v**2 for i, v in enumerate(q)) / 2,
            sum(a[i] * v for i, v in enumerate(q)) - b,
            [h[i] * q[i] for i in range(count)],
            a[:count],
        )

    # On the seam each nonconstant term of 1 + 4y² + y⁴ + 3z² is nonnegative.
    y = z = F(0)
    x = 1 + y**2
    record(
        "curved",
        dict(h=[2, 4, 6], gap="x-1-y^2"),
        [x, y, z],
        x**2 + 2 * y**2 + 3 * z**2,
        x - 1 - y**2,
        [2 * x, 4 * y, 6 * z],
        [1, -2 * y, 0],
    )

    x = F(1, 2)
    for y in (2, 1):
        a = (x + 1) ** 2 / 2 + 2 * (y - 2) ** 2
        b = (x - 1) ** 2 / 2 + 2 * (y - 2) ** 2 + 1
        print(
            json.dumps(
                dict(
                    python=platform.python_version(),
                    case="translated",
                    q=[str(x), y, 0],
                    energy_a=str(a),
                    energy_b=str(b),
                    fa=[str(-x - 1), 4 * (2 - y), 0],
                    fb=[str(1 - x), 4 * (2 - y), 0],
                    gap=str(a - b),
                    norm=0,
                )
            )
        )
