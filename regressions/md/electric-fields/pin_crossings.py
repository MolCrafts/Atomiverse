"""Print closed-form orthorhombic crossing records for dfield.cpp."""

import platform
from math import acos, cos, floor, pi, prod, sin

elementary_charge = 1.602176634e-19
avogadro = 6.02214076e23
lengths = (10, 12, 14)
volume = prod(lengths)
start_plus = (19.7, -11.7, 13.7)
start_minus = (0.3, 11.7, 0.3)
source = f"PRB93-144201+JCP151-064506/Python-{platform.python_version()}"

for style, dt, joule, second in (
    ("lj", 0.02, 1, 1),
    ("real", 0.2, 4184 / avogadro, 1e-15),
    ("metal", 0.0002, elementary_charge, 1e-12),
):
    if style == "lj":
        k = qe2f = impulse = 1
    else:
        k = 8.9875517923e9 * elementary_charge**2 / (joule * 1e-10)
        qe2f = elementary_charge / joule
        impulse = joule * second**2 / ((1e-3 / avogadro) * 1e-20)
    for mode in ("vacuum", "feedback", "zero", "additive"):
        dx, dy = 0.125 * qe2f, -0.25 * qe2f
        dz = 0 if mode == "zero" else 0.375 * qe2f
        extra = 0.0625 * qe2f if mode == "additive" else 0
        for n in (1, 2, 7):
            # Unit masses and charges. The initial relative drift per step
            # is 0.38 along +x,-y,+z. The centre drifts by 0.01.
            separation, centre = [], []
            for axis, field in enumerate((dx + extra, dy, dz)):
                sign = -1 if axis == 1 else 1
                a, b = start_plus[axis], start_minus[axis]
                centre.append((a + b) / 2 + sign * 0.01 * n)
                if axis == 2 and mode != "vacuum":
                    spring = 4 * pi * k / volume
                    equilibrium = dz / spring
                    theta = acos(1 - spring * impulse * dt**2)
                    s = equilibrium + (a - b - equilibrium) * cos(n * theta)
                    s += 0.38 * sin(n * theta) / sin(theta)
                else:
                    s = a - b + sign * 0.38 * n + field * impulse * (n * dt) ** 2
                separation.append(s)
            mx, my, mz = separation
            polarization = [m / volume for m in separation]
            ez = dz
            energy = -dx * mx - dy * my
            if mode == "vacuum":
                energy -= dz * mz
            else:
                ez -= 4 * pi * k * polarization[2]
                energy += volume * ez**2 / (8 * pi * k)
            images = [
                floor((c + sign * s / 2) / length)
                for sign in (1, -1)
                for c, s, length in zip(centre, separation, lengths)
            ]
            print(
                source,
                style,
                mode,
                n,
                energy - extra * mx,
                energy,
                ez / qe2f,
                polarization[2],
                *polarization,
                *separation,
                dx + extra,
                dy,
                ez,
                *images,
            )
