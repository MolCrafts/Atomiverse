"""Independent finite-N NPT moments for the shifted LJ vapor (kB = 1)."""

import json
import math
import platform

N = 125
SIGMA = 3.4
EPSILON = 120.0
T = 180.0
P = 0.0297 * EPSILON / SIGMA**3
RC = 2.5 * SIGMA


def second_virial(panels):
    """Composite Simpson integral of the shifted Mayer function times -2πr²."""
    h = RC / panels
    c = (SIGMA / RC) ** 6
    shift = 4 * EPSILON * (c * c - c)

    def integrand(r):
        z = (SIGMA / r) ** 6
        return math.expm1(-(4 * EPSILON * (z * z - z) - shift) / T) * r * r

    # Both endpoints vanish, by the r² factor and the cutoff shift.
    total = math.fsum((4 if i % 2 else 2) * integrand(i * h) for i in range(1, panels))
    return -2 * math.pi * h / 3 * total


if __name__ == "__main__":
    panels = 200_000
    b = second_virial(panels)
    difference = abs(b - second_virial(2 * panels))
    if difference > 1e-12 * abs(b):
        raise ArithmeticError("second virial quadrature did not converge")
    a = T / P
    mean = (N + 1) * a + N * b
    pin = dict(
        reference="Frenkel & Smit 2e section 5.4, McQuarrie 12-30",
        python=platform.python_version(),
        units="lj",
        N=N,
        sigma=SIGMA,
        epsilon=EPSILON,
        T=T,
        P=P,
        rc=RC,
        panels=panels,
        B2=b,
        B2_reduced=b / SIGMA**3,
        quadrature_difference=difference,
        signature=a,
        mean=mean,
        competing_mean=N * a + N * b,
        width=math.sqrt(N + 1) * a,
        initial_volume=0.88 * mean,
        dv_max=mean / math.sqrt(N),
    )
    print(json.dumps(pin, allow_nan=False))
