"""Generate the two Hill activity-expansion pins in REFERENCE.md (lj units)."""

import json
import math
import platform

SIGMA = 3.4
EPSILON = 120.0
TEMPERATURE = 180.0
MASS = 39.948
CUTOFF_STAR = 2.5
VOLUME_STAR = 12**3
PANELS = 200_000


def second_virial(panels):
    """Composite Simpson integral of the energy-shifted Mayer function."""
    step = CUTOFF_STAR / panels
    shift = 4 * (CUTOFF_STAR**-12 - CUTOFF_STAR**-6)
    # Both endpoints vanish after multiplication by x² (f(0) = -1).
    total = 0.0
    for i in range(1, panels):
        x = i * step
        inv6 = x**-6
        energy_star = 4 * (inv6 * inv6 - inv6) - shift
        mayer = math.expm1(-energy_star * EPSILON / TEMPERATURE)
        total += (4 if i % 2 else 2) * mayer * x * x
    return -2 * math.pi * step * total / 3


if __name__ == "__main__":
    b2 = second_virial(PANELS)
    refined = second_virial(2 * PANELS)
    if not math.isclose(b2, refined, rel_tol=1e-12):
        raise ArithmeticError(f"B2* quadrature disagrees: {b2} vs {refined}")
    wavelength = 1 / math.sqrt(2 * math.pi * MASS * TEMPERATURE)
    for activity in (0.010, 0.030):
        pin = {
            "python": platform.python_version(),
            "potential": "energy-shifted LJ 12-6",
            "cutoff_star": CUTOFF_STAR,
            "temperature_star": TEMPERATURE / EPSILON,
            "simpson_panels": PANELS,
            "B2_star": b2,
            "B2_star_double_panels": refined,
            "z_star": activity,
            "lambda": wavelength,
            "mu": TEMPERATURE * math.log(activity / SIGMA**3 * wavelength**3),
            "prediction": VOLUME_STAR * (activity - 2 * b2 * activity**2),
            "allowance": 7.5 * b2**2 * activity**3 * VOLUME_STAR,
        }
        print(json.dumps(pin, allow_nan=False))
