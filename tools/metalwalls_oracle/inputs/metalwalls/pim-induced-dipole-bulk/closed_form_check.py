"""Axial two-site Applequist solution and radial derivative, rotated into xyz."""

import math
import platform

K = 8.9875517923e9 * 1.602176634e-19 / 1e-10  # eV Å/e²
R = 3.0


def solve(a0, a1, thole_a, b):
    # q0=+1, q1=-1, hence both signed axial fields equal E.
    t = (thole_a * R) ** 3 / math.sqrt(a0 * a1) if a0 * a1 else 0
    e = math.exp(-t) if t else 0
    l3, l5 = 1 - e, 1 - (1 + t) * e
    dl3 = 3 * t * e / R
    dl5 = t * dl3

    def tt(n):
        if not b:
            return 1, 0
        x = b * R
        terms = [math.exp(-x) * x**k / math.factorial(k) for k in range(n + 1)]
        return 1 - math.fsum(terms), b * terms[-1]

    f3, df3 = tt(3)
    f5, df5 = tt(5)
    s3, s5 = l3 * f3, l5 * f5
    ds3, ds5 = dl3 * f3 + l3 * df3, dl5 * f5 + l5 * df5
    field = s3 / R**2
    coupling = (3 * s5 - s3) / R**3
    de = ds3 / R**2 - 2 * field / R
    dc = (3 * ds5 - ds3) / R**3 - 3 * coupling / R
    product = a0 * a1
    det = 1 - product * coupling**2
    m0 = a0 * field * (1 + coupling * a1) / det
    m1 = a1 * field * (1 + coupling * a0) / det
    # Differentiate the scalar susceptibility (m0+m1)/field by quotient rule.
    chi = (a0 + a1 + 2 * product * coupling) / det
    dchi = 2 * product * dc * (1 + coupling * chi) / det
    energy = -0.5 * K * chi * field**2
    force = -0.5 * K * field * (2 * chi * de + field * dchi)
    return m0, m1, energy, force, field, coupling


print(f"# Python {platform.python_version()} Applequist/Thole K={K} R={R} q=+1,-1")
print(
    "# case alpha0 alpha1 a b dx dy dz m0 m1 U F0x F0y F0z Wxx Wyy Wzz Wxy Wxz Wyz E C"
)
for name, a1, a, b in [
    ("bare", 1.5, 0, 0),
    ("thole", 1.5, 0.39, 0),
    ("rotated", 1.5, 0.39, 0),
    ("tt", 1.5, 0, 1.5),
    ("combined", 1.5, 0.39, 1.5),
    ("mixed", 0, 0.39, 1.5),
    ("inactive", 0, 0.39, 0),
]:
    a0 = 0 if name == "inactive" else 1
    delta = (3, 0, 0) if name in ("bare", "thole") else (1, -2, 2)
    m0, m1, energy, radial, field, coupling = solve(a0, a1, a, b)
    force = [radial * d / R for d in delta]
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    virial = [-delta[i] * force[j] for i, j in pairs]
    print(name, a0, a1, a, b, *delta, m0, m1, energy, *force, *virial, field, coupling)
