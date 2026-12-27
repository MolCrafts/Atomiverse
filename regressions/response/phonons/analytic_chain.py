"""Closed-form LJ chain wavenumbers. See REFERENCE.md for the derivation."""

import json
import math
import sys

d = 64.0
sigma = d / 1.2
s = (sigma / d) ** 6
longitudinal = 24 * (26 * s**2 - 7 * s) / d**2
transverse = 24 * (s - 2 * s**2) / d**2
conversion = math.sqrt(1.6021766208e-19 * 1e20 * 6.022140857e23 * 1e3) / (
    2 * math.pi * 299792458 * 100
)

spring = (longitudinal, transverse, transverse)
for masses in ([12.011], [12.011, 28.085]):
    for q in (0, 1 / 8, 1 / 4, 1 / 2):
        if len(masses) == 1:
            roots = {"acoustic": 2 * (1 - math.cos(2 * math.pi * q)) / masses[0]}
        else:
            a, b = masses
            half_trace = 1 / a + 1 / b
            determinant = 4 * math.sin(math.pi * q) ** 2 / (a * b)
            optical = half_trace + math.sqrt(half_trace**2 - determinant)
            roots = {"acoustic": determinant / optical, "optical": optical}
        modes = sorted(
            (conversion * math.sqrt(k * root), axis, branch)
            for axis, k in zip("xyz", spring)
            for branch, root in roots.items()
        )
        print(
            json.dumps(
                dict(
                    python=sys.version.split()[0],
                    masses_amu=masses,
                    spacing_A=d,
                    epsilon_eV=1,
                    sigma_A=sigma,
                    cutoff_A=1.5 * d,
                    onsite_diagonal_eV_A2=[2 * k for k in spring],
                    neighbor_diagonal_eV_A2=[-k for k in spring],
                    qfrac=[q, 0, 0],
                    modes_cm_axis_branch=modes,
                )
            )
        )
