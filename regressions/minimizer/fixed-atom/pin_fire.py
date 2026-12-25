"""Closed-form projected FIRE checkpoints for the fixed-atom public replay."""

import platform
from fractions import Fraction as Q
from math import sqrt

h = Q(1, 2)
q = Q(2)
v1 = -h * q
q1 = q + h * v1
q2 = q1 + h * (v1 - h * q1)
# Free endpoints move symmetrically. Their relative acceleration is -2q.
free1 = q - 2 * h**2 * q
free2 = free1 - 2 * h**2 * (q + free1)

# K=(1/2,1), both left endpoints fixed. Only the final root is irrational.
v = (v1, 2 * v1)
g = (-q1, -2 * (q + h * v[1]))
ratio2 = sum(x**2 for x in v) / sum(x**2 for x in g)
mixed = [
    q + h * u + h * (u / 2 + sqrt(ratio2) * f / 2 + h * f)
    for u, f in zip(v, g, strict=True)
]

print("Python", platform.python_version(), "projected FIRE v1")
print("anchor", q1, q2, "fixed", q, "free", free1, free2)
print("unequal K", ratio2, *mixed)
