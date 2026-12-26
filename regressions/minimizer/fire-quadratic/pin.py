"""Evaluate the fixed segments derived in REFERENCE.md, without a FIRE loop."""

import json
import math
import platform
import sys
from fractions import Fraction as Q
from pathlib import Path

deck = json.loads(Path(sys.argv[1]).read_text())
k, stiff = deck["K"]
q = Q(deck["q0"])
h = Q(deck["dt0"])
grown = h * Q(deck["f_inc"])
reset = grown * Q(deck["f_dec"])
alpha = Q(deck["alpha0"])
off, small, cap = map(Q, deck["caps"])
assert grown == Q(deck["dt_max"]) and deck["n_min"] == 1
assert off == 0 and 0 < small < 4 * k * h * h * q < cap < 4 * stiff * h * h * q


def segment(dt, position, speed):
    """Apply the two rows of the axial transfer matrix."""
    return ((1 - 4 * k * dt**2) * position + dt * speed, speed - 4 * k * dt * position)


a = segment(h, q, 0)
b = segment(h, *a)
c = segment(grown, *b)
d = segment(reset, c[0], 0)
assert a[0] > 0 and b[0] > 0 and c[0] < 0
# Both right atoms move left. Mirror partners cancel in the norm ratio.
s = q - cap
u = -4 * stiff * h * q
f, g = -4 * k * a[0], -4 * stiff * s
ratio = math.sqrt((a[1] ** 2 + u**2) / (f**2 + g**2))
weak_move = h * ((1 - alpha) * a[1] + alpha * ratio * f + h * f)
strong_move = h * ((1 - alpha) * u + alpha * ratio * g + h * g)
assert max(abs(weak_move), abs(strong_move)) < cap
print("Python", platform.python_version(), deck)
for label, points in [
    ("free", [(q,), (a[0],), (b[0],), (c[0],), (d[0],)]),
    ("small", [(q,), (q - small,)]),
    ("mixed", [(q, q), (a[0], s), (a[0] + weak_move, s + strong_move)]),
]:
    for step, offsets in enumerate(points):
        energy = sum(4 * K * x * x for K, x in zip(deck["K"], offsets))
        forces = [-4 * K * x for K, x in zip(deck["K"], offsets)]
        print(label, step, "q", *offsets, "E", energy, "Fx_right", *forces)

# Positive, shrinking collinear gradients clip the PR+ coefficient to zero.
ratio = 1 - 4 * k * Q(deck["cg_alpha"])
assert 0 < ratio < 1
for step in deck["cg_stops"]:
    previous = q * ratio ** (step - 1)
    offset = previous * ratio
    print(
        "Python",
        platform.python_version(),
        "CG",
        step,
        "ftol",
        float(2 * k * (previous + offset)),
        "q",
        float(offset),
        "E",
        float(4 * k * offset**2),
        "Fx_right",
        float(-4 * k * offset),
    )
