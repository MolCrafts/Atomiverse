"""Exact listed and ordinary LJ terms on a neutral five-site chain."""

from decimal import Decimal
from fractions import Fraction as Q
from itertools import combinations

from analytic import force, potential, switched

types = (0, 1, 0, 1, 1)
# (epsilon, cutoff), sigma = 1 throughout
rows = {(0, 0): (64, 3), (1, 1): (128, 3), (0, 1): (256, 5)}
for weights in ((1, 1, 1), (Q(1, 4), Q(1, 2), Q(3, 4)), (0, 0, 0)):
    energy = virial = Q(0)
    fx = [Q(0)] * len(types)
    for i, j in combinations(range(len(types)), 2):
        eps, cutoff = rows[tuple(sorted((types[i], types[j])))]
        tier = j - i
        r = tier * Q(9, 8)
        if r >= cutoff:
            continue
        if tier <= 3:
            eps *= weights[tier - 1]
            u, f = potential(r), force(r)
        else:
            u, f = switched(r, Q(cutoff))
        energy += eps * u
        fx[i] -= eps * f
        fx[j] += eps * f
        virial += r * eps * f
    values = [energy, *(v for x in fx for v in (x, 0, 0)), virial, 0, 0, 0, 0, 0]
    print(*map(float, weights), *(Decimal(x.numerator) / x.denominator for x in values))
