"""Exact Hermite endpoint interpolation for a unit 12-6 LJ dimer."""

from decimal import Decimal, getcontext
from fractions import Fraction as Q

getcontext().prec = 25
inner = Q(2)
h = Q(1, 16)
direction = [Q(1, 3), Q(2, 3), Q(-2, 3)]


def potential(r):
    return 4 * (r**-12 - r**-6)


def force(r):
    return 48 * r**-13 - 24 * r**-7


for cross, cutoff in enumerate((Q(3), Q(9, 2))):
    width = cutoff - inner
    slope = -624 * cutoff**-14 + 168 * cutoff**-8
    # Hermite basis for unit value and unit slope at the right endpoint.
    # Each tuple holds a power of t and its signed force coefficient.
    terms = [(2, -3 * force(cutoff) + width * slope),
             (3, 2 * force(cutoff) - width * slope)]
    for r in (inner - h, inner, inner + h, Q(5, 2), cutoff - h, cutoff, cutoff + h):
        t = max(Q(0), (r - inner) / width)
        energy = radial = Q(0)
        if r < cutoff:
            radial = force(r) + sum(c * t**n for n, c in terms)
            energy = potential(r) - potential(cutoff) + width * sum(
                c * (1 - t**(n + 1)) / (n + 1) for n, c in terms
            )
        f = [radial * x for x in direction]
        virial = [r * direction[i] * f[j] for i, j in
                  ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
        values = [energy, *(-x for x in f), *f, *virial]
        print(float(cutoff), float(r), cross,
              *(Decimal(x.numerator) / x.denominator for x in values))
