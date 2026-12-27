"""Sugita & Okamoto (1999), DOI 10.1016/S0009-2614(99)01123-9. SI constants are exact."""

import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 50
kb = Decimal("1.380649e-23") / Decimal("1.602176634e-19")
temperatures = [200, 600, 1800, 5400]
spring, r0 = 5, 4


def weight(t):
    variance = float(kb * t / spring)
    return variance / (r0**2 + variance)


def acceptance(cold, hot):
    # Beta tails for Gamma shape pairs (1/2 or 3/2), t = sin²(theta).
    angle = math.atan(math.sqrt(cold / hot))
    base = 2 * angle / math.pi
    shift = math.sin(2 * angle) / math.pi
    a, b = weight(cold), weight(hot)
    return 2 * (base + (a - b) * shift - a * b * math.sin(4 * angle) / (2 * math.pi))


def quadrature(cold, hot, n):
    # Fold ±x about r0. Detailed balance gives twice P(U_cold > U_hot).
    # Trapezoidal integration assigns half weight to diagonal cells.
    h = 9 * math.sqrt(float(kb * hot / spring)) / n
    hot_sum = cold_sum = total = 0.0
    for i in range(n + 1):
        x2 = (i * h) ** 2
        radial = (r0**2 + x2) * (0.5 if i in (0, n) else 1)
        a = radial * math.exp(-spring * x2 / (2 * float(kb * cold)))
        b = radial * math.exp(-spring * x2 / (2 * float(kb * hot)))
        total += a * (2 * hot_sum + b)
        cold_sum += a
        hot_sum += b
    return total / (cold_sum * hot_sum)


# For x < -r0, (r0+x)^2 <= x^2. Use Mills' bound on the Gaussian tail.
z = r0 / math.sqrt(float(kb * temperatures[-1] / spring))
tail = (z + 1 / z) * math.exp(-(z**2) / 2) / (math.sqrt(2 * math.pi) * (z**2 + 1))
edges = []
for low, high in zip(temperatures, temperatures[1:]):
    exact = acceptance(low, high)
    errors = [abs(quadrature(low, high, n) - exact) for n in (8192, 16384)]
    assert errors[1] < errors[0] / 3 and errors[1] < 1e-7
    edges.append(exact)

thermal = float(kb * temperatures[0])
w = weight(temperatures[0])
mean = thermal * (0.5 + w)
print(
    json.dumps(
        dict(
            source="10.1016/S0009-2614(99)01123-9",
            units="metal",
            kb=float(kb),
            temperatures=temperatures,
            k=spring,
            r0=r0,
            mass=39.948,
            box=30,
            dt=0.001,
            tau=0.1,
            steps=800,
            rounds=600,
            seed=7,
            tail_bound=tail,
            edges=edges,
            schedule=sum(edges) / 3,
            cold_mean=mean,
            cold_variance=thermal**2 * (0.75 + 3 * w) - mean**2,
            acceptance_se=4,
            energy_se=5,
            seeds=64,
            width_sigma=9,
            probability_atol=1e-12,
        )
    )
)
for ui, uj, draw in [
    ("0.1", "0", 0.99),
    ("0", "0", 0.4),
    ("0", "0.03", 0.2),
    ("0", "0.03", 0.5),
    ("0", "100", 0.0),
]:
    log_ratio = (1 / (kb * 200) - 1 / (kb * 600)) * (Decimal(ui) - Decimal(uj))
    p = float(min(Decimal(0), log_ratio).exp())
    print(
        json.dumps(
            dict(
                Ti=200,
                Tj=600,
                Ui=float(ui),
                Uj=float(uj),
                p=p,
                draw=draw,
                accept=draw < p,
            )
        )
    )
