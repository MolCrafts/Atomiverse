"""Closed-form isolated neutral pair and MetalWalls predictor constants."""

import json
import math
import platform

k, eta, r = 14.399645478487882, 1.0, 4.0
q = 1 / (2 * k * (eta * math.sqrt(2 / math.pi) - math.erf(eta * r / math.sqrt(2)) / r))
print(json.dumps({
    "oracle": "Gaussian neutral pair, metal",
    "python": platform.python_version(),
    "k": k,
    "eta": eta,
    "r": r,
    "psi": [0, 1],
    "charge_e": [-q, q],
    "source": "MetalWalls c8ad175d electrode_charge.F90:572-577",
    "newest_first": [22 / 7, -55 / 14, 55 / 21, -22 / 21, 5 / 21, -1 / 42],
}))
