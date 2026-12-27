"""MetalWalls JOSS 5, 2373 (2020), equation 6, fixed group totals in e and volts."""

import json
from fractions import Fraction as F

cases = {
    "plate": [(F(2, 5), F(1, 2)), (-F(2, 5), -F(1, 2))],
    "reversed": [(F(2, 5), -F(1, 2)), (-F(2, 5), F(1, 2))],
    "neutral_shift_2V": [(F(2, 5), F(5, 2)), (-F(2, 5), F(3, 2))],
    "mixed": [(F(1, 4), F(3, 4)), (-F(1, 2), -F(1, 4))],
    "mixed_shift_2V": [(F(1, 4), F(11, 4)), (-F(1, 2), F(7, 4))],
    "unlisted": [],
    "three_groups_types_7_2_11": [
        (F(1, 4), F(3, 4)),
        (-F(1, 2), -F(1, 4)),
        (F(1, 8), F(2)),
    ],
}
for name, terms in cases.items():
    work = -sum((q * v for q, v in terms), F(0))
    print(json.dumps({"name": name, "work_eV": float(work)}))
