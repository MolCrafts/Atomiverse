"""LJ input states shared by the two programs."""

import json
from pathlib import Path

CASES = json.loads(Path(__file__).with_name("cases.json").read_text())


def state(case):
    x, scale, trimer, rigid = CASES[case]
    atoms = [
        (1, x, 4.0, 5.0, 0.25, 0.14, 0.16),
        (
            2,
            x + 0.8 * scale,
            4 + 0.36 * scale,
            5 + 0.48 * scale,
            0.28 if scale == 1 else 0.38,
            0.10,
            0.14,
        ),
        (1, x + 1.4, 5.6, 6.2, -0.11, 0.16, -0.13),
    ]
    if trimer:
        atoms.append(
            (
                2,
                x - 0.8,
                4.36,
                5.48,
                0.28 if rigid else 0.22,
                0.18 if rigid else 0.10,
                0.18 if rigid else 0.14,
            )
        )
    return atoms
