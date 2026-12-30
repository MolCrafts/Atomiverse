"""A sampler draws the distribution of its ensemble, which is known exactly.

Every row compares the mean and, where it is known, the variance of one
observable. All in reduced units with k_B = 1 and T = 1 unless the row says otherwise.
"""

import numpy as np
from catalog import cases
from ensemble.rows import ROWS

BLOCKS = 40


@cases("row", ROWS)
def test_sampler_draws_its_ensemble(row, check):
    source = row.samples()
    blocks = np.array([[next(source) for _ in range(row.length)] for _ in range(BLOCKS)], dtype=float)
    for what, values, exact in (
        ("mean", blocks.mean(axis=1), row.mean),
        ("variance", ((blocks - row.mean) ** 2).mean(axis=1), row.variance),
    ):
        if exact is None:
            continue
        error = values.std(ddof=1) / np.sqrt(BLOCKS)
        check(f"{what}_statistical_error", error, 0.05 * exact, "1")  # else too few samples to tell
        check(what, abs(values.mean() - exact), 4 * error, "1")
