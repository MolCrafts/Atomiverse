"""Starting frames and units shared by ensemble samplers."""

import numpy as np
from systems import System

KB = 8.617333262e-5  # [eV/K]


def _gas(n, length):
    rng = np.random.default_rng(17)
    return System(np.full(n, 18), rng.uniform(0, length, (n, 3)), np.eye(3) * length, "lj", types=np.ones(n)).frame()


def _pair_on_a_spring():
    """U = r^2 between two atoms."""
    return System(
        np.array([18, 18]),
        np.array([[9.0, 9, 9], [9.5, 9, 9]]),
        np.eye(3) * 20,
        "lj",
        topology={"bonds": np.array([[0, 1]])},
    ).frame()
