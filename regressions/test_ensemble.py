"""A sampler draws the distribution of its ensemble, which is known exactly.

Every row compares the mean and, where it is known, the variance of one
observable. All in reduced units with k_B = 1 and T = 1 unless the row says otherwise.
"""

import catalog
import numpy as np
from catalog import cases
from ensemble.dynamics import _kinetic_energy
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


@cases("row", [catalog.ConfigTemperatureEquilibrium()])
def test_configurational_and_kinetic_temperatures_agree(row, check):
    """Each independent replica contributes one block of paired samples."""
    replicas = 16
    blocks = []
    max_momentum = 0.0
    for seed in range(37, 37 + replicas):
        samples = []
        for frame, observer in row.samples(seed):
            atoms = frame["atoms"]
            kinetic = 2 * _kinetic_energy(frame) / (3 * len(atoms["mass"]) - 3)
            samples.append((observer.force_sq, observer.laplacian, observer.temperature, kinetic))
            max_momentum = max(max_momentum, *(abs(np.sum(atoms["v" + c])) for c in "xyz"))
        blocks.append(np.mean(samples, axis=0))
    check("total_momentum", max_momentum, 1e-8, "lj")
    force_sq, trace, instant, kinetic = np.transpose(blocks)
    # Delete a whole replica from both temperatures to preserve their covariance.
    ratio = force_sq.sum() / trace.sum()
    deleted = (force_sq.sum() - force_sq) / (trace.sum() - trace) - (kinetic.sum() - kinetic) / (replicas - 1)
    jackknife = np.sqrt((replicas - 1) * np.var(deleted))
    paired = instant - kinetic
    for name, delta, error in (
        ("ratio", ratio - kinetic.mean(), jackknife),
        ("instantaneous", paired.mean(), paired.std(ddof=1) / np.sqrt(replicas)),
        ("kinetic", kinetic.mean() - 1, kinetic.std(ddof=1) / np.sqrt(replicas)),
    ):
        assert error > 0
        check(f"{name}_statistical_error", error, 0.01, "lj")
        check(name, abs(delta), 5 * error, "lj")
