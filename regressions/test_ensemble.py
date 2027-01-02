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


@cases(
    "row",
    [catalog.ConfigTemperatureEquilibrium(), catalog.ConfigTemperatureEquilibrium(lj=True)],
)
def test_configurational_and_kinetic_temperatures_agree(row, check):
    """Each independent replica contributes one block of paired samples."""
    replicas = 16
    blocks = []
    max_momentum = 0.0
    shell_counts = []
    for seed in range(37, 37 + replicas):
        samples = []
        for frame, observer in row.samples(seed):
            atoms = frame["atoms"]
            kinetic = 2 * _kinetic_energy(frame) / (3 * len(atoms["mass"]) - 3)
            samples.append((observer.force_sq, observer.laplacian, observer.temperature, kinetic))
            max_momentum = max(max_momentum, *(abs(np.sum(atoms["v" + c])) for c in "xyz"))
        blocks.append(np.mean(samples, axis=0))
        if row.lj:
            # One independent endpoint per replica estimates g(R) in a thin shell.
            xyz = np.column_stack([atoms[c] for c in "xyz"])
            i, j = np.triu_indices(len(xyz), 1)
            box = row.side / np.cbrt(row.density)
            dr = xyz[i] - xyz[j]
            distances = np.linalg.norm(dr - box * np.rint(dr / box), axis=1)
            shell_counts.append(np.count_nonzero(abs(distances - row.cutoff) < 0.05))
    check("total_momentum", max_momentum, 1e-8, "lj")
    force_sq, trace, instant, kinetic = np.transpose(blocks)
    # Delete a whole replica from both temperatures to preserve their covariance.
    ratio = force_sq.sum() / trace.sum()
    deleted = (force_sq.sum() - force_sq) / (trace.sum() - trace) - (kinetic.sum() - kinetic) / (replicas - 1)
    jackknife = np.sqrt((replicas - 1) * np.var(deleted))
    cutoff_error = 0.0
    comparisons = [("kinetic", kinetic.mean() - 1, kinetic.std(ddof=1) / np.sqrt(replicas))]
    if row.lj:
        # The missing distributional trace per particle is -4 pi rho R^2 g(R) U'(R).
        # Allow twice the ideal shell density and check this envelope on the replicas.
        r = row.cutoff
        shell = 4 * np.pi / 3 * ((r + 0.05) ** 3 - (r - 0.05) ** 3)
        g = 2 * np.array(shell_counts) / (row.side**3 * row.density * shell)
        check("cutoff_shell_density", g.mean() + 5 * g.std(ddof=1) / np.sqrt(replicas), 2, "1")
        slope = 24 * (r**-7 - 2 * r**-13)
        cutoff_error = 4 * np.pi * row.density * r**2 * 2 * slope / (trace.mean() / row.side**3)
        check("cutoff_error", cutoff_error, 0.01, "lj")
    else:
        paired = instant - kinetic
        comparisons.append(("instantaneous", paired.mean(), paired.std(ddof=1) / np.sqrt(replicas)))
    comparisons.append(("ratio", ratio - kinetic.mean(), jackknife))
    for name, delta, error in comparisons:
        assert error > 0
        check(f"{name}_statistical_error", error, 0.01, "lj")
        check(name, abs(delta), 5 * error + (cutoff_error if name == "ratio" else 0), "lj")
