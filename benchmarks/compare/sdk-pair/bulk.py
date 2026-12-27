"""Time alternating SDK 9-6 and LAMMPS SPICA runs on the binary liquid."""

from atomiverse.potentials.pair import SDK

from benchmarks.compare.binary_liquid import CUTOFF, compare

if __name__ == "__main__":
    coefficients = {(0, 0): [1, 1], (0, 1): [1.2, 0.95], (1, 1): [0.8, 0.95]}
    commands = [f"pair_style lj/spica {CUTOFF}", "pair_modify shift yes tail no"]
    for (i, j), (eps, sigma) in coefficients.items():
        commands.append(f"pair_coeff {i + 1} {j + 1} lj9_6 {eps} {sigma}")
    compare(
        SDK(coefficients, CUTOFF, shift=True),
        "\n".join(commands),
        __doc__,
        warmup=False,
    )
