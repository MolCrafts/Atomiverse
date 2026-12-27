"""Time alternating public MD runs on the same binary Mie liquid.

Run with OMP_NUM_THREADS=1, a single MPI rank and both Python modules
available. The temporary LAMMPS data file is written before timing.
"""

from atomiverse.potentials.pair import MieCut

from benchmarks.compare.binary_liquid import CUTOFF, compare

PARAMS = [[1.0, 1.0, 13.5, 5.25], [0.8, 0.95, 10.2, 6.3]]

if __name__ == "__main__":
    coeffs = "\n".join(
        f"pair_coeff {i} {i} {eps} {sigma} {n} {m}"
        for i, (eps, sigma, n, m) in enumerate(PARAMS, 1)
    )
    compare(
        MieCut({(i, i): row for i, row in enumerate(PARAMS)}, CUTOFF, shift=True),
        f"pair_style mie/cut {CUTOFF}\npair_modify mix geometric shift yes tail no\n{coeffs}",
        __doc__,
    )
