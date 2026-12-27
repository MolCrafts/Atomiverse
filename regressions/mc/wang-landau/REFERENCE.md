# Three-site Wang–Landau reference

Run `python3 -B pin.py > pin.jsonl` with Python 3.12 from this directory.
The pin enumerates six assignments of three distinguishable tags to the
listed sites in a 10 Å cube with zero images. In metal units the uniform
field gives $U=-\sum_i q_i E\cdot r_i=x_1$ eV. Two assignments have 1 eV
and four have 2 eV. The normalized density of states is (1/3, 2/3).

Each of the three transpositions is its own inverse. Counting them from
each assignment gives proposal rows (1/3, 2/3). For log density S, microscopic
weight exp(−S) gives log acceptance capped at zero of
$S_i-S_j+\log(q_{ji}/q_{ij})$, with zero correction here. At a gap of
ln 2 the accepted transition rows are (2/3, 1/3) and (1/3, 2/3).
Thus energy occupancy is uniform even though the DOS ratio is two.

Following [Wang and Landau (2001)](https://doi.org/10.1103/PhysRevLett.86.2050),
add γ = ln f to the occupied bin after each attempt, including a rollback.
Halve γ and reset counts at flatness. The policy costs O(1) per trial
plus O(B) per scheduled scan for B bins, with O(B) storage.

## Gates fixed before sampling

Run `OMP_NUM_THREADS=1 python replay.py` with the installed package.
Check integer counts, images and permutations exactly, energy (eV) and
log updates to absolute 1e-12. Use [0.5, 2.5) eV with two bins, plus
[1, 3) for exact lower and internal edges and [0, 2) for upper exclusion.
The negative control credits an excluded trial to the proposed bin and
must fail the histogram check.

* Seeds 1 through 64 start with γ = 1. Check every 100 trials at flatness
  0.8 down to 2⁻¹⁶. Every chain must finish within 200000 trials. At least
  48 estimates must have absolute gap error ≤ 0.05. The one-sided binomial
  tail from 48 through 64 at p = 1/2 is below 0.001.
* Start independent chains high with γ = ln 2 and no check in two trials.
  Conditional on reaching low first, S = (ln 2, 0), so the next trial
  reaches high with probability 2/3. Bootstrap records no visit.
* Separately condition on visits high, high, low, still without refinement.
  Now S = (ln 2, 2 ln 2), so the fourth trial reaches high with probability
  1/3. Use the first 10000 qualifying chains per test from seeds 1000
  and 1000000 respectively, in ascending order. In each case require
  absolute frequency error ≤ sqrt(log(2000)/20000) by the two-sided
  Hoeffding bound (failure probability 0.001 per check).
