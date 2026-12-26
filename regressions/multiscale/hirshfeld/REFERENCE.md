# Gaussian stockholder charges

## Acceptance protocol

Use half-open Cartesian grids of spacing 0.5, 0.25 and 0.125 bohr with
8 bohr padding on each side of the atom bounds. Repeat the finest grid with
10 bohr padding. Require final refinement and padding changes at most 1e-10 e
per atom for analytic cases. Require absolute errors at most 1e-9 e for
analytic charges, integrated electron counts and charge sums against both
the sampled density and integer total charge, and 1e-10 e for neutral zeros.
For the external case independently refine PySCF and Cartesian grids to
changes at most 1e-10 e, then compare charges within 1e-8 e absolute.
Refine further if necessary. For inverse permutations and future FP64
backend comparisons require relative population errors at most 1e-9
(absolute 1e-12 electrons at zero). Never rescale the resulting populations.

## Analytic reference

F. L. Hirshfeld, Theoretica Chimica Acta **44**, 129–138 (1977),
[doi:10.1007/BF00549096](https://doi.org/10.1007/BF00549096).
For a supplied spin-summed density, the stockholder population is
$N_A=\int\rho f_A/(\sum_B f_B)\,d^3r$ and $q_A=Z_A-N_A$.
The weights sum to one at each point, so the total charge is the nuclear
charge minus the integral of the supplied density.

Use bohr and electrons throughout. Set
$g_b(r)=(b/\pi)^{3/2}\exp(-b|r|^2)$ and $f_A=Z_A g_{b_A}(r-R_A)$
with H and He exponents 1 and 2 respectively. Place the first atom at
the origin and the second, if present, at $2e_x$. For H, He and H₂
take the density to be the sum of the corresponding neutral Gaussians.
Each population then integrates to its nuclear charge.

For H–He supply the synthetic density
$\rho_N=N(1+x^2)[g_1(r)+2g_2(r-2e_x)]/12$ for $N=2,3,4$.
The Gaussian second moment gives
$\int (1+x^2)g_b(r-R)\,d^3r=1+R_x^2+1/(2b)$.
After cancelling the reference sum the two moments including nuclear
weights are 3/2 and 21/2. Thus the populations are $(N/8,7N/8)$.
These fixtures test the partition independently of SCF.

## External reference

Run `python -B tools/pyscf_oracle/pin_hirshfeld.py` from the source root.
The script calls PySCF's `scf/hirshfeld.py::hirshfeld_charges` directly.
For H–He use one normalized s primitive per center with orbital exponent
$b_A/2$. The script checks the squared AO values against the Gaussians and
the `scf/hf.py::init_guess_by_atom` matrix against diag(1,2).
The single available s function fixes the shape of each atomic HF density.
More general atomic HF references need not be Gaussian.

Take the positive definite matrix with diagonal (1.2,1.8) and both
off-diagonals 0.25 and multiply by $3/\mathrm{Tr}(PS)$ using PySCF's AO
overlap. Sample $P_{11}g_1+P_{22}g_2+2P_{12}\sqrt{g_1g_2}$ at the
same centers as above. PySCF uses atom-centered quadrature and masks
reference sums at or below 1e-20. Its default pruned grids failed the
refinement criterion. These output lines use unpruned grids with AO
cutoff 1e-30 and the indicated levels.

```text
PySCF 2.15.1 analytic H, He, H2: 0 0 (0, 0)
PySCF 2.15.1 analytic N=2: 0.75 0.25
PySCF 2.15.1 analytic N=3: 0.625 -0.625
PySCF 2.15.1 analytic N=4: 0.5 -1.5
PySCF 2.15.1 atom 0 electrons 1
PySCF 2.15.1 atom 1 electrons 2.0000000000000004
PySCF 2.15.1 P 1.1536038703855569 0.24033413966365771 0.24033413966365771 1.7304058055783356
PySCF 2.15.1 level=3 points=30200 -0.16390045153265564 0.16390045791273034
PySCF 2.15.1 level=5 points=82600 -0.16390044080608734 0.16390044196274411
PySCF 2.15.1 level=7 points=175320 -0.16390044197946607 0.16390044193610454
PySCF 2.15.1 level=9 points=581600 -0.16390044195420139 0.16390044195421116
```

## Public replay

Build `check.cpp` as a C++20 executable linked to the HF-enabled
`atomiverse` target and run with eight OpenMP threads. The client supplies
the density on the half-open grid and calls `ATV::cpu::hirshfeld_charge`.
The implementation reuses the transverse log densities along each z row,
subtracts the largest log density before exponentiation and accumulates
thread-local populations in FP64. The common exponential factor cancels
from the fraction, so no low-density cutoff is needed. Work is linear in
points times atoms and scratch space is linear in threads times atoms.

Maximum absolute change in either charge (e) from the CPU replay follows.
The overlap case required one further refinement to 0.0625 bohr. The last
column compares 8 and 10 bohr padding at each case's finest spacing.

| Case | 0.5 to 0.25 | 0.25 to 0.125 | 0.125 to 0.0625 | Padding |
| --- | ---: | ---: | ---: | ---: |
| H | 6.66e-15 | 9.1e-14 | — | 1.93e-14 |
| He | 3.21e-08 | 8.99e-14 | — | 5.91e-14 |
| H2 | 4.22e-15 | 1.04e-13 | — | 2.54e-14 |
| HHe+ | 1.05e-08 | 6.93e-14 | — | 8.44e-15 |
| HHe | 1.57e-08 | 5.68e-14 | — | 5.77e-15 |
| HHe- | 2.1e-08 | 1.39e-13 | — | 1.69e-14 |
| PySCF | 0.000213 | 1.19e-07 | 7.13e-13 | 1.59e-13 |

All seven cases passed the charge, electron-count and conservation checks.
Reversing the two-atom Frames preserved the mapped populations. The final
overlap charges were −0.1639004419528856 and 0.1639004419546335 e.

For a negative control, compile a separate copy of the implementation with
`denominator += w;` replaced by
`if (&w == weights.data()) denominator += w;`. This omits the second atom
only from the denominator. Link this copy into the unchanged client.
The mutant exited 1 with both `PySCF charge mismatch` and
`PySCF conservation failure`. The unmodified implementation exited 0.

## Device replay

With CUDA and HF enabled, the same client compares every grid and permutation
against the CPU populations and applies the checks above to the charges from
`ATV::cuda::hirshfeld_charge`. All three storage modes use FP64 here.

Each block processes up to 128 consecutive points against a shared
tile of 32 atoms. Each point has a local peak $m$ and shifted sum
$s=\sum_A \exp(\log f_A-m)$ within that tile. A CUB reduction combines
tiles at the larger peak $M=\max(m_1,m_2)$ by adding
$s_1\exp(m_1-M)+s_2\exp(m_2-M)$. This represents the same denominator
because the common factor $\exp(M)$ cancels in the stockholder ratio.
Zero-density samples contribute nothing. A second pass recomputes each
shifted exponential, multiplies by $\rho\Delta V/s$ and reduces point
tiles per atom before accumulating batches and converting the charges.

For $P$ points and $A$ atoms this takes $O(PA)$ work. Scratch holds up to
$B=65536$ points, $B\lceil A/32\rceil$ peak/sum pairs for multiple tiles
and $A\lceil B/128\rceil$ population partials, plus per-atom totals.
For the CUDA negative control, include only `j == 0` in the tile sum
while leaving the population pass unchanged. Require the same charge
and conservation failures as for the CPU control.
