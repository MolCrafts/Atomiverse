# Fresh AM1 ion forces

Both molecules in [am1_charge.h](../am1_charge.h)
have 32 valence orbitals. Tetramethylammonium has charge +1 e and
32 electrons. 3-cyanopropanoate has charge -1 e and 38 electrons.
Coordinates are in angstrom. Use one thread for both OpenMP and BLAS.

```sh
atv_perf run --case 'semiempirical.am1-charge-*' --threads 1 --variant tetramethylammonium
atv_perf run --case 'semiempirical.am1-charge-*' --threads 1 --variant cyanopropanoate
```

For an independent single point, append each table as rows of atomic
number, symbol and Cartesian coordinates to this input for AmberTools 26.0
SQM 19. Change `qmcharge` to -1 for 3-cyanopropanoate.

```text
AM1 ion
 &qmmm
 qm_theory='AM1', qmcharge=1, maxcyc=0, verbosity=4, printcharges=1,
 scfconv=1.d-12, tight_p_conv=1, itrmax=1000,
 /
```

SQM prints a density threshold of 1e-12 and an energy threshold of
1e-12 kcal/mol. Both native calls use the same density threshold and
1e-12 / 23.061 eV for the energy. Each sample constructs a new method,
solves from the diagonal guess and publishes the energy, Mulliken charges
and analytic forces. Frame construction and method destruction are outside
the timer. The SQM sample includes process startup and file I/O.

The native Hamiltonian uses analytic Slater overlaps. Compare its energy,
charges and forces with OpenMOPAC 23.2.5 and compare CUDA to CPU at 1e-9
relative. SQM uses STO-6G overlaps and older conversion constants.
Use CPU AM1 with `sto6g=True` to check that convention separately.

## One-thread comparison

Best wall time in milliseconds across five alternating rounds on an AMD
EPYC 9655 with a GeForce RTX 5090, GCC 15.2 and CUDA 13.5, FP64.
The comparison client timed fresh native `calc_forces` calls in a warm
process and one `sqm -O` process per round. The short SQM timings include
startup, so these ratios describe complete calls.

| System | CPU | CUDA | SQM 19 |
| --- | ---: | ---: | ---: |
| Tetramethylammonium | 1.903 | 3.557 | 81.467 |
| 3-cyanopropanoate | 2.182 | 4.293 | 59.396 |

Before storage reuse and accelerated purification, the corresponding
CUDA calls took 6.164 ms and 6.899 ms under the same protocol. Both
backends beat SQM 19. A twofold speedup over CPU would require CUDA
times of at most 0.951 ms and 1.091 ms respectively.

## Where the CUDA time goes

A thread can reuse one released restricted ion's allocations, library
handles and captured graphs in the same CUDA context. The new method
checks the atomic numbers and box. It starts with a diagonal density,
empty Pulay history and no saved orbital basis.

One block applies scale-and-fold SP2 in shared memory using Gershgorin
spectral bounds. Near convergence, one diagonalization supplies a basis
for occupied-virtual refinement. If the projector checks fail or the
occupied and virtual blocks are too close, the device selects the batched
eigensolver. Force response uses eigenpairs of the final Fock matrix.

| System | Setup (ms) | SCF (ms) | Iterations | Force response and contraction (ms) |
| --- | ---: | ---: | ---: | ---: |
| Tetramethylammonium | 0.031 | 2.499 | 23 | 0.832 |
| 3-cyanopropanoate | 0.030 | 3.087 | 27 | 0.817 |

Setup is the best of five separate measurements of construction, SCF
controls and `build(frame)` with reusable storage. The complete calls
above include setup. Nsight Systems measured the SCF interval from the
first projector kernel through the final convergence decision and the
force interval from the next kernel through the pair force kernel.
These intervals come from separate profiled calls and exclude transfer
of the results to the host.

Kernels ran for 3.127 ms of a 3.644 ms device span on tetramethylammonium
and 3.674 ms of 4.213 ms on 3-cyanopropanoate. The projector kernel alone
took 1.418 ms and 1.863 ms respectively, exceeding both budgets.
Pair forces took 0.341 ms and 0.311 ms. Tridiagonal reduction across the
two eigensolves took 0.211 ms on each molecule.
