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

Milliseconds per call on an AMD EPYC 9655 with a GeForce RTX 5090,
GCC 15.2 and CUDA 13.5, FP64. The native columns are the median of 15
samples of the commands above. Each CUDA sample takes the storage that
the method of the sample before it released. The SQM column is the best
of five `sqm -O` processes on the same machine, in a separate run.

| System | CPU | CUDA | SQM 19 |
| --- | ---: | ---: | ---: |
| Tetramethylammonium | 1.113 | 0.757 | 81.467 |
| 3-cyanopropanoate | 1.294 | 0.857 | 59.396 |

## Where the CUDA time goes

Kernel times in microseconds from one profiled call of each ion, with
Nsight Systems and tracing of the graph nodes. The profiled calls took
839 and 978 microseconds. The rest is launches, copies and waits.

| Kernel | Tetramethylammonium | 3-cyanopropanoate |
| --- | ---: | ---: |
| SCF, all iterations | 363 | 487 |
| Orbital response | 51 | 20 |
| Pair forces | 77 | 76 |
| Start orbitals in single precision | 46 | 46 |
| One-electron and two-electron integrals | 36 | 36 |
