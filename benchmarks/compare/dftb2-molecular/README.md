# Molecular SCC-DFTB2

Use one CPU thread for the solver and BLAS. The case is a cluster of 64
formamide molecules (384 atoms, 960 orbitals), with alternating molecular
orientations. All three runs use the same coordinates, ordered mio-1-1
tables, neutral singlet at 0 K and 1e-11 e charge tolerance. See the
[mio citations](../../perf/semiempirical/MIO.md).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/compare/dftb2-molecular/run.py --size 384 --device cpu
python benchmarks/compare/dftb2-molecular/run.py --size 384 --device cuda
python benchmarks/compare/dftb2-molecular/run.py --size 384 --device dftbplus > dftb_in.hsd
```

Set `MIO` to the directory of SKF files for the third command. That command
writes the input deck. Run DFTB+ 26.1 separately in a clean directory, with
no saved charges. Compare the Mermin energy, forces and gross atomic charges
in `results.tag` with the Frame energy, forces and method charges. Coordinates
are supplied in Bohr to avoid the historical GenFormat conversion.

After one warm-up, alternate CPU, CUDA and DFTB+ 26.1 on the same machine.
Time the Python evaluator registration and run through retrieval, including
the device transfers. Time DFTB+ from process start through exit with force
evaluation and result writing enabled. Its own timer attributed 99% of
calculation time to SCC. Wall times in seconds were

| Method | First | Second |
| --- | ---: | ---: |
| CPU, AMD EPYC 9655 | 2.1953 | 2.1129 |
| CUDA FP64, NVIDIA GeForce RTX 5090 | 0.8416 | 0.8416 |
| DFTB+ 26.1, AMD EPYC 9655 | 4.2859 | 4.2290 |

Both Atomiverse runs converged in 22 iterations. The largest relative force
difference between backends was 9.07e-11. The CPU differences from DFTB+
26.1 were below 1e-6 eV, 1e-5 eV per angstrom and 1e-7 e.
