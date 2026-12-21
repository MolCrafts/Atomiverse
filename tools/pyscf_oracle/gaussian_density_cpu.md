# Frozen CPU Gaussian density oracle

Source algorithm: PySCF 2.15.1, `pyscf/scf/hf.py:879–892` and
`pyscf/scf/uhf.py:191–206`, `make_rdm1`, PySCF Developers, Apache-2.0.
The production transplant selects strictly positive occupations, packs
contiguous occupied columns, weights the left panel by f, and evaluates
`(Cocc*f) Cocc^T` with DGEMM directly into column-major output. The prefix
helper used by DensityBuilder also writes its complete output with DGEMM.
For larger spaces, cache-blocked transposed panels feed disjoint output
columns assigned with the PySCF `NPdgemm` / `NPomp_split` algorithm
(`pyscf/lib/np_helper/npdot.c:121–136`, `omp_reduce.c:25–41`, PySCF 2.15.1,
Apache-2.0); individual products use bounded 128-by-16 output tiles.
Implementation details and BLAS bindings stay private.

`pin_gaussian_density_cpu.py` independently calls the unmodified installed
PySCF functions on immutable raw coefficients and occupations. Its only mode
is frozen-input replay: no eigensolve, SCF, renormalization, retries or native
outputs. Both installed PySCF source hashes are checked. The input comes from
`dft/gaussian-density-cuda@37d01b9ac`, whose reference files are read-only.
The binary SHA-256 is
`054643dbe5f0bd1b432d33aeee134a12de5a9a817d93f904916540ebffba83f5`.
The CPU-prefixed replay is byte-identical, including every Pa/Pb/total entry;
metadata additionally hashes every individual raw C/f/output array.

```sh
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 /root/work/.x86_64/bin/python -B tools/pyscf_oracle/pin_gaussian_density_cpu.py --frozen-input /mdata/lijichen/dft-loop/wt/gaussian-density-cuda/tools/pyscf_oracle/pins/gaussian_density.bin --output tools/pyscf_oracle/pins/gaussian_density_cpu.bin --threads 16
```

After integration the CPU binary itself is also a valid frozen replay input:
its bytes and hash are identical. Output should use a separate temporary path
when replaying the checked-in CPU input. No SPICE file or spectral solve is
needed for replay. The original SPICE source checksum, molecular geometries,
basis/ECP data, AO order and occupation/trace diagnostics remain in metadata.

ATVDEN01 is little-endian: eight-byte magic, uint32 record count, then for
each record a uint32 name length, UTF-8 name, uint32 n/ma/mb, followed by
column-major FP64 Ca, fa, Cb, fb, Pa, Pb, total. The seven records are water
(74 AOs), rectangular water cation (74), B/Br/I (153), iodomethane (147),
and complete SPICE 135046734/0 (483), 103147721/0 (639), 85856655/0 (1459).
Tests read only the checked-in CPU fixture; they never invoke Python/PySCF.
All entries have absolute 1e-10 gates, symmetry 1e-12, separate analytical
1e-12 gates, and exact empty-spin zeros. Tiny positive occupations, excluded
NaN/Inf coefficient columns, permutations, mutation and GHF spin blocks are
covered. NaN occupations and unequal unrestricted AO row counts now reject.

This oracle concerns orbital-to-density construction. It does not establish
spectral accuracy, SCF convergence or complete SPICE observable acceptance.
The timing driver, complete-call boundaries, commands and retained evidence
are described in `benchmarks/perf/scf/gaussian-density-cpu-perf.md`.
