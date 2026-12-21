# Frozen complete Gaussian CDIIS panel

This is the unchanged seven-system panel from the independent 2026-11-23
CPU verification of candidate `3f99564c7`. It predates the bounded-BLAS
execution change. No native output supplied or modified a reference.

`pins/gaussian_cdiis_full.bin.zst.00` through `.09` are consecutive chunks
of one losslessly compressed `ATVCDI01` binary. The storage manifest
`pins/gaussian_cdiis_full.json` records each chunk's size/hash and the raw
binary hash `4376e55206bc074b7c022ae15f7ab706d5fc1ff0db40ce192b6422b927e4ff29`.
`pins/gaussian_cdiis_full.oracle.json` is the original oracle sidecar,
unchanged byte for byte. The binary embeds all full-size immutable S/X/P/F
inputs and every oracle output; no input reconstruction or SCF is required.

The seven records are water, water cation, B/Br/I,
iodomethane, and SPICE 135046734/0, 103147721/0 and 85856655/0
(483/639/1459 AOs). The retained `water_cation_rect` record actually has
a square 74-by-74 X; rectangular-X coverage is in the unchanged small pins.
Each has ten updates at depth eight, wrap and dependent
history. Geometries and AO sizes are in
`inputs/gaussian_cdiis_molecules.json`. Scientific provenance is PySCF
2.15.1 `scf/diis.py`, `lib/diis.py`, `scf/hf.py`, `scf/uhf.py`, Apache-2.0,
Copyright 2014-2020 The PySCF Developers, with source hashes in the sidecar.
The independent generator is `pin_gaussian_cdiis.py`; it calls unmodified
PySCF and captures the source solve's return-frame diagnostics.

Materialize only retained bytes, outside the checkout:

```sh
python3 tools/pyscf_oracle/unpack_gaussian_cdiis.py --output /root/data/dft-loop/gaussian-cdiis-full.bin
```

The decoder verifies all chunk hashes and the raw output hash. The small
unit pins and existing complete 483-AO pin remain byte for byte unchanged.
Full-panel numerical and timing calls belong in `benchmarks/perf/scf/`,
outside CTest; the full-size publication itself makes no fresh numerical or
performance claim.
