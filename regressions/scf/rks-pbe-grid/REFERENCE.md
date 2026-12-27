# Restricted PBE moving-grid forces

From the repository root with PySCF 2.15.1 and the benchmark dependencies installed, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.pyscf_oracle.rks_pbe_grid
```

[pyscf.jsonl](pyscf.jsonl) records each input geometry in Å, the model and
the printed total energy (Ha) and forces (Ha/Bohr). Compare absolute errors
against 1e-8 Ha and 1e-6 Ha/Bohr per Cartesian component. Stretched H₂
checks the sign, symmetric water checks cancellations, and asymmetric
water exercises all nine components.

The force row in `benchmarks/scf/dft.py` uses Cartesian STO-3G and explicit
GGA_X_PBE,GGA_C_PBE. Its level-3 quadrature uses Treutler–Ahlrichs radii,
NWChem pruning, Treutler radius adjustment and original Becke partitioning
without small-density removal. PySCF integrates the potential in
`dft/numint.py:nr_rks`. Its `grad/rks.py:get_vxc_full_response` includes
the motion of grid points and changes in normalized partition weights.
The adapter negates the nuclear gradient once. Compare with the public
`RKS.forces(frame)` result after converting eV/Å to Ha/Bohr.
