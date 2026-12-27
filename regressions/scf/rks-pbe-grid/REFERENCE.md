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

The CUDA contraction uses the same restricted density P and AO matrix A.
For each point, ρ = A·(AP) and ∂dρ = 2 Ad·(AP). With flux q returned by
the PBE point evaluator, symmetrizing Aᵀ w (vρ A + 2 Σd qd Ad) gives Vxc.
The force differentiates both factors using Ad P and the AO Hessian.
Each AO contribution moves its center and grid parent in opposite
directions. For raw Becke products Q, the partition derivative uses
d log wparent = d log Qparent − Σa (Qa / Σb Qb) d log Qa.
These contractions cost O(points × (AOs² + atoms²)) alongside the dense
O(AOs⁴) Coulomb derivative. The overlap term uses W = P F P / 2 with the
physical Fock at the accepted spin-summed density.

For the Coulomb derivative, exchanging bra and ket or swapping the
functions within either pair leaves the density product unchanged.
Compute only the first-center derivative with multiplicity four, then
combine off-diagonal ket orders with a further factor of two. This
symmetry applies before XC assembly and assumes zero exact exchange.
