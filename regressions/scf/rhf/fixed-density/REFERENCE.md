# RHF force accuracy at fixed density

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_rhf_fixed_density.py`
with PySCF 2.15.1. The script prints the record in `pyscf.jsonl` for
HeH⁺ at 0.9 Å, Cartesian STO-3G, normalized contractions. The two
occupied-column entries describe one doubly occupied orbital. The
physical Fock is in Hartree and the gradients are in Hartree/Bohr.

The fixed-density test passes this column C and Fock F to
`ScfGradient::compute_at_density`. Its Pulay weight is
W = 2 C (Cᵀ F C) Cᵀ. The separate two-electron test compares the
repeated-center contraction to PySCF `grad.rhf.get_veff` contracted
with twice the density on each atom's AO rows, as in `grad_elec`.
A transverse shift of 177 Å preserves the bond and both gradients.
Reducing the exchange coefficient by one percent fails both checks.

For primitive centers A and B with exponents a and b, form
P − A = b(B − A)/(a + b). For the second pair use Q − C analogously.
Then P − Q = (A − C) + (P − A) − (Q − C). This costs constant work per
primitive pair or quartet and avoids subtracting rounded absolute centers
in the three-center derivative recurrence. The core recurrence uses A as
its origin for every nucleus, including the moving nuclear potential.

## Water-chain diagnostic

The parallel water-chain inputs and historical replay are maintained by
the water-chain reference item. Use its `check.py cpu` with fresh
`run` and `forces` calls, MINAO, STO-3G, energy and density limits
of 1e-12, residual limit 1e-6 and 200 cycles. Only the dimer met both
force limits in the diagnostic sweep. The compact 22-water case and
the 22–30 water chains missed 1e-9 relative despite passing 1e-6
Ha/Bohr absolute. Independent PySCF gradients also disagree beyond the
relative limit. The historical records cannot certify these forces.
