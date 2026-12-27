# Closed-shell RHF density damping

Run `python -m tools.pyscf_oracle.pin_rhf_damping` from the repository root
with PySCF 2.15.1. The script prints each input, the callback history and the
final result as one JSON line. The energy and force rows in `benchmarks/scf/bench_rhf.py`
read `water` and `water_chain16` from `benchmarks/systems/hf.json`. Each water
has O at (0, 0, 0.1173) and H at (0, ±0.7572, −0.4692) Å. The chain translates
this molecule by 4i Å along x for i = 0 through 15.

Use neutral singlets, Cartesian STO-3G, the core Hamiltonian guess (PySCF
`1e`), no level shift, DIIS space 8 starting at cycle 5, at most 200 cycles,
energy threshold 1e-12 Ha and gradient threshold 1e-8. Require convergence,
finite total energies and absolute agreement within 1e-8 Ha, the water
energy bound in the parent RHF reference.

## PySCF 2.15.1 output

All four solves converged. The cycle energies below come from `e_tot` in
the zero-based callback. The final energy includes the convergence check.

| System | Damping | Cycle 0 (Ha) | Cycle 1 (Ha) | Cycles | Final (Ha) |
|---|---:|---:|---:|---:|---:|
| water | 0.0 | -74.94578796107844 | -74.96216760393756 | 12 | -74.9630231384629 |
| water_chain16 | 0.0 | -1199.0236374722726 | -1199.3708588931477 | 14 | -1199.3881189817955 |
| water | 0.4 | -74.94578796107842 | -74.96078604039647 | 10 | -74.96302313846287 |
| water_chain16 | 0.4 | -1199.0236374722729 | -1199.3450154295103 | 13 | -1199.3881189817962 |

In PySCF `scf/hf.py`, `kernel` calls `get_fock`, whose `damping` step retains
a fraction of the previous Fock on cycles 1–3 for the nonzero control.
`scf/diis.py` supplies `CDIIS.update`. Atomiverse `DensityStage` instead mixes
the density after diagonalization as (1−d)D_new + dD_old until DIIS has
two vectors. This costs O(n²) for n basis functions and leaves a fixed
point unchanged. The energy uses the incoming density. Fresh one-, two-
and three-iteration solves in `python/tests/test_hf_bindings.py` therefore
check that the first energy is unchanged and both later energies respond
to damping. Compare the converged energies and gradients across programs.

## Analytic gradients

The same command prints `gradient_Ha_Bohr` for the force rows at damping
0 and 0.1. [PySCF output](forces.jsonl) retains the signed gradients in
input atom order. Compare each component of −F × 0.52917721092 / 27.211386245988
for public forces F in eV/Å within 1e−6 Ha/Bohr. Require a net gradient norm
below 1e−8 Ha/Bohr and the same energy bound as above.

PySCF 2.15.1 `scf/hf.py::kernel` finishes with a physical Fock
diagonalization. In `grad/rhf.py`, `grad_elec` uses `make_rdm1e` for the
overlap term and `grad_nuc` supplies the nuclear contribution. A DIIS
eigenvalue can differ from its physical value even for identical occupied
orbitals. For occupied columns C and P = 2CCᵀ, Atomiverse uses
W = 2C(CᵀF_phys C)Cᵀ = P F_phys P/2. Diagonalizing the symmetric occupied
block would give PySCF’s orbital weights and leave P unchanged. The direct
contraction uses the stored physical Fock and costs O(n² n_occ) without
another Fock build. The density mixing schedule is unchanged.

The [equal-mask cap replay](../../../multiscale/oniom_three/REFERENCE.md)
isolates this distinction with MINAO. The isolated STO-3G H₂ and projected
two-layer forces are checked separately.
