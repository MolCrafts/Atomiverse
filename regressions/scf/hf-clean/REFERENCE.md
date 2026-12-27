# Molecular RHF and UHF energies and analytic forces

External reference from PySCF 2.15.1. Each line of the
[23 input and output records](../../../tools/pyscf_oracle/inputs/hf-clean/pyscf-hf-clean.jsonl)
contains the complete molecular input (Å, charge and twice the spin), model,
resolved solver settings and printed observables. Regenerate from the repository root
with PySCF, NumPy, SciPy, threadpoolctl and Pydantic installed.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m tools.pyscf_oracle.pin_hf_clean
```

PySCF uses the core or MINAO start, including both distinct triplet oxygen
solutions. See `scf/hf.py:kernel`, `scf/uhf.py:get_veff` and the one-electron
`_hf1e_scf` for H₂⁺. Forces are the negative of `GradientsBase.kernel`
with the RHF or UHF `grad_elec` and the nuclear derivative. Compare energy
within 1e-8 Ha (1e-6 Ha for the 16-water chain) and each force component
within 1e-6 Ha/Bohr, all absolute. For example, Cartesian ZnH₂ on the force
row gives −1778.929818608169 Ha. Its 1e-11 orbital threshold matches the
effective Cartesian g-shell criterion. A one-thread PySCF run reached the
200-cycle limit on this row. Convergence is required on every live sample.

The [qualification procedure](../../../benchmarks/scf/README.md#clean-molecular-hf-campaign)
runs both solvers afresh. These records document the external calculation.
