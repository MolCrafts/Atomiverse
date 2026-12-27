# Mechanical QM/MM relaxation

Run from the repository root with PySCF 2.15.1 and OpenMM 8.6.1.dev-b399af4.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tools/openmm_oracle/pin_qmmm_mechanical.py --input tools/openmm_oracle/inputs/qmmm_opt.json --platform Reference --conv-tol 1e-12 > regressions/multiscale/qmmm_opt/observations.jsonl
python regressions/multiscale/qmmm_opt/compare.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENMM_CPU_THREADS=1 python benchmarks/compare/qmmm-opt/compare.py
```

Snapshots contain physical coordinates in Å. The first qm_count rows are
quantum atoms. Only the capped systems cut bond 0–2. The first three cases
displace the original seven-site system. The relaxation uses weaker cross
terms and fixes rows 3–6, leaving both cut endpoints mobile. Its coordinates
are inputs to independent gradients, never reference energies or forces.

[Mechanical embedding](../qmmm/REFERENCE.md) gives the equations and units.
PySCF scf/hf.py kernel and grad/rhf.py GradientsBase.kernel provide vacuum
RHF/STO-3G and analytic gradients. OpenMM ReferenceCalcCustomNonbondedForceKernel
and ReferenceCustomNonbondedIxn evaluate the two real-site interaction groups.
No MM internal terms enter. The vacuum limits are 1e-8 Ha and 1e-6 Ha/Bohr,
including recovered link forces. Each classical term must agree to 1e-8
relative with exact zeros. Physical bounds sum these errors with the link
Jacobian weights. Net force must stay within 1e-8 Ha/Bohr per axis.

Zero-budget Minimize evaluates each unchanged snapshot. Separate runs from
the same start recover steps 2 and 4. The uninterrupted run must return
force_converged with maximum/RMS force limits 0.05/0.03 eV/Å, displacement
limits 0.002/0.001 Å and energy limit 1e-5 eV. Compare returned energies
and forces at all three accepted geometries and independently check final
mobile force norms. The timing deck evaluates three displaced geometries
of four waters (one capped) with a fixed bath and a reusable OpenMM CPU
context. Time the uninterrupted relaxation separately.
