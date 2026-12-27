# Vertical UKS excitation by frozen IMOM

From the repository root, regenerate the three records with PySCF 2.15.1
and replay them with Atomiverse and molpy installed.

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/pyscf_oracle/pin_delta_ks.py --output regressions/scf/uks/delta-ks/pyscf.jsonl
python regressions/scf/uks/delta-ks/replay.py
```

The pin script specifies neutral asymmetric water (STO-3G, 4→5 and 3→5)
and acetone (Cartesian 6-31G*, 15→16). Coordinates are in Å. Both
solves use LSDA (LDA_X,LDA_C_VWN), level 3 Treutler–Ahlrichs quadrature,
NWChem pruning, Treutler radii adjustment, original Becke partitioning
and no density pruning. Energy and orbital gradient thresholds are
1e-12 Ha and 1e-8 respectively, with at most 200 cycles per solve.
The records include the padded PySCF grid size, count above the
1e-30 absolute weight cutoff and sum of weights. Atomiverse applies
the cutoff after partitioning in src/cpu/scf/grid.cpp.
For water, PySCF retains 33,689 points above this cutoff and Atomiverse
retains 33,654. Despite differences in near-zero weights, both sums
are 16874.23235793 bohr³ to the displayed precision.

PySCF scf/uhf.py make_rdm1 constructs the promoted density.
scf/addons.py mom_occ_ fixes the promoted occupied columns R throughout
the second solve. For each spin, the highest squared column norms of
RᵀSC select the occupied orbitals from C, independent of rotations
within R. dft/uks.py get_veff and energy_elec evaluate the unrestricted
functional. Atomiverse uses the existing DensityStage IMOM selector.
The final particle and hole checks evaluate q(v) = vᵀSPαSv as the
occupation-weighted sum of squared overlaps with the final alpha MOs.
This costs quadratic work per vector and avoids forming another density.

Require absolute error at most 1e-7 Ha separately for both total energies
and the gap (27.211386245988 eV/Ha), 1e-6 for each projection and spin
squared, exact spin masks and electron counts, and Frame publication
within 1e-10 eV of the accepted energy. The gap must be positive and
particle character must exceed hole character. As a negative control,
replace the excited IMOM assignment in UKS::delta_scf by MomStyle::Off
in a scratch build. Replaying the first promotion must raise the
collapsed or ambiguous root error.

## Conjugated chain comparison

From the repository root, run each command in the environment for that
engine. Keep the thread settings above for both.

```sh
python benchmarks/compare/delta-ks/run.py --engine cpu
python benchmarks/compare/delta-ks/run.py --engine pyscf
```

`chain.json` contains the Cartesian coordinates in Å and the PySCF 2.15.1
record for neutral planar C19H20O (40 atoms, 120 STO-3G functions).
The hole is the orbital with the largest summed squared oxygen 2px and
2py coefficients among the five highest occupied alpha orbitals in the
reference. Both commands use that fixed zero-based promotion, 70→71,
with 71 electrons of each spin and the LSDA settings above.

Each JSON line reports the two energies in Ha, iteration counts in
ground/excited order, hole and particle projections (`q`) and elapsed
seconds for both solves together. Timing excludes imports, input
construction and comparison to the archived record. Check the exit
status before using a result. Both commands enforce the tolerances above.
