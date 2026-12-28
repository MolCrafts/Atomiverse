# Periodic restricted Γ direct RPA

CP2K 2026.2 (revision 9e9476c), Quickstep, one periodic grid, CORE_PPL GRID,
PBE, DZV-GTH-PADE and GTH-PBE-q1. From the repository root with CP2K on
PATH and CP2K_DATA_DIR pointing to its data directory, run

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 tools/cp2k_oracle/pin_gpw_rpa.py \
  --cp2k cp2k.psmp --inputs tools/cp2k_oracle/inputs/gpw-rpa \
  --output regressions/gpw/periodic-rpa/cp2k.jsonl
```

The script runs paired ordinary and correlation decks in isolated directories.
For H4 it adds H at (1.2, 1.4, 1.5) and (2.5, 1.6, 1.9) Bohr to H2.
Use the tutorial's Python example with these rows appended before converting
to Å. All spatial occupied and virtual orbitals enter (1 and 3 for H2,
2 and 6 for H4). No frozen core, singles, SOSEX, AXK or HF exchange step.
Match ordinary `Total energy:` and `RI-RPA energy  =` independently.
The recorded `ENERGY| Total FORCE_EVAL` includes no exchange replacement
here and is retained only for auditing the assembly.

| Cell | PBE (Ha) | RI-RPA (Ha) |
| --- | ---: | ---: |
| H2 | -1.15686521522302 | -0.03903990480608 |
| H4 | -2.31783875343050 | -0.07963231208635 |

Use 320 Ry, EPS_SCF 1e-11, RI_63 from BASIS_RI_MOLOPT, Coulomb metric,
32 Clenshaw–Curtis points. Absolute limits in Ha are 5e-6 for PBE and
1e-5 for correlation. Tightening SCF from 1e-10 must change each by at
most 5e-7. Compare 16, 32, 64 points and 16 minimax within 5e-7.
Grid and auxiliary refinement each allow 2e-6 in correlation. The 80 and
160 Ry runs are diagnostics. Going from 320 to 480 Ry moves correlation
by at most 3.4e-8. RI_41 to RI_63 moves H4 by 2.59e-6, so RI_41 fails.
Extending RI_63 with four uncontracted f shells per atom (RI_63_F) moves
either correlation energy by less than 1.84e-7. The script reads the
original shells locally from CP2K. No basis data are redistributed.

CP2K's mp2.F (mp2_main) prints the energy integrated by rpa_main.F
(rpa_num_int) and rpa_util.F (compute_Erpa_by_freq_int). For gap matrix
D and fitted Coulomb matrix V = BᵀB, its response is
Q = 4BD(D² + ω²I)⁻¹Bᵀ. The determinant lemma gives
det(I + Q) = det(ω²I + M) / det(ω²I + D²) with M = √D(D + 4V)√D.
Integrating (log det(I + Q) − Tr Q)/(2π) from zero to infinity gives
(Σ√λ(M) − Tr(D + 2V))/2. Atomiverse uses periodic Poisson products
with the zero mode omitted. For N transitions and G grid points it
stores NG potential values, contracts density panels in O(N²G), and
solves one symmetric eigenvalue problem in O(N³). The energy sum must
close within 1e-12 Ha. Replacing 4 by 2 only in M leaves the SCF gate
intact and fails both correlation gates.

## Water Γ at fixed 600 Ry SCF cutoff

Run the following from the repository root with CP2K 2026.2 on PATH,
CP2K_DATA_DIR set to its data directory and the GPW Python extension installed.

```sh
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
PYTHONPATH=tools/cp2k_oracle python3 - <<'PY'
from pathlib import Path
from pin_gpw_rpa import run
print(run(Path("regressions/gpw/periodic-rpa/water-gamma.inp").read_text(), "cp2k.psmp"))
PY
python3 regressions/gpw/periodic-rpa/water.py
```

CP2K 2026.2 revision 9e9476c converged in 24 steps with four occupied
and 19 virtual spatial orbitals and the original 280 auxiliary functions. The parser
extracted these values in Ha from the single successful calculation.

```text
Total energy: -17.21922621274631
RI-RPA energy = -0.29833154506935
```

The original auxiliary basis misses the 1e-6 Ha absolute correlation limit.

The replay above now extends the CP2K data in scratch. To reproduce the
original failure substitute RI_63_7_7_7_0_0_0_0_4.6e-07 for RI_63_FG and
RI_154_7_8_8_8_3_0_0_1.0e-08 for RI_154_HI. The extended calculation
used 16 MPI ranks with one thread each, 512 auxiliary functions and the
same 24 SCF iterations. CP2K 2026.2 revision 9e9476c printed

```text
Total energy: -17.21922621274631
RI-RPA energy  = -0.29833890653640
```

Adding f and g shells on H and h and i shells on O changes the fitted
energy by 7.36146705e-6 Ha at fixed grid and SCF energy. This reduces the
absolute difference from the periodic Poisson result to 8.645564e-7 Ha.
The absolute limit is 1e-6 Ha. Each independent CP2K refinement below
must change correlation by less than 1e-7 Ha. Start each run from the
512-function deck above and change only the indicated setting.

| Change | SCF iterations | RI-RPA energy (Ha) | Absolute change (Ha) |
| --- | ---: | ---: | ---: |
| EPS_SCF 1e-12 | 26 | −0.29833890653639 | 1e-14 |
| QUADRATURE_POINTS 64 | 24 | −0.29833890653639 | 1e-14 |
| WFC_GPW CUTOFF 800 Ry | 24 | −0.29833890593981 | 5.9659e-10 |
| 543 auxiliary functions | 24 | −0.29833893595725 | 2.942085e-8 |

For 543 functions append exponent 4.95 to the H g shells and 9.0 to
the O i shells in the pin script, using the same unit coefficients.
These tests establish stability along the specified refinements at
fixed MGRID. Changing the SCF grid also changes the orbitals. In
particular the Poisson result shifts by 6.25e-7 Ha from 800 to 1000 Ry.
This comparison does not establish a complete-grid limit.
