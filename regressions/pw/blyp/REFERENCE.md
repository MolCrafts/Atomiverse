# Γ-point BLYP with Fermi–Dirac occupations

Quantum ESPRESSO 7.6 `pw.x` supplies the external reference in
[qe-7.6.jsonl](qe-7.6.jsonl). Run from the repository root with QE on PATH.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m tools.qe_oracle.pin_blyp --pw "$(command -v pw.x)" \
  --output regressions/pw/blyp/qe-7.6.jsonl \
  pw.si2-rks.blyp pw.si2-rks.pbe pw.h3-uks.blyp pw.h3-uks.pbe
python -m benchmarks.periodic.pw_python --blyp
python -m benchmarks.periodic.pw_python --blyp --bulk 32
```

The first four records pair [Si₂](qe-inputs/si2-rks-blyp/input.in) and
[magnetic H₃](qe-inputs/h3-uks-blyp/input.in) with the
[Si₂](../pbe-family/qe-inputs/si2-rks-pbe/input.in) and
[H₃](../pbe-family/qe-inputs/h3-uks-pbe/input.in) PBE decks. Only
`input_dft` changes. Both calculations use the control's GTH-PBE asset
to isolate the XC change. The last record uses [displaced Si₃₂](qe-inputs/si2-rks-blyp/si32.in)
with 128 electrons, 80 bands and an 80 × 80 × 40 grid. All use 0.02 Ry
smearing. These small cutoffs test code agreement, not basis convergence.

QE 7.6 XClib/qe_dft_list.f90 identifies BLYP by (1 3 1 3 0 0) and
PBE by (1 4 3 4 0 0), optionally followed by zero. The final
`! total energy` includes `smearing contrib. (-TS)`. Divide Ry and
the `Forces acting on atoms` rows in Ry/au by two for Ha and Ha/Bohr.
Read `total stress (Ry/bohr**3)` in xx, yy, zz, xy, xz, yz order and
convert to eV/Å³ with the periodic adapter. Use the PBE-family absolute
limits of 1e-5 Ha, 1e-4 Ha/Bohr per force component and 2e-3 eV/Å³ per
stress component. Substituting PBE for BLYP must fail the Si₂ energy check.

QE's PW/src/gradcorr.f90 and stres_gradcorr.f90 use B88 exchange and
LYP correlation, including the mixed spin gradient. Atomiverse evaluates
the same density functional in XCBuilder. For energy density f and
qₛ = ∂f/∂∇nₛ the XC virial integrates
δᵢⱼ[Σₛ(nₛ ∂f/∂nₛ + ∇nₛ·qₛ) − f] + Σₛ(∂ᵢnₛ)qₛⱼ.
This follows from inverse-volume scaling of density and inverse-transpose
scaling of gradients. Accumulating the six lanes during the grid pass
costs linear work in grid points. The frozen orbital virial uses one
final-band sweep. Stationary FD occupations at fixed electron number
cancel the occupation response against entropy. Divide by volume for
compression-positive stress.

The programs stop on different residuals. On Si₃₂ tighten PW density
tolerance from 1e-9 to 1e-10 (band residual from 1e-10 to 1e-11 Ha)
and independently tighten QE's estimated energy error from 1e-11 to
1e-13 Ry and initial diagonalization threshold from 1e-12 to 1e-14.
The largest force changes were below 1e-8 and 5e-8 Ha/Bohr respectively.
Both energy shifts were below 1e-12 Ha and stress shifts below 1e-9 eV/Å³
at printed precision. The timing comparison uses the original settings.
