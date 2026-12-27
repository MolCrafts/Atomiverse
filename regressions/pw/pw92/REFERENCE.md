# Slater exchange with original Perdew–Wang correlation

Quantum ESPRESSO 7.6 PWSCF prints `SLA+PW+NOGX+NOGC (1 4 0 0 0 0 0)`.
Reproduce the records from the repository root with the benchmark dependencies
and QE on PATH.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m tools.qe_oracle.pin_pz81 run \
  --pw "$(command -v pw.x)" --inputs regressions/pw/pw92/qe-inputs \
  --output regressions/pw/pw92/qe_pins.jsonl al2-rks-pw92 h3-uks-pw92 h2-empty-pw92
```

The decks change only the functional from the [PZ81 controls](../pz81/REFERENCE.md).
They use skew Γ cells with 72³ grids and a QE SCF threshold of 10⁻¹² Ry.
Al₂ uses 16 Ry and eight bands, H₃ and H₂ use 6 Ry and five and two bands
respectively. Al₂ and magnetic H₃ use 0.02 Ry Fermi–Dirac smearing.
H₂ has fixed occupations with an empty minority channel.

In QE tag `qe-7.6`, `PW/src/v_of_rho.f90` calls the local XC drivers in
`XClib/qe_drivers_lda_lsda.f90`. Their Slater exchange and `pw` or
`pw_spin` correlation correspond to the local energy density
−¾(6/π)⅓ Σσ nσ^(4/3) + n εc(rs, ζ). Here rs = (3/(4πn))⅓ and
ζ = (n↑ − n↓)/n. The original PW92 channels use A = 0.031091,
0.015545 and 0.016887 and spin curvature 1.709921. Each grid point
adds the analytic correlation potential εc − rs ∂rs εc/3 + (±1 − ζ) ∂ζ εc
to the Slater potential. The local work scales linearly with grid size.
No gradient transforms are needed. The total forces and stress include
the remaining Hamiltonian terms as in QE `forces.f90` and `stress.f90`.

Compare the final total energy including entropy within 10⁻⁵ Ha, each
ordered force within 10⁻⁴ Ha/Bohr and compression-positive stress
(xx, yy, zz, xy, xz, yz) within 0.002 eV/Å³. Check electron count within
10⁻⁸, spin moment within 0.005 and smeared −TS within 10⁻⁵ Ry.
The JSON lines contain the converted observables and SHA-256 provenance.
Replacing PW92 with PZ81 on Al₂ changes the QE energy from −3.933245585
to −3.93508309 Ha, well outside the energy gate.

## Displaced silicon supercell

From the repository root, with the Python extension installed and QE 7.6
on PATH, run

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m benchmarks.compare.pw-pw92.compare
```

The [Si₃₂ deck](qe-inputs/si32-rks-pw92/input.in) uses a 2 × 2 × 1
diamond cell at 5.43 Å with one atom displaced by 0.08 Å along x to give
nonzero forces. Both programs read the same norm-conserving
`tests/data/pw/Si_lda_nc.upf`. They use Γ only, 128 electrons, 96 bands,
16 Ry wavefunctions, 64 Ry density, 80 × 80 × 40 smooth and dense meshes,
0.02 Ry Fermi–Dirac smearing, mixing fraction 0.35 and at most 250 steps.

Each of five pairs runs QE followed by public `PW(xc="PW92")` forces and
stress. The script applies the gates above to both live QE output and
[the archived QE 7.6 observables](qe-si32.jsonl). QE uses an estimated
SCF energy error of 10⁻¹² Ry and initial diagonalization threshold 10⁻¹².
PW uses an unmixed density L2 tolerance of 10⁻¹² and band residual target
10⁻¹³ Ha. These residuals measure different quantities. Compare the
reported iterations and errors alongside the wall times.

## Reusing a real Bloch subspace

On a warm Davidson prediction, time-reversed plane-wave coefficients
come in conjugate pairs. Their imaginary overlap contributions cancel.
Stacking the real and imaginary parts of each band in a real column of
\(X\) therefore gives the physical overlap \(S=X^T X\). When
\(\|S-I\|_F < 1/2\), all eigenvalues lie between 1/2 and 3/2.
The solver factors \(S=LL^T\) and uses \(X L^{-T}\) as the orthonormal
starting block. This preserves its span and costs
\(O(N_G N_b^2 + N_b^3)\) for \(N_G\) modes and \(N_b\) bands, with one
symmetric rank update and one triangular solve on the tall matrix.
Other blocks retain the two-pass projection with rank compaction.
The independent seeds for acceptance and the residual tests are unchanged.
