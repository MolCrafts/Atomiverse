# semiempirical/dftb3

## Molecular DFTB3 with 3ob-3-1 and DampXH

```text
oracle: dftb+
oracle_version: 26.1 (conda build nompi 101)
```

The five GenFormat inputs in `tools/tb_oracle/inputs/dftbplus/dftb3-dampxh`
use the DFTB.org 3ob-3-1 tables (CC-BY-SA 4.0, Gaus, Goez and Elstner,
JCTC 9, 338–354, 2013). The cluster is the DFTB0 chno128 geometry. Urea
is its first molecule, also tested in reversed atom order. Water and its
hydrogen-bonded dimer are displaced. The executable reports a relatively
robust solver and Broyden mixing. Both programs start neutral, use a
maximum SCC error of 1e-10 e and allow 200 iterations. The deck requests
0 K. DFTB+ prints its internal 1e-8 Ha temperature floor.

With the DFTB+ executable on PATH and the two SK directory variables set
as described in `tools/tb_oracle/setup_dftbplus_env.sh`, run from the root

```bash
python tools/gen_dftb_3ob_tables.py --check --sk-dir "$ATV_DFTBPLUS_SK_3OB" \
    --out include/atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h
for c in water urea permuted water-dimer chno128; do
    echo "CASE $c"
    bash tools/tb_oracle/run_dftbplus_pin.sh "tools/tb_oracle/inputs/dftbplus/dftb3-dampxh/$c" 3ob
done
python regressions/semiempirical/dftb3/dampxh.py
```

`dampxh.tag` retains the banner, solver, total energy line and unrounded
`results.tag` entries for zero-temperature Mermin energy (Ha), signed
forces (Ha/Bohr) and gross charges (e). The public Python client matches
Bohr geometries using DFTB+'s 0.529177249 Å/Bohr and Atomiverse's
1.8897261245650618 Bohr/Å. It converts with 27.211386245988 eV/Ha.
Absolute bounds are 1e-6 eV total, 1e-7 e per atom and 1e-5 eV/Å per
Cartesian component including zeros. Net charge and each net force
component have separate 1e-10 bounds in those units.

### Kernel and gradient

The numerical reference is DFTB+ tag 26.1 under `src/dftbp/dftb/`,
particularly `slakoeqgrid.F90` (interNew), `shortgammafuncs.F90`
(expGammaCutoff, expGammaDamped) and `thirdorder.F90` (gamma2pU,
gamma2pUpR and getShifts). For excess populations \(q_A\), the molecular
implementation caches \(\gamma=1/R-gh\) and directed
\(\Gamma_{AB}=-D_A(g_{U_A}h+gh_{U_A})\), with \(g\) the Elstner
exponential, \(h=\exp[-((U_A+U_B)/2)^4 R^2]\) for H pairs and one
otherwise. The derivatives of both kernels follow the product rule.
For equal exponents at distinct sites, DFTB+ `shortpT_2` differentiates
the common exponent in \(g\), while \(h\) uses the single-site derivative.
On site \(\Gamma_{AA}=D_A/2\). The molecular pin rejects both omitted
damping and a full on-site derivative.

The SCC energy is \(\sum_{AB}(\gamma_{AB}q_Aq_B/2+
\Gamma_{AB}q_A^2q_B/3)\). Its charge derivative shifts the overlap
in the generalized eigenproblem and in the force contraction. A single
row walk accumulates both directed contributions in quadratic time.
The same ordered eight-point interpolation supplies each s–p value and
its derivative. Each unordered bond contributes the derivative of
repulsion, the fixed-charge energy derivative and
\(2[P_{AB}(H^0_{AB}{}'+(V_A+V_B)S_{AB}'/2)-W_{AB}S_{AB}']\)
summed over orbital pairs. The converged density and occupied
energy-weighted density avoid displaced SCC solves. The dense
eigensolve and occupied density build cost cubic time in the AO count.
The mixed-set records below retain their historical classification.


## H2O SCC-DFTB3 (mio SK + 3ob \(U^{\mathrm d}\), mixed set)

```text
oracle: literature
oracle_version: Gaus, Cui, Elstner, J. Chem. Theory Comput. 7, 931 (2011),
  DOI 10.1021/ct100684s — DFTB3 E^(3)/Γ formulation
family_oracle: dftb+
```

**This pin is not `oracle: dftb+` and must not be labelled as such.** Two
named blockers:

1. **Mixed parameter set.** The run constructs
   `DFTB3{cpu::semiempirical::DftbSkSet::MioSketch}` and therefore pairs
   mio-1-1 SK/repulsive (`src/cpu/semiempirical/dftb3.cpp`) with 3ob-class
   Hubbard derivatives (`d3.hubbard_du_ha = basis_data::k3obHubbardDerivsHa`).
   The engine `ATV_WARN`s (`[dftb3] … 3ob supersedes the MIO parameter set`).
   This is a user-declared mixed-set pairing, **not** a DFTB+-reproducible
   Hamiltonian. 3ob-3-1 README: 3ob "supersedes the MIO parameter set".
2. **Undamped MioSketch.** This historical pairing omits DampXH.

The absolute energy below is an **ATV twin snapshot** of that mixed-set
Hamiltonian, not an oracle pin. The real gates are (i) the homonuclear
reduction to the DFTB+ 24.1 H₂ pin and (ii) \(E^{(3)}\) moving the energy
by its own magnitude.

Family-locked numerical oracle package is **DFTB+** (never OpenMOPAC / xtb).
ctest never launches it.

### Third-order convention (what the code computes)

With \(\gamma_{AB}\) the DFTB+ Elstner charge kernel and
\(\Gamma_{AB}=\partial\gamma_{AB}/\partial q_A\) (on-site \(\gamma_{AA}=U_A\),
\(\Gamma_{AA}=U^{\mathrm{d}}_A\); \(\Gamma_{AB}\neq\Gamma_{BA}\)):

\[
E^{(2)}=\tfrac12\sum_{AB}\gamma_{AB}\,\Delta q_A\Delta q_B,\qquad
E^{(3)}=\tfrac13\sum_{AB}\Delta q_A^2\,\Delta q_B\,\Gamma_{AB}
\]

(Gaus/Cui/Elstner 2011). The SCC potential is its exact derivative, so
\(\sum_A\Delta q_A V_A=2E^{(2)}+3E^{(3)}\). Pinned by
`tests/cpu/semiempirical/test_dftb3_scc.cpp`.

Published 3ob \(U^{\mathrm d}\) [Ha]: H −0.1857, C −0.1492, N −0.1535,
O −0.1575 (3ob-3-1 README, CC-BY-SA-4.0, Elstner/KIT). Assigned explicitly;
never a silent default.

### Geometry

Water, slightly off-equilibrium (Å):

| Atom | x    | y    | z   |
|------|------|------|-----|
| O    | 0.00 | 0.00 | 0.0 |
| H    | 0.96 | 0.00 | 0.0 |
| H    |−0.24 | 0.93 | 0.0 |

Cubic box 20 Å (isolated). `scc_tol = 1e-10`, `max_scc = 50`, forces off.

### ATV twin snapshot (not an oracle pin)

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E_{\mathrm{tot}}\) | **−111.195830730395** | eV | \(10^{-6}\) |

Measured 2026-09-04, Release, `OMP_NUM_THREADS=1`. Same geometry, DFTB2:
**−110.958967574695 eV**. \(E^{(3)}=-3.048297\times10^{-1}\) eV,
\(|E_{\mathrm{DFTB3}}-E_{\mathrm{DFTB2}}|/|E^{(3)}|=0.777\).

Supersedes sketch-\(U^{\mathrm d}\) snapshot −111.204208212956 eV.

### Reduction check (a real oracle, not a snapshot)

For a homonuclear system \(\Delta q\equiv 0\), so \(E^{(2)}=E^{(3)}=0\) and
DFTB3 must reduce **exactly** to DFTB2/DFTB0. Verified on H₂ at \(r=0.74\) Å:
DFTB3 and DFTB2 agree at **−18.366350522958 eV**, which *is* the DFTB+ 24.1
+ mio-1-1 pin **−18.36635052 eV**
(`regressions/semiempirical/dftb2/`, residual 3.0e-09 eV).
Gated by `tests/cpu/semiempirical/test_dftb3.cpp::ReducesToDftb2ForHomonuclearH2`.

### Gates

- Finite, non-zero total energy [eV] on `frame.meta[kEnergy]`
- SCC residual < `scc_tol` (converged, not budget-exhausted)
- Hard-coded ATV-twin energy vs table above (tol \(10^{-6}\) eV)
- \(|E_{\mathrm{DFTB3}} - E_{\mathrm{DFTB2}}| > 10^{-6}\) eV (third-order active)
- \(0.5\,|E^{(3)}| \le |E_{\mathrm{DFTB3}} - E_{\mathrm{DFTB2}}| \le
  2\,|E^{(3)}|\)

### Perf

`perf_exempt: true` — mixed-set DFTB3 has no matched DFTB+ Hamiltonian to
wall against. The molecular 3ob case above is timed separately.


## Reference — DFTB3 analytic nuclear forces (H2O)

```text
oracle: literature
oracle_version: Gaus, Cui, Elstner, J. Chem. Theory Comput. 7, 931 (2011),
  DOI 10.1021/ct100684s — DFTB3 nuclear gradient
family_oracle: dftb+
```

**This pin is not `oracle: dftb+` and must not be labelled as such.** Two
named blockers:

1. **Mixed parameter set.** The run constructs
   `DFTB3{cpu::semiempirical::DftbSkSet::MioSketch}` and therefore pairs
   mio-1-1 SK/repulsive (`src/cpu/semiempirical/dftb3.cpp`) with 3ob-class
   Hubbard derivatives (`hubbard_du_ha = basis_data::k3obHubbardDerivsHa`).
   The engine `ATV_WARN`s. This is not a DFTB+-reproducible Hamiltonian.
2. **Undamped MioSketch.** This historical pairing omits DampXH.

The absolute \(E\)/\(F\) numbers below are an **ATV twin snapshot** of that
mixed-set Hamiltonian, not an oracle pin. The real gate is analytic vs
re-SCC FD of the same ATV energy.

Force-module boundary (formula): Hourahine et al., *J. Chem. Phys.* **152**,
124101 (2020). Family-locked oracle package is **DFTB+** (never OpenMOPAC,
never xtb). ctest never launches it.

### Method

Third-order self-consistent-charge DFTB. Forces are the **closed-form
gradient at the converged SCC density** (Hellmann–Feynman + Pulay +
fixed-\(\Delta q\) \(\partial(E^{(2)}+E^{(3)})/\partial R\) + repulsive).
\(\Gamma_{AB}\neq\Gamma_{BA}\), so both third-order orderings carry a radial
derivative. On-site \(\gamma_{AA}=U_A\) and \(\Gamma_{AA}=U^{\mathrm d}_A\)
carry no geometry ⇒ zero gradient. A converged SCC-DFTB3 density is
stationary, so there is no coupled-perturbed term; the FD identity is the
experiment that proves it.

### Hamiltonian / tables

- ATV class: `cpu::semiempirical::DFTB3`
- SK / Hubbard \(U\) / repulsive: transcribed mio-1-1.
- \(U^{\mathrm d}\): published 3ob values, assigned explicitly.

### Geometry (Å)

| atom | Z | x | y | z |
| ---- | - | - | - | - |
| O | 8 | 0.00 | 0.00 | 0.00 |
| H | 1 | 1.05 | 0.00 | 0.00 |
| H | 1 | −0.26 | 1.00 | 0.00 |

Isolated molecule, cubic box 20 Å.
`scc_tol = 1e-10`, `max_scc = 50`, `mix_beta = 0.3`, `with_forces = true`.

### Pins (hard-coded gates)

#### 1. FD identity — the physics oracle (formula-exact, no binary needed)

Analytic \(F\) vs central **re-SCC** finite difference of the same total energy
(\(h = 10^{-4}\) Å), tol **3×10⁻⁵ eV/Å** (lattice-walk residual vs re-SCC FD):

| component | analytic [eV/Å] | re-SCC FD [eV/Å] | \|d\| [eV/Å] |
| --------- | --------------- | ---------------- | ------------ |
| \(F_{O,x}\) | 2.662706377721 | 2.662725579441 | 1.9e-05 |
| \(F_{H1,y}\) | −0.175866697553 | −0.175856553852 | 1.0e-05 |

#### 2. Translational invariance

\(|\sum_i F_i| \le 10^{-10}\) eV/Å per Cartesian.

#### 3. Third order must move the *force*, not just the energy

\(F_{O,x}(\mathrm{DFTB3})-F_{O,x}(\mathrm{DFTB2})=0.221\) eV/Å at this
geometry (gate: > 1e-6).

#### 4. ATV-twin determinism snapshot (not an oracle)

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E_{\mathrm{tot}}\) | −110.961689188230 | eV | 1e-6 |
| \(F_{O,x}\) | 2.662706377721 | eV/Å | 1e-6 |
| \(F_{H1,y}\) | −0.175866697553 | eV/Å | 1e-6 |

Measured 2026-09-04, Release, `OMP_NUM_THREADS=1`. \(E^{(3)}=-0.2935994\) eV.
Supersedes sketch-\(U^{\mathrm d}\) snapshot −110.972004227931 eV.

### Gaps

- Mixed-set + missing \(\gamma^h\) (the two blockers above) — no absolute
  DFTB+ 24.1 force is claimed.
- **Molecular / Γ-lattice only.** Open shell, ThreeOb SK, D3, and cell
  stress on the DFTB3 path are owed slugs.
- Water pairs O(s,p) only with H(s); the pp-σ/π SK derivative is unit-gated
  on C–O (`test_dftb3.cpp`). An N-containing DFTB3 force case is still owed.

### Perf

`perf_exempt: true` — no matched DFTB+ Hamiltonian to wall against.
Algorithmically the analytic path replaces \(6N\) full re-SCC solves with one
post-SCC contraction.


## DFTB3 Γ-PBC analytic forces

```text
oracle: literature
oracle_version: Gaus, Cui, Elstner, J. Chem. Theory Comput. 7, 931 (2011),
  DOI 10.1021/ct100684s; lattice walk mirrors DFTB2
family_oracle: dftb+
```

**This pin is not `oracle: dftb+` and must not be labelled as such.** Two
named blockers:

1. **Mixed parameter set.** The run constructs
   `DFTB3{cpu::semiempirical::DftbSkSet::MioSketch}` and therefore pairs
   mio-1-1 SK/repulsive (`src/cpu/semiempirical/dftb3.cpp`) with 3ob-class
   Hubbard derivatives (`hubbard_du_ha = basis_data::k3obHubbardDerivsHa`).
   The engine `ATV_WARN`s. This is not a DFTB+-reproducible Hamiltonian.
2. **Undamped MioSketch.** This historical pairing omits DampXH.

The absolute energy below is an **ATV twin snapshot**, not an oracle pin.
The real gate is analytic nuclear forces vs re-SCC central FD of the
lattice-summed energy.

### Gate

Off-eq C-chain (r = 1.20 Å, \(L_x=2.8\) Å, \(L_y=L_z=12\) Å) so left/right
lattice shells differ. Analytic \(F\) vs re-SCC FD, tol **1×10⁻⁵ eV/Å**.
Net force ~0.

This geometry is **homonuclear**, so \(\Delta q\equiv 0\), \(E^{(3)}=0\), and
DFTB3 reduces to DFTB2 at Γ. It still
exercises the lattice-image walk on the DFTB3 path.

### ATV twin snapshot (not an oracle pin)

Measured 2026-09-04, Release, `OMP_NUM_THREADS=1`:

```text
E = -93.1115376115 eV
F[0] = (-14.8265853692, 0, 0) eV/Å
F[1] = ( 14.8265853692, 0, 0) eV/Å
F0x analytic=-14.8265853692  fd=-14.8265872815  |d|=1.912e-06 eV/Å
```

### Perf

`perf_exempt: true` — no matched DFTB+ DFTB3 Hamiltonian to wall against.

## Periodic 3ob-3-1 at Γ

`ewald.tag` records DFTB+ 26.1 (conda nompi 101) convergence and the
unrounded Mermin energy, signed Cartesian forces and gross charges from
`results.tag`. Use the same 3ob-3-1 tables and environment as above.

```bash
for c in tools/tb_oracle/inputs/dftbplus/dftb3-ewald/*; do
    echo "CASE ${c##*/}"
    bash tools/tb_oracle/run_dftbplus_pin.sh "$c" 3ob
done
python regressions/semiempirical/dftb3/ewald.py
```

Each neutral closed-shell deck requests ThirdOrderFull, exponent 4,
0 K, SCC error 1e-10 e and 200 iterations. Set EwaldTolerance explicitly
to 1e-13 for both sums. With the DFTB+ default, the doubled water cell
missed the charge bound by 8.73e-9 e. The comparison uses the molecular
conversion for both GenFormat coordinates and cell vectors, dividing Å
by 0.529177249 to recover Bohr before conversion to Frame lengths.
Absolute bounds are 1e-6 eV for energy, 1e-7 e per gross charge and
1e-5 eV/Å per signed force component. Net charge and each net force
component must be within 1e-10 in the corresponding units.

Compare Γ to Γ for each input separately. The doubled and 4×4×4 water
cells sample different primitive-cell k points from the single water
cell. The shear tests cell orientation and urea exercises all four
elements. The 12, 24 and 48 Å water energies approach the molecular
water pin. Removing the reciprocal matrix term changes the polar
energy by 0.0560 eV relative to DFTB+.

The functional follows DFTB+ 26.1 `coulomb.F90` (invRPeriodic,
derivEwaldReciprocal), `shortgamma.F90` (updateShortGammaValues_),
`thirdorder.F90` (getShifts, addGradientDc) and `scc.F90` (addForceDc).
In atomic units the periodic point matrix sums erfc(αr)/r over images
except the origin self term, adds the positive reciprocal hemisphere
with weights 8π exp(−k²/(4α²))/(Vk²) times cos(k·R_ab), subtracts
π/(Vα²) everywhere and subtracts 2α/√π on the diagonal.
Two blocked matrix products contract cosine and sine phases in O(N²K)
work for K reciprocal vectors. The force uses O(NK) structure factors.
The real-space walk projects each cutoff sphere onto inverse-cell rows.
It adds onsite U, subtracts damped Slater screening once per image and
sums the orbital blocks at Γ. Self images carry half repulsion and no
net nuclear force.

For electron excess q and directed D_ab = (∂γ_ab/∂U_a) U′_a, the
origin contributes U′_a/2 to D_aa. All nonzero images use the full
short-range derivative including damping. The Coulomb tail has zero
U derivative. The stored matrices give
E₂ = qᵀγq/2, E₃ = (q²)ᵀDq/3 and
v = γq + (2q ⊙ Dq + Dᵀq²)/3 in O(N²) per shift.
The overlap multiplies (v_a + v_b)/2. Analytic forces contract each
translated block with the density and energy-weighted density, then
include repulsion and both directed charge gradients. Gross charge is −q.
