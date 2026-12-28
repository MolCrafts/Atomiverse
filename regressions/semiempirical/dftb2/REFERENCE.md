# semiempirical/dftb2

## Molecular water NVE

DFTB+ 26.1, mio-1-1. From the repository root, with DFTB+ on PATH and
SK pointing to the parameter directory, regenerate and replay with

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/tb_oracle/pin_dftb2_bomd.py --sk-dir "$SK" --output regressions/semiempirical/dftb2/bomd.jsonl
python -m regressions.semiempirical.dftb2.bomd
```

The comparison client reuses the public water setup with first-order
ASPC and mixing 0.8. The charge predictor seeds the iterative solve and
leaves the residual test unchanged. With DFTB+ on PATH, run

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=. python benchmarks/compare/dftb2-bomd-dftbplus/time_md.py --sk-dir "$SK" --waters 128
```

Each pair times nine full states including the initial force evaluation
on a finite cluster of waters spaced 3.2 Å apart. The CPU clock covers
MD calls and Frame reads. The DFTB+ clock covers process startup, solver
and trajectory output. Input generation and postprocessing are excluded.

The first line of the pin identifies the ordered parameter files and both inputs under
`tools/tb_oracle/inputs/dftbplus` (h2o_mio_bomd/dftb_in.hsd and
h2o_mio_scc/geo.gen). The processed deck retains the masses, velocities,
KeepStationary=No and no thermostat. Zero kelvin prints as a Fermi floor
of 1e-8 Ha, negligible for the closed shell. See DFTB+ tag 26.1,
src/dftbp/md/velocityverlet.F90 (VelocityVerlet_next) and
dftbplus/main.F90 (processScc, getGradients, getNextMdStep).
Match md.out MD step to geo_end.xyz MD iter, including zero and the last
full velocity. Use Potential Energy, MD Kinetic Energy and Total MD Energy
in Hartree times 27.211386245988. Skip the XYZ population column.

### Absolute bounds fixed from the reference

Over 0.8 fs at 0.1, 0.05 and 0.025 fs, tightening 1e-10 to 1e-12 e
and repeating gave maximum printed changes of zero in position and
energies and one last digit in velocity and force. Allow half a printed
unit (5e-9 XYZ or 5e-11 Ha) plus twice that observed change per
observable, uniformly over components. Inputs are exact at printed
precision. For conversion and propagation use the following conservative
additional budgets. A relative 1e-7 length allowance spans Bohr values
0.529177210903 to 0.529177249 Å. At 1 Å and a local stiffness scale of
100 eV/Å² (the reference changes about 0.1 eV/Å in 0.002 Å), allow
1e-5 eV/Å. With acceleration factor below 9700 for H, over 0.0008 ps
this gives 8e-5 Å/ps and 3.2e-8 Å including 1 ppm mass/time conversion
on forces below 0.41 eV/Å. Allow 3e-7 eV for potential (three bonds,
below 0.5 eV/Å), 3e-7 eV for kinetic (first variation of mv²/2 at
the printed velocities) and their sum for total. Separately check the
endpoint total drift to 5e-9 eV including two energy roundings.
DFTB+ drifts are −644, −161 and −40 times 1e-10 Ha, well resolved.
Require successive absolute drift ratios between 3.5 and 4.5.

## H2O SCC-DFTB2 (mio-1-1 static SK)

```text
oracle: dftb+
oracle_version: 24.1 + mio-1-1
```

### Method

Self-consistent-charge DFTB2 (Elstner et al., *Phys. Rev. B* **58**, 7260
(1998), DOI [10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260)).

### Data

In-tree static tables for **all ordered H/C/N/O pairs** transcribed from
DFTB.org / dftbparams mio-1-1 `*.skf` into `basis_data/dftb_mio_sk_tables.h`
(generator: `tools/gen_dftb_mio_tables.py`). Interpolation = DFTB+
`polyInterU1` + `distFudge` (`internal/mio_sk_table.h`). No runtime `.skf`
parser.

### Geometry

Water (Å), cubic box 20 Å (isolated):

| Atom | x    | y    | z   |
|------|------|------|-----|
| O    | 0.00 | 0.00 | 0.0 |
| H    | 0.96 | 0.00 | 0.0 |
| H    |−0.24 | 0.93 | 0.0 |

Same twin as `tools/tb_oracle/inputs/dftbplus/h2o_mio_scc/`.

### Pins / gates

| Quantity | Value | Source |
| -------- | ----- | ------ |
| Total energy (DFTB+) | **−110.9590 eV** (−4.0776668457 Ha) | DFTB+ 24.1, re-run 2026-07-29 |
| ATV absolute tol | **1e-4 eV** | against −110.9589675208 eV |
| Force vs FD | **1×10⁻⁵ eV/Å** | analytic SCC gradient |

### Re-run oracle

```bash
source tools/tb_oracle/setup_dftbplus_env.sh
tools/tb_oracle/run_dftbplus_pin.sh tools/tb_oracle/inputs/dftbplus/h2o_mio_scc mio
```


## Reference — DFTB2 H₂ energy vs DFTB+ (mio-1-1)

```text
oracle: dftb+
oracle_version: 24.1
```

### Method

SCC-DFTB2 (Elstner et al., *Phys. Rev. B* **58**, 7260 (1998)).
Hamiltonian / SK set: **mio-1-1** H–H (static transcription of
`H-H.skf` into `basis_data/dftb_mio_hh_sk.h`; no runtime `.skf` I/O).

### Geometry

Isolated H₂, r(H–H) = **0.74 Å**, charge 0, closed shell. Cubic box 30 Å
(isolation only).

### Offline pin (DFTB+ 24.1)

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | −0.6749509324 | Ha |
| Total energy | **−18.36635052** | eV |
| Conversion | 1 Ha = 27.211386245988 eV | — |
| Band energy | −0.6807883427 | Ha |
| Repulsive | +0.0058374104 | Ha |
| SCC energy | 0 (Δq = 0) | Ha |

Inputs: `tools/tb_oracle/inputs/dftbplus/h2_mio_scc/`.

### Gate

|E_ATV − (−18.36635052 eV)| ≤ **1×10⁻³ eV** on `frame.meta[kEnergy]` via
`cpu::semiempirical::DFTB2::run(frame)` (energy and charges).

### Perf (optional, not ctest)

| Timer | Wall [s] |
| ----- | -------- |
| ATV `reg_dftb2-dftbplus-energy-pin` (Evaluate+DFTB2, forces off) | ~0.06 |
| DFTB+ 24.1 cold (same geometry; includes I/O) | ~0.15 |

Ratio \(T_{\mathrm{atv}}/T_{\mathrm{oracle}}\) ≈ **0.4** (≤ 10). Not asserted in ctest.
Exact |E_ATV − E_pin| on this host: ~3×10⁻⁹ eV.


## Reference — CH4 SCC-DFTB2 with static 3ob-3-1 SK

### Oracle

```text
oracle: dftb+
oracle_version: 24.1
```

Offline pin only — ctest never launches DFTB+.

### Method

- **Hamiltonian:** SCC-DFTB2 (Elstner et al., *Phys. Rev. B* **58**, 7260
  (1998); DOI [10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260)).
- **SK set:** DFTB.org **3ob-3-1** organic H/C/N/O (Gaus, Goez, Elstner,
  *J. Chem. Theory Comput.* **9**, 338 (2013); DOI
  [10.1021/ct300849w](https://doi.org/10.1021/ct300849w)). Static tables in
  `basis_data/dftb_3ob_tables.h` (CC-BY-SA 4.0 transcription; no runtime `.skf`).
- **Pin Hamiltonian twin:** DFTB+ `SCC = Yes`, **no** `ThirdOrder` (pure DFTB2
  with 3ob SK files). 3ob was trained for DFTB3; this case pins **SK fidelity**
  under DFTB2.

### Geometry

Methane, tetrahedral, \(r(\mathrm{C{-}H}) = 1.09\) Å:

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| C | 0 | 0 | 0 |
| H | \(s\) | \(s\) | \(s\) |
| H | \(s\) | \(-s\) | \(-s\) |
| H | \(-s\) | \(s\) | \(-s\) |
| H | \(-s\) | \(-s\) | \(s\) |

with \(s = 1.09 / \sqrt{3}\). Isolated (cubic box 20 Å, molecular path).

### Pin

| Quantity | Value | Units |
|----------|-------|-------|
| Total energy (DFTB+ 24.1) | **−3.2291103259** | Ha |
| Total energy (public ATV) | **−87.86856831** | eV |

Conversion: \(E[\mathrm{eV}] = E[\mathrm{Ha}] \times 27.211386245988\).

DFTB+ detailed components (documentation only):

| Term | Ha | eV |
|------|-----|-----|
| Electronic | −3.1685644194 | −86.2210 |
| SCC | 0.0011039499 | 0.0300 |
| Repulsive | −0.0605459065 | −1.6475 |
| **Total** | **−3.2291103259** | **−87.8686** |

### Gate

- Public API: `cpu::Evaluate` + `cpu::semiempirical::DFTB2` with
  `sk_set = DftbSkSet::ThreeOb`, energy-only `run(frame)`.
- Assert `|E_ATV − (−87.86856831)| ≤ 0.05` eV (SK tables + Elstner
  γ vs DFTB+ poly-interp / γ implementation residual).

### Unmoved by the 2026-07-28 SCC repair — this is the control

`E = −87.84300546 eV` vs the DFTB+ 24.1 pin `−87.86856831 eV`
(|ΔE| = 2.6e-02 eV) is byte-unchanged across the charge-mixing and
double-counting fixes. That is the point: the 3ob path **already** assembled
`E = Tr(ρH⁰) + E² + E_rep` (the correct route) and its SCC **already**
converged, so the only in-tree DFTB2 number with a real DFTB+ oracle behind it
is the one number that must not move — and did not. Only the MioSketch path,
which was on the `E_band − E²` route, moved. The 3ob analytic *gradient* did
change (wrong-sign γ term), but this case runs with energy-only `run(frame)`.

### Float → double re-emission (reproducibility, not accuracy)

`tools/gen_dftb_3ob_tables.py` now transcribes 3ob-3-1 `.skf` into
`basis_data/dftb_3ob_tables.h` with `Dftb3obSkPoint` stored as eight
`double`s at 17 significant digits (was `float`, 9 digits). This is a
**reproducibility** fix — a generator and a full-precision table — not an
accuracy fix. The float32 storage bound on this Hamiltonian is
≤ 2.03e-06 Ha (5.53e-05 eV) and cannot explain a 9.4e-04 Ha
(~2.6e-02 eV) residual (~470×).

Measured CH₄ energy on the same public `DFTB2` / `DftbSkSet::ThreeOb` /
`DftbBoundary::cluster` launch used by this regression:

| Table | \(E\) [eV] | vs DFTB+ pin −87.86856831 eV |
|-------|------------|------------------------------|
| committed `float` 9-digit | −87.868568739305 | −4.3e-07 eV |
| re-emitted `double` 17-digit | −87.868568232331 | +7.8e-08 eV |

**Movement from this re-emission: +5.07e-07 eV** (float table → double
table), well under the expected 1e-04 eV. The regression golden
(DFTB+ pin, 0.05 eV gate) is unchanged.

The historical ATV snapshot \(E = -87.84300546\) eV in the section above
(|ΔE| = 2.6e-02 eV vs DFTB+) is already stale on current code: even the
committed float tables sit on the DFTB+ pin to ~4e-07 eV. That 2.6e-02 eV
gap is not present on this Hamiltonian today and was not closed by
widening storage.

### Perf (optional, not ctest)

DFTB+ wall for this molecule: ~0.12 s (single core, release). ATV expected
well under 10× (small dense eigenproblem).


## Reference — DFTB2 analytic nuclear forces (H2O)

oracle: literature
oracle_version: Hourahine et al., J. Chem. Phys. 152, 124101 (2020); Elstner
  et al., Phys. Rev. B 58, 7260 (1998) — closed-form SCC-DFTB2 nuclear gradient
family_oracle: dftb+

No DFTB+ run produced an absolute energy or force for this geometry. The
gate is analytic \(F\) vs re-SCC FD of the same ATV energy. Do not read
`oracle: dftb+` into that identity.

### Method

SCC-DFTB2 (Elstner et al., Phys. Rev. B **58**, 7260 (1998)):

\[
E = \sum_i n_i\varepsilon_i - \tfrac12\sum_{AB}\Delta q_A\gamma_{AB}\Delta q_B + E_{\mathrm{rep}}
\]

Nuclear forces are the **closed-form** gradient at the SCC density (Hellmann–Feynman
+ Pulay energy-weighted density + Hamiltonian shift on \(\partial S\) + fixed-\(\Delta q\)
\(-\partial E_{\mathrm{SCC}}\) + repulsive) — **not** a re-SCC finite difference.
This is the DFTB+ force module boundary.

### Hamiltonian / tables

- ATV class: `cpu::semiempirical::DFTB2`
- SK / Hubbard / repulsive: static `basis_data/dftb_mio_tables.h` (mio-**style**
  sketch for H/C/N/O). **Not** bit-identical to DFTB.org mio-1-1.

### Geometry (Å)

| atom | Z | x | y | z |
| ---- | - | - | - | - |
| O | 8 | 0.00 | 0.00 | 0.00 |
| H | 1 | 1.05 | 0.00 | 0.00 |
| H | 1 | −0.26 | 1.00 | 0.00 |

Isolated molecule, cubic box 20 Å. `scc_tol = 1e-10`.

### Pins (hard-coded gates)

1. **Energy:** finite, \(|E| > 10^{-3}\) eV.
2. **Forces:** all components finite; \(|F|^2 > 10^{-8}\) at off-eq geometry.
3. **Translation:** \(|\sum_i F_i| \le 10^{-6}\) eV/Å per Cartesian.
4. **FD identity:** analytic \(F\) vs central **re-SCC** FD of the same \(E\)
   (\(h=10^{-4}\) Å) on \(F_{O,x}\) and \(F_{H1,y}\) within **1×10⁻⁵ eV/Å**
   (measured 2.5e-07 / 4.9e-09 eV/Å). A converged SCC-DFTB2 gradient is
   stationary, so this is FD-exact to the central-difference truncation error.

Offline pin note: `tools/tb_oracle/inputs/dftbplus/dftb2_analytic_forces_note.md`.

### Closed — the polar-gradient defect (found 2026-07-28, fixed 2026-07-28)

The gate used to read **1.0 eV/Å** and pass at \(|d| = 0.23\) / \(0.75\)
eV/Å, i.e. ~4× looser than the error it was meant to catch, with the standing
explanation "Mulliken charge response beyond fixed-\(\Delta q\) HF". That
explanation was wrong — a converged SCC-DFTB2 gradient is stationary and needs
no coupled-perturbed correction. Three real defects were stacked on top of each
other, which is why the earlier A/B on the \(\gamma\) term alone
(shipped 0.228, term dropped 1.020, sign flipped 2.268 eV/Å) concluded the
shipped form was "best of three" and closed the wrong door:

1. **The SCC never converged.** The undamped Picard iteration was a period-2
   limit cycle, so both the analytic force and the FD reference were sampled
   off different branches of a cycle. Fixed by Anderson charge mixing
   (`internal::ChargeMixer`, public `mix_beta`, default 0.3); a budget-exhausted
   SCC now throws.
2. **The reported energy was not the functional the gradient differentiates.**
   `E = E_band − E_dc` carried a spurious \(\sum_A V_A q^0_A\) (**7.85 eV**
   on this geometry) because \(E_{\mathrm{band}}\) contracts \(V_A\) with the
   **gross** Mulliken population. Now
   \(E = \mathrm{Tr}(\rho H^0) + E^{(2)} + E_{\mathrm{rep}}\).
3. **The \(\gamma\) gradient term had the wrong sign.** With
   \(E^{(2)} = \tfrac12\sum_{AB}\gamma_{AB}\Delta q_A\Delta q_B\) and
   bond \(= R_B - R_A\), the ordered double sum gives the pair term
   \(\gamma_{AB}\Delta q_A\Delta q_B\) and \(\partial r/\partial\) bond
   \(= +\hat r\), so \(\partial E^{(2)}/\partial\) bond
   \(= +\Delta q_A\Delta q_B\,d\gamma/dr\). The code carried a minus.
   Present in all three assemblies (`analytic_forces_restricted`,
   `analytic_forces_unrestricted`, `analytic_forces_3ob`).

Residual after the fix, measured on this case:

| case | \(\Delta q\) | analytic vs re-SCC FD (before → after) |
| ---- | ------------ | -------------------------------------- |
| O₂ triplet (`reg_dftb2-spin-analytic-forces`) | 0 | 3.0e-07 → 3.0e-07 eV/Å |
| H₂O MioSketch (this case) | ≠ 0 | 0.23 / 0.75 → **2.5e-07 / 4.9e-09** eV/Å |
| H₂O 3ob (measured at the fix; no standing case) | ≠ 0 | 0.84 / 0.24 → **4.4e-07 / 2.0e-09** eV/Å |
| H₂O stress (`reg_dftb2-analytic-stress`) | ≠ 0 | 1.3e-04 → **1.1e-10** eV/Å³ |

The energy of this case moved from −44.60971806 to **−91.70909683 eV** as a
consequence of (1) and (2): the old number was a limit-cycle snapshot over a
double-counting route that was wrong at second order. It is an ATV twin
snapshot, not an oracle value — no DFTB+ identity is claimed for it.

**Closed 2026-07-29:** the owed open-shell \(\Delta q \ne 0\) gate landed as
the **NO doublet** in `regressions/semiempirical/dftb2`,
and `analytic_forces_unrestricted` / `analytic_forces_restricted` were folded
into one spin-resolved `analytic_forces_stress`, so a sign defect in the
\(\gamma\) or Pulay term can no longer survive in one copy while being fixed in
another.

### Perf

`perf_exempt: true` — no DFTB+ absolute-force twin was run for this
geometry (FD identity only). Analytic path replaces \(6N\) full re-SCC
force evaluations with one post-SCC contraction.


## Reference — DFTB2 analytic cell stress (H2O)

oracle: literature
oracle_version: Hourahine et al., J. Chem. Phys. 152, 124101 (2020); Elstner
  et al., Phys. Rev. B 58, 7260 (1998) — pair-virial cell stress of SCC-DFTB2
family_oracle: dftb+

No DFTB+ run produced an absolute energy or stress for this geometry. The
gate is analytic \(\sigma\) vs strain-FD of the same ATV energy. Do not read
`oracle: dftb+` into that identity.

### Method

SCC-DFTB2 (Elstner et al., Phys. Rev. B **58**, 7260 (1998)):

\[
E = \sum_i n_i\varepsilon_i - \tfrac12\sum_{AB}\Delta q_A\gamma_{AB}\Delta q_B + E_{\mathrm{rep}}
\]

Intensive cell stress (mechanical / DFTB+ / PW–GPW convention):

\[
\sigma_{\alpha\beta} = -\frac{1}{\Omega}\frac{\partial E}{\partial\varepsilon_{\alpha\beta}}
\]

closed-form at the SCC density via the **pair virial** of the same analytic
nuclear force terms (Hellmann–Feynman + Pulay + fixed-\(\Delta q\) SCC \(\gamma\)
+ repulsive) — **not** a multi-SCC strain finite difference on the product path.

Frame `kStress` stores the extensive virial Ωσ in eV, ordered
`(xx, yy, zz, xy, xz, yz)`. Divide by the volume in Å³ for stress in eV/Å³.

### Hamiltonian / tables

- ATV class: `cpu::semiempirical::DFTB2`
- The `MioSketch` enum selects the transcribed mio-1-1 H/C/N/O tables.

### Geometry (Å)

| atom | Z | x | y | z |
| ---- | - | - | - | - |
| O | 8 | 0.00 | 0.00 | 0.00 |
| H | 1 | 1.05 | 0.00 | 0.00 |
| H | 1 | −0.26 | 1.00 | 0.00 |

Isolated molecule, cubic box 20 Å. `scc_tol = 1e-10`. stress requested by Evaluate.

### Pins (hard-coded gates)

1. **Energy:** finite, \(|E| > 10^{-3}\) eV.
2. **Stress:** all six Voigt components finite.
3. **Strain-FD identity:** analytic \(\sigma_{xx}\), \(\sigma_{yy}\) vs
   multi-SCC affine strain-FD of the same \(E\) (\(h=2\times10^{-4}\)) within
   **1×10⁻⁸ eV/Å³**. The stress is the pair virial of the same bond terms as
   the analytic force, and a converged SCC-DFTB2 gradient is stationary, so
   this is FD-exact to the strain-FD truncation error.

Offline pin note: `tools/tb_oracle/inputs/dftbplus/dftb2_analytic_stress_note.md`.

One-thread internal consistency replay with mio-1-1 in a 20 Å box

```text
E = -110.73859391 eV
sigma = (-4.15762303e-04, -3.00936328e-04, 0,
          7.27355234e-05, 1.46515534e-19, -1.10738654e-19) eV/A^3
sigma_xx: strain-FD -4.15762110e-04  |d| 1.931e-10
sigma_yy: strain-FD -3.00936156e-04  |d| 1.728e-10
```

### Closed — the 1.3e-4 eV/Å³ residual was the force defect (fixed 2026-07-28)

The gate used to read **5×10⁻³ eV/Å³** and pass at 1.3e-4 / 1.0e-4, i.e. ~7%
relative, described as a "fixed-\(\Delta q\) vs re-SCC residual". It was not:
this stress is by construction the pair virial of the same bond terms as
`analytic_forces_restricted`, and it inherited that function's wrong-sign
\(\gamma\) gradient. With the sign corrected (and the SCC actually converged,
and the energy on the \(\mathrm{Tr}(\rho H^0) + E^{(2)} + E_{\mathrm{rep}}\)
route) the residual is **1.1e-10 / 8.9e-11 eV/Å³** — six orders of magnitude
tighter, and the gate is tightened to 1e-8 to match.

Both \(E\) and \(\sigma\) moved (the stress even changed sign): the old
numbers were a limit-cycle snapshot over a double-counting route that was wrong
at second order, differentiated by a gradient with a sign error. Neither the old
nor the new value is an oracle number — no DFTB+ identity is claimed.

The isolated molecule has no self-image bonds within the cutoff. The
periodic Γ case below also exercises the Ewald virial. The tilted H₂ tests
in `tests/cpu/semiempirical/test_dftb2.cpp` check shear with and without D3.

### Perf

`perf_exempt: true` — no DFTB+ absolute-stress twin was run for this
geometry (strain-FD identity only). Analytic path replaces 12 multi-SCC
energy evaluations (6 Voigt × ±h) with one post-SCC pair contraction.


## dftb2-ewald-gamma — Ewald-summed periodic SCC γ vs DFTB+

```text
oracle: dftb+
oracle_version: 25.1 development (commit a23bfb2) + mio-1-1
```

Offline pin only — ctest never launches DFTB+.

### Why this case exists

The earlier periodic DFTB2 checks (Γ energy, Γ forces, multi-k energy and
forces) all used the same homonuclear 1-D carbon chain. There Δq ≡ 0 by symmetry, so
\(E^{(2)}=\tfrac12\sum\gamma\Delta q\Delta q\) vanishes **identically** and the
SCC charge kernel is never evaluated at all. The periodic γ was therefore
untested for as long as that chain was the only periodic geometry, and it was
wrong: the \(1/R\) half of \(\gamma\) was truncated at the Slater–Koster
cutoff, which is not an approximation of a lattice sum but a different,
non-positive-definite operator. On this cell that gave \(E^{(2)} = -2.19\) Ha
against DFTB+'s \(+0.138\) Ha and a 37 eV error in the total.

This case is polar by construction and asserts \(\max|\Delta q| > 0.1\,e\), so
it cannot silently degenerate into the same blind spot.

### Method

SCC-DFTB2 (Elstner et al., *Phys. Rev. B* **58**, 7260 (1998), DOI
[10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260)),
`boundary = lattice`: image-summed \(H^0\)/\(S\)/repulsive within the SK
cutoffs, and \(\gamma = 1/R - S(\tau_A,\tau_B,R)\) with the \(1/R\) half taken
as an Ewald sum with a neutralising background
(`internal/dftb_gamma_lattice.h`) and the exponential \(S\) half truncated
where it falls below \(10^{-12}\) eV.

SK set: mio-1-1 H/O (`basis_data/dftb_mio_sk_tables.h`). No runtime `.skf`.

### Geometry

8 water molecules, r(O–H) = 0.96 Å, ∠HOH = 104.5°, oxygens on a 2×2×2
sublattice with random rigid-body orientations (seed 20260902) and a 0.15 Å
positional jitter. Cubic cell **L = 7.0 Å** (≈ 0.81 g/cm³). Minimum
inter-atomic distance under the minimum image is 0.96 Å (the intramolecular
O–H bond), i.e. no intermolecular contact is closer than a bond length.

Full coordinates are in the regression source and in
`tools/tb_oracle/inputs/dftbplus/dftb2-ewald-gamma/geo.gen`.

### DFTB+ settings

`SCC = Yes`, `SCCTolerance = 1e-10`, `MaxAngularMomentum = {O = p; H = s}`,
`KPointsAndWeights = SuperCellFolding {1 0 0  0 1 0  0 0 1  0 0 0}` (Γ),
`Analysis { CalculateForces = Yes }`, `ParserVersion = 8`.

### Pins

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Band energy | −30.0466782447 | Ha |
| **Energy SCC** | **+0.1379943876** | Ha |
| Repulsive energy | +0.6186556656 | Ha |
| **Total energy** | **−32.6355809899** | Ha |
| Total energy | **−888.0593996784** | eV |
| Energy SCC | +3.7550185808 | eV |

Conversion 1 Ha = 27.211386245988 eV. Per-atom forces [eV/Å] are transcribed
into the regression source from `detailed.out`.

### Gates

| Gate | Tolerance |
| ---- | --------- |
| Total energy vs DFTB+ | 1×10⁻³ eV |
| **SCC energy vs DFTB+** (on its own) | 1×10⁻³ eV |
| max per-component force vs DFTB+ | 1×10⁻³ eV/Å |
| max \|Δq\| (the cell is actually polar) | > 0.1 e |

Observed at the time of writing: |ΔE| = 1.9×10⁻⁶ eV, |ΔE_SCC| = 1.8×10⁻⁶ eV,
max |ΔF| = 3.4×10⁻⁶ eV/Å, max |Δq| ≈ 0.6 e.

### Re-run oracle

```bash
source tools/tb_oracle/setup_dftbplus_env.sh
tools/tb_oracle/run_dftbplus_pin.sh tools/tb_oracle/inputs/dftbplus/dftb2-ewald-gamma mio
```


## dftb2-scc-guess — ASPC extrapolation of the SCC charges

```text
oracle: literature
oracle_version: Kolafa ASPC (formula identity); DFTB+ not applicable
family_oracle: dftb+
```

This case has **no absolute oracle pin and needs none**. It gates an
optimisation, and an optimisation has exactly two things to prove: that it
speeds something up, and that it changes nothing. Both are internal
comparisons against the same code with the feature off. DFTB+ is not a twin
here because its own charge restart (`ReadInitialCharges` / `charges.bin`) is a
different scheme with different iteration counts; comparing the two counts
would measure the mixers, not this feature.

### Method

Kolafa's always-stable predictor–corrector (Kolafa, *J. Comput. Chem.* **25**,
335 (2004), DOI [10.1002/jcc.10385](https://doi.org/10.1002/jcc.10385)),
order K = 3, applied to the Mulliken \(\Delta q\) of SCC-DFTB2 (Elstner et al.,
*Phys. Rev. B* **58**, 7260 (1998)). Implementation is the shared
`cpu::electronic::ASPCPredictor` — the same type Gaussian SCF and GPW use on
the density matrix — driven through `DFTB2::predictor(order)`.

The extrapolated \(\Delta q\) seeds the SCC. The residual gate is untouched, so
the converged point cannot move; only the number of iterations to reach it can.

### System

The `dftb2-ewald-gamma` cell: 8 water molecules, cubic 7.0 Å, Γ, mio-1-1,
`boundary = lattice`, `scc_tol = 1e-8`. Polar by construction — extrapolating
\(\Delta q\) is worth nothing on a cell where \(\Delta q \equiv 0\).

16 launches along a smooth scripted displacement,
\(\delta_{i\alpha}(s) = 0.01\,\mathrm{Å} \cdot s \cdot \sin(0.37 i + 1.13
\alpha)\). Scripted rather than driven by `md::MD` so the case builds in the
semiempirical-only configuration (`ATV_BUILD_MD=OFF`); the predictor's contract
is per-launch, which is what this exercises.

### Gates

| Gate | Tolerance | Observed |
| ---- | --------- | -------- |
| **Converged energy unchanged** | 1×10⁻⁶ eV | **2.3×10⁻¹³ eV** |
| SCC iteration speedup | ≥ 1.25× | **1.90×** (188 → 99) |

The same scripted trajectory is also run with initial-force requests, trial
requests at displaced geometries, and failed normal solves (invalid D3 cutoff
after SCC) inserted between accepted steps. Normal-step iteration counts must
match the control exactly and final energies must agree within 1e-10 eV.
These are predictor-history isolation checks at the public Component request
boundary; they do not claim validation of the MD or Minimize presets.

The energy gate is the load-bearing one: a predictor that moved the answer
would be a bug wearing a speedup's clothes.

The speedup gate sits well under the observed value on purpose. Two things cap
what a guess can buy:

- The first K+1 = 4 launches have no history and run cold.
- Past that the floor is the **mixer's** convergence rate, not the guess. A
  better starting point lowers the initial residual; getting from there to
  `scc_tol` still costs Anderson/Pulay its own iterations. Raising the ceiling
  further means changing the mixer (DFTB+ defaults to Broyden), not the guess.

### Trajectory dependence — read this before quoting 1.90×

The speedup depends on how smooth the charge history is:

| trajectory | iterations off → on | speedup |
| --- | --- | --- |
| smooth scripted displacement (this case) | 188 → 99 | 1.90× |
| `md::MD` + `VelocityVerlet`, 0.2 fs, Maxwell-Boltzmann 300 K, 16 steps | 176 → 119 | 1.48× |
| same, 40 steps | 440 → 306 | 1.44× |

Thermal velocities make \(\Delta q(t)\) less polynomial than a scripted ramp,
so a production NVT run should be expected around **1.4–1.5×**, not 1.9×.

### Re-run

```bash
ctest --test-dir <build> -R '^semiempirical/dftb2$'
```


## Reference — DFTB2 + D3(BJ) water dimer dispersion

### Method

SCC-DFTB2 electronic + repulsive (ATV static mio-style SK sketch) with
optional **Grimme DFT-D3 Becke–Johnson** two-body correction (`DFTB2::d3`).

Damping parameters = published **DFTB3-D3(BJ)** set (DFTB+ / Grimme list;
`s-dftd3 --bj dftb3`):

| param | value |
| ----- | ----- |
| \(s_6\) | 1.0 |
| \(s_8\) | 0.5883 |
| \(a_1\) | 0.5719 |
| \(a_2\) | 3.6017 Bohr |

CN form: molecular Grimme (simple-dftd3 / PySCF path), **not** CP2K tanh.
ATM off. Non-periodic molecular evaluation.

### Integration note (merge onto dev, 2026-07-28)

This feature was authored against the pre-`sk_set` DFTB2, where the total energy
was assembled inline and forces were a central FD of that total — so folding D3
into the FD evaluator sufficed. On current `dev`, `DFTB2::launch` dispatches to
`launch_mio` / `launch_3ob`, and the closed-shell mio path uses **analytic**
electronic forces with no FD evaluator to hook into. The feature was therefore
**ported**, not merged textually: D3 is now applied once in `DFTB2::launch`
after the SK path returns, contributing

- its energy to `energy_` and `frame.meta[kEnergy]` (deliberately **not** to
  `kEnergyElectronic` — dispersion is an empirical geometric term), and
- its **own analytic gradient** to fx/fy/fz.

This makes `F = −∇E` hold for the total on *every* path (closed-shell analytic,
open-shell FD, 3ob FD) instead of only on the FD ones. Verified out-of-tree by
isolating `F_D3 = F(d3=true) − F(d3=false)` against a central FD of `E_disp`
alone: worst deviation **7.5e-11 eV/Å** on this geometry (max |F_D3| =
0.0067 eV/Å). No in-tree gate covers the D3 force path yet — see Gaps.

Neither gate below depends on the SK parameters, so the 2026-07-27 upgrade of
the H onsite/U rows from sketch values to transcribed mio-1-1 does not move this
pin. Measured after the port: `E_disp = −0.045967885155 eV` against the
s-dftd3 pin `−0.045967885157 eV`, `|Δ| = 1.5e-12 eV`.

**The pinned quantity is unmoved by the 2026-07-28 SCC repair** (D3 is a purely
geometric additive term): `E_disp = −0.045967885155 eV`, `|Δ| = 1.5e-12 eV`.
The printed *total* energies did move — `E(no D3) = −83.6622617788` →
**−188.7287268170 eV**, `E(D3) = −83.7082296640` → **−188.7746947021 eV** —
because the electronic MioSketch part was a non-convergent Picard limit-cycle
snapshot over a double-counting route that was wrong at second order. Neither
total is pinned or claimed against an oracle; the gate is on `E_disp` and on
`E_tot(d3) − E_tot(off) = E_disp` (still 1e-8 eV), both of which held.
Before the repair this water dimer did not converge at all: with linear
damping it needed >50 iterations, which is what drove the switch to Anderson
mixing (it now converges in 14 at `mix_beta = 0.3`).

### Gaps

- ~~**D3 forces are ungated.**~~ **Closed 2026-07-29:**
  `tests/cpu/semiempirical/test_dftb2_dispersion_d3.cpp`
  `ForcesMatchCentralFDOfEDisp` now gates \(F_{D3}\) against a central FD of
  \(E_{\mathrm{disp}}\) in-tree (< 1e-6 eV/Å), molecular and periodic. D3 stress
  is gated too (`StressIncludesD3`, `StressTraceMatchesVolumeDerivative`).
- ~~**No periodic D3.**~~ **Closed 2026-07-29:** `DFTB2::d3_periodic` sums
  lattice images over an orthorhombic cell, pinned against offline s-dftd3 1.2.1
  in `regressions/semiempirical/dftb2/`. This case stays
  the **cluster** pin; the periodic one owns the image term. Note that the
  periodic value depends on `DFTB2::d3_cutoff` (new member, default unchanged at
  94.2 Bohr) — the molecular pin here does not.
- **Triclinic cells still unsupported** — `d3_periodic` throws on a
  non-orthorhombic box.

### Oracle

```text
oracle: literature
oracle_version: Simple-DFTD3/s-dftd3 1.2.1 (offline)
```

Primary numerical pin is **pure \(E_{\mathrm{disp}}\)** from offline
**s-dftd3 1.2.1** (Simple-DFTD3). DFTB+ is the family oracle for the electronic
DFTB2 ladder; for this geometry-only D3 correction the literature/simple-dftd3
engine is the correct pin (same model DFTB+ uses for D3). ctest never launches
s-dftd3 or DFTB+.

### Hard gate — E_disp

**E_disp = −0.0016892886213669401 Ha = −0.04596788515696838 eV**

Source: offline s-dftd3 1.2.1 on the geometry below:

```text
s-dftd3 --bj dftb3 --json pin.json dimer.xyz
## Dispersion energy:      -1.6892886213669E-03 Eh
```

Conversion: CODATA / ATV `kHartreeInEv = 27.211386245988`.

Absolute total DFTB2 energy is **not** pinned to DFTB+ (ATV SK is a mio-style
sketch). Regression gates:

1. `|E_disp_ATV − E_disp_pin| ≤ 1e-4 eV`
2. `E_tot(d3) − E_tot(off) = E_disp` within 1e-8 eV

### Geometry (Å)

| Atom | x | y | z |
| ---- | - | - | - |
| O | 0.000 | 0.000 | 0.000 |
| H | 0.757 | 0.000 | 0.586 |
| H | −0.757 | 0.000 | 0.586 |
| O | 0.000 | 0.000 | 2.900 |
| H | 0.757 | 0.000 | 3.486 |
| H | −0.757 | 0.000 | 3.486 |

Cubic box 20 Å (isolated; D3 path ignores PBC).

### Offline reproduce

```bash
export PATH=/software/sse2/el9_epyc9005/easybuild/prefix/software/Simple-DFTD3/1.2.1-gfbf-2025b/bin:$PATH
## twin: tools/tb_oracle/inputs/dftbplus/dftb2-dispersion-d3/dimer.xyz
s-dftd3 --bj dftb3 --json pin.json dimer.xyz
```

Oracle inputs: `tools/tb_oracle/inputs/dftbplus/dftb2-dispersion-d3/`.

### Perf

`perf_exempt: true` — pure D3 pin is microseconds; fair \(T_{\mathrm{atv}}/T_{\mathrm{oracle}}\)
vs s-dftd3 on a 6-atom cluster is not a product gate. Full DFTB2 SCC wall is
electronics-dominated.


## Reference — DFTB2 Γ-PBC lattice-sum D3(BJ)

### Method

SCC-DFTB2 (ATV static mio-style SK sketch) with the opt-in **Grimme DFT-D3
Becke–Johnson** two-body correction, evaluated as a **lattice sum over
orthorhombic cell images** instead of an isolated cluster
(`DFTB2::d3_periodic = true`).

Damping = published **DFTB3-D3(BJ)** set (`s-dftd3 --bj dftb3`), same as the
molecular sibling `dftb2-dispersion-d3`:

| param | value |
| ----- | ----- |
| \(s_6\) | 1.0 |
| \(s_8\) | 0.5883 |
| \(a_1\) | 0.5719 |
| \(a_2\) | 3.6017 Bohr |

CN form: molecular Grimme (simple-dftd3 path), **not** CP2K tanh. ATM off.

### Why this is not a second molecular pin

The molecular sibling pins the isolated-cluster sum. Here the *same* geometry
is evaluated both ways in one run and the gate is on **all three** of:

1. the cluster sum (must still reproduce the molecular pin),
2. the lattice sum (absolute periodic pin), and
3. **their difference — the image term**, which a cluster-only implementation
   reports as exactly `0`.

The image term is what this feature adds; gate 3 is the discriminating one.

### The cutoff is part of the pinned quantity

A lattice sum is only defined up to its real-space truncation: the
\(C_6/R^6\) tail beyond the cutoff is discarded, and D3 engines disagree on
where to stop. ATV's `DFTB2::d3_cutoff` defaults to **94.2 Bohr** (legacy
`dftd3` `rthr` convention, unchanged); **simple-dftd3 truncates the two-body
term at 60 Bohr** and exposes no CLI flag to change it.

Measured on this geometry (cluster term identical in every row, so the spread
is pure image tail):

| `d3_cutoff` [Bohr] | ATV \(E_{\mathrm{disp}}\) [Ha] |
| ------------------ | ------------------------------ |
| 40.0 | −1.6956613842920e−03 |
| 60.0 | −1.6959658556667e−03 |
| 94.2 (default) | −1.6960673778506e−03 |
| 160.0 | −1.6960985763136e−03 |

Against the oracle's −1.6959579071183e−03, the default cutoff looks 3.0e−6 eV
"wrong" and the matched 60 Bohr cutoff agrees to **2.2e−7 eV**. The
regression therefore sets `d3_cutoff = 60 Bohr` so the comparison is
like-for-like. `d3_cutoff` was added as a **public member** for exactly this
reason — before it, the periodic sum could not be pinned against any external
engine. Default behaviour is bit-identical to the previous hard-coded 94.2
Bohr (gated in `test_dftb2_dispersion_d3.cpp`).

The historical 2.2e−7 eV residual used a common radius for CN and pairs.
The current Grimme path caps CN at 40 Bohr and retains every increment.

### Oracle

```text
oracle: literature
oracle_version: Simple-DFTD3/s-dftd3 1.2.1 (offline)
```

DFTB+ is the family oracle for the electronic DFTB ladder; for this
geometry-only dispersion correction the simple-dftd3 engine is the correct pin
— it is the same D3 model DFTB+ calls. ctest never launches s-dftd3 or DFTB+.

### Hard gates

**Lattice (periodic) — \(E_{\mathrm{disp}} = -1.6959579071183\times10^{-3}\) Ha**
**Cluster (molecular) — \(E_{\mathrm{disp}} = -1.6892886213669\times10^{-3}\) Ha**
**Image term — difference \(= -6.6692857514\times10^{-6}\) Ha**

Conversion: ATV `kHartreeInEv = 27.211386245988`.

1. `|E_disp_cluster − pin_cluster| ≤ 1e-6 eV` (measured 1.5e-12)
2. `|E_disp_lattice − pin_lattice| ≤ 1e-6 eV` (measured 2.2e-7)
3. `|image − pin_image| ≤ 1e-6 eV` (measured 2.2e-7) — **discriminating**
4. `E_disp_lattice < E_disp_cluster` (images must attract)
5. `E_tot(d3 periodic) − E_tot(off) = E_disp_lattice` within 1e-8 eV

### Geometry (Å)

| Atom | x | y | z |
| ---- | - | - | - |
| O | 0.000 | 0.000 | 0.000 |
| H | 0.757 | 0.000 | 0.586 |
| H | −0.757 | 0.000 | 0.586 |
| O | 0.000 | 0.000 | 2.900 |
| H | 0.757 | 0.000 | 3.486 |
| H | −0.757 | 0.000 | 3.486 |

Cubic cell **12 Å** — small enough that the nearest images sit well inside the
D3 cutoff (the 20 Å cell of the molecular sibling would make the image term
~10× smaller and the pin correspondingly less discriminating).

### Offline reproduce

```bash
export PATH=/software/sse2/el9_epyc9005/easybuild/prefix/software/Simple-DFTD3/1.2.1-gfbf-2025b/bin:$PATH
cd tools/tb_oracle/inputs/dftbplus/dftb2-dispersion-d3-periodic
s-dftd3 --bj dftb3 dimer_pbc12.gen   # lattice sum (periodic .gen input)
s-dftd3 --bj dftb3 dimer_mol.xyz     # isolated cluster
```

Oracle inputs: `tools/tb_oracle/inputs/dftbplus/dftb2-dispersion-d3-periodic/`.

### Unit gates (companion, `tests/cpu/semiempirical/test_dftb2_dispersion_d3.cpp`)

The oracle pin fixes the number; these fix the *structure* of the sum:

- `BeyondCutoffBoxEqualsMolecular` — a 120 Å cell (every image past the cutoff)
  collapses onto the cluster sum to 1e-12: no residual image term, no
  double-counted home cell.
- `SupercellEnergyIsExtensive` — \(E(2{\times}2{\times}2) = 8\,E(1{\times}1{\times}1)\)
  to 1e-8 relative. The decisive Bravais-sum identity: a wrong image count, a
  half-counted home cell, or a non-image-aware coordination number all break it.
- `ForcesMatchCentralFDOfEDisp` — periodic analytic \(F_{D3}\) vs central FD of
  the periodic \(E_{\mathrm{disp}}\), < 1e-6 eV/Å.
- `StressTraceMatchesVolumeDerivative` — image-aware virial:
  \(\mathrm{tr}\,\sigma_{D3} = -(3/V)\,\partial E_{\mathrm{disp}}/\partial\ln V\)
  under affine scaling of **cell and positions together**.
- `CutoffTruncatesTheLatticeTail` — monotone, converging tail; default member
  value reproduces the historical 94.2 Bohr result exactly.
- `NonOrthorhombicBoxThrows`, `NonPositiveCutoffThrows`.

### Gaps

1. **Orthorhombic only.** `d3_periodic` reads `box.length(d)` and throws on a
   triclinic cell. General-lattice image enumeration is owed.
The historical comparison isolates pairs. The ATM section below adds
periodic total energies, forces and stress against DFTB+ 26.1.

### Perf

`perf_exempt: true` — the D3 lattice sum is microseconds; DFTB2 wall time is
electronics-dominated.


## spin-dftb2-o2 — collinear spin-polarized SCC-DFTB2 on O₂

```text
oracle: dftb+
oracle_version: 24.1
```

Offline twin: `tools/tb_oracle/inputs/dftbplus/spin-dftb2-o2/`
(`geo.gen`, `dftb_in.hsd`, archived `dftb.out.txt` = DFTB+ 24.1 `detailed.out`
verbatim). SK: DFTB.org mio-1-1 `O-O.skf`. `SpinConstants { ShellResolvedSpin
= No; O = { -0.028 } }` — the published PBE table is
\(\{W_{ss},W_{sp},W_{ps},W_{pp}\}=\{-0.035,-0.030,-0.030,-0.028\}\) Ha
(DFTB+ order, \(l'\) fastest); DFTB+ `ShellResolvedSpin = No` accepts a
single constant and fills \(W_{ll'}\) with it, which is ATV's HOAO collapse
(\(W_{\mathrm{pp}}\) for O). `UnpairedElectrons = 2`. Cluster (`C`) geometry.
ctest never launches DFTB+.

Public API: `cpu::semiempirical::DFTB2` with `multiplicity = 3` and
`d.spin_w_ha = basis_data::kDftbSpinConstantsPbeHa;` (`shell_resolved_spin`
stays default `false`). `sk_set` stays DFTB2's default `MioSketch` (transcribed
mio-1-1).

### Method

Collinear unrestricted SCC-DFTB2:

- Charge SCC: Elstner \(\gamma_{AB}\) + Hubbard \(U\) (Elstner et al.,
  *Phys. Rev. B* **58**, 7260 (1998),
  DOI [10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260)).
- Spin channel: HOAO-collapsed \(W_A\) (Köhler / DFTB+ `ShellResolvedSpin =
  No`). Published PBE constants: DFTB+ manual appendix `app:spinconst`
  (Köhler, PhD thesis, Univ. Paderborn 2004; Köhler et al., *J. Phys. Chem. A*
  **111**, 5622 (2007), DOI 10.1021/jp068802p).
- Energy assembled as \(\mathrm{Tr}(\rho H^0)+E^{(2)}+E_{\mathrm{spin}}+E_{\mathrm{rep}}\)
  [eV], **not** a band sum.

### Geometry

O₂, bond length 1.21 Å (near experimental), isolated cluster:

| Atom | Z | x [Å] | y | z |
|------|---|-------|---|---|
| O    | 8 | 0.00  | 0 | 0 |
| O    | 8 | 1.21  | 0 | 0 |

Charge 0, multiplicity **3** (\(n_\alpha=7\), \(n_\beta=5\)).
`scc_tol = 10^{-10}`, max 80 iterations. Forces off (energy + spin gate).

### Why \(\Delta E_{\mathrm{total}} = \Delta E_{\mathrm{spin}}\) exactly

This is an identity, not an estimate. Four steps, each named in
`src/cpu/semiempirical/dftb2.cpp`:

1. **Total energy is not a band sum.** The assembly is
   \(E=\mathrm{Tr}(\rho H^0)+E^{(2)}+E_{\mathrm{spin}}+E_{\mathrm{rep}}\).
   The spin shift never enters the first term.
2. **The shift is the same constant on both atoms.** O₂ is homonuclear ⇒
   \(\Delta q_A\equiv 0\) ⇒ Coulomb shift vanishes; \(\varepsilon^\sigma_A=\sigma W_A m_A\)
   is one constant \(c\).
3. **`apply_shift` then gives \(H^\sigma=H^0\pm cS\).** Equal on-site shifts
   make `half = ½(ε_a+ε_b)` identically \(c\).
4. **The generalised eigenproblem has the same eigenvectors.**
   \((H^0+cS)C=\varepsilon SC \iff H^0 C=(\varepsilon-c)SC\): eigenvectors
   unchanged, eigenvalues translated by \(c\). Therefore \(\rho^\alpha,\rho^\beta\)
   are unchanged ⇒ \(m_A\) stays self-consistently 1.0, \(\mathrm{Tr}(\rho H^0)\),
   \(E^{(2)}\) and \(E_{\mathrm{rep}}\) are unchanged.

The only term that moves is \(E_{\mathrm{spin}}\). For O₂ triplet,
\(m_A=1\) by symmetry so \(E_{\mathrm{spin}}=W_{\mathrm{pp}}(\mathrm{O},\mathrm{PBE})\).
Sketch \(W=-1\) eV → published \(W=-0.028\) Ha \(=-0.761918814888\) eV ⇒
\(\Delta E_{\mathrm{spin}}=+0.238081185112\) eV. **1e-4 eV is numerical-noise
margin on that equality.** A measured deviation beyond it is an iron-law-9
stop (`path:line` + the measured value) — never a reason to widen the
tolerance.

### Pins (hard-coded gates)

| Quantity | Value | Tol | Unit |
| -------- | ----- | --- | ---- |
| \(E_{\mathrm{spin}}=W_{\mathrm{pp}}(\mathrm{O},\mathrm{PBE})\) | **−0.761918814888** | \(10^{-9}\) | eV |
| Total energy \(E\) | **−177.004501172488** | \(10^{-4}\) | eV |
| \(E-E_{\mathrm{old}}\) vs superseded sketch-W pin −177.2425823576 | **+0.238081185112** | \(10^{-4}\) | eV |
| \(\sum_A m_A\) (Mulliken spin) | 2.0 | 0.25 | e |
| Per-atom \(\lvert m\rvert\) | > 0.3 each | — | e |
| \(\lvert m_0-m_1\rvert\) | < 0.2 | — | e |

Measured ATV (2026-09-04, Release, `OMP_NUM_THREADS=1`):
\(E=-177.004501172479\) eV, \(m=[1,1]\), \(\Delta q=[0,0]\),
\(E-E_{\mathrm{old}}=+0.238081185121\) eV
(\(|\mathrm{shift}-0.238081185112|=9\times10^{-12}\) eV).

### Offline DFTB+ 24.1

From archived `dftb.out.txt` (1 Ha = 27.211386245988 eV):

| Quantity | DFTB+ | Converted |
| -------- | ----- | --------- |
| Total energy | −6.5047954387 H | **−177.004501133607 eV** |
| Energy SPIN | −0.0280000000 H | **−0.761918814888 eV** |
| Energy SCC | 0 (Δq = 0) | 0 |
| Gross atomic spins | 1.000, 1.000 | e |

\(\lvert E_{\mathrm{ATV}}-E_{\mathrm{DFTB+}}\rvert=3.9\times10^{-8}\) eV
(≤ \(10^{-3}\) eV ⇒ `oracle: dftb+`). Spin populations and \(E_{\mathrm{spin}}\)
are bit-identical to the published \(W_{\mathrm{pp}}\).

### Perf

```text
perf_exempt: true
perf_exempt_reason: DFTB+ 24.1 wall is a cold process + I/O (~0.3 s); ATV
  Evaluate+DFTB2 is ~0.02 s. Not a fair kernel-vs-kernel wall.
```

### Units

Public ATV: energy **eV**, positions **Å**, Mulliken populations **e**.


## Reference — collinear spin-DFTB2 analytic nuclear forces (O₂)

```text
oracle: dftb+
oracle_version: 24.1
```

Offline twin: `tools/tb_oracle/inputs/dftbplus/dftb2-spin-analytic-forces/`
(`geo.gen`, `dftb_in.hsd`, archived `dftb.out.txt`). Same spin block as
`spin-dftb2-o2` (PBE \(W_{\mathrm{pp}}(\mathrm{O})=-0.028\) Ha,
`ShellResolvedSpin = No`). Cluster O₂, r = 1.30 Å. ctest never launches DFTB+.

The **module-boundary** gate remains analytic \(F\) vs re-SCC central FD of
the same ATV energy. Absolute \(E\) and \(F_x\) are additionally pinned
against DFTB+ 24.1.

### Method

Collinear unrestricted SCC-DFTB2 (Elstner SCC + Köhler spin channel). Nuclear
forces are the **closed-form** gradient at the SCC density (dual α/β
Hellmann–Feynman + Pulay + spin-dependent Hamiltonian shifts on \(\partial S\)
+ fixed-\(\Delta q\) SCC \(\gamma\) + repulsive). \(W_A\) is
geometry-independent; fixed-\(m\) spin energy contributes no extra nuclear
term. This is the DFTB+ collinear spin force module boundary
(Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020)).

Energy: \(\mathrm{Tr}(\rho H^0)+E^{(2)}+E_{\mathrm{spin}}+E_{\mathrm{rep}}\).

### Hamiltonian / tables

- ATV class: `cpu::semiempirical::DFTB2`, `sk_set = MioSketch` (transcribed
  mio-1-1), `boundary = cluster`, `multiplicity = 3`,
  `spin_w_ha = basis_data::kDftbSpinConstantsPbeHa`.

### Geometry (Å)

O₂ triplet, **stretched** so \(|F|\neq 0\):

| atom | Z | x | y | z |
| ---- | - | - | - | - |
| O | 8 | 0.00 | 0.00 | 0.00 |
| O | 8 | 1.30 | 0.00 | 0.00 |

Isolated cluster. `charge = 0`, `multiplicity = 3`, `scc_tol = 1e-10`.

### Pins (hard-coded gates)

1. **Energy:** finite, \(|E| > 10^{-3}\) eV.
2. **Forces:** all components finite; \(|F|^2 > 10^{-8}\) at off-eq geometry.
3. **Translation:** \(|\sum_i F_i| \le 10^{-6}\) eV/Å per Cartesian.
4. **Action–reaction:** \(F_{0,x}+F_{1,x}=0\) (within \(10^{-6}\)).
5. **FD identity:** analytic \(F\) vs central **re-SCC** FD of the same \(E\)
   (\(h=10^{-4}\) Å) on \(F_{0,x}\) and \(F_{1,x}\) within **0.05 eV/Å**.

Measured ATV (2026-09-04, Release, 1 thread):

```text
E = -176.77425642 eV
F[0] = ( 4.91147291, 0, 0) eV/Å
F[1] = (-4.91147291, 0, 0) eV/Å
F_0_x analytic=4.91147291  fd=4.91147232  |d|=5.9e-07 eV/Å
```

### Offline DFTB+ 24.1

From archived `dftb.out.txt` (1 Ha = 27.211386245988 eV;
1 Ha/Bohr = 51.42206747467393 eV/Å):

| Quantity | DFTB+ | Converted |
| -------- | ----- | --------- |
| Total energy | −6.4963341184 H | **−176.774256878772 eV** |
| Energy SPIN | −0.0280000000 H | −0.761918814888 eV |
| \(F_{0,x}\) | +0.095512870310 Ha/Bohr | **+4.9114692618 eV/Å** |
| \(F_{1,x}\) | −0.095512870310 Ha/Bohr | −4.9114692618 eV/Å |

\(\lvert E_{\mathrm{ATV}}-E_{\mathrm{DFTB+}}\rvert=4.6\times10^{-7}\) eV,
\(\lvert F_{0,x}^{\mathrm{ATV}}-F_{0,x}^{\mathrm{DFTB+}}\rvert=3.6\times10^{-6}\) eV/Å
(both ≤ \(10^{-3}\) ⇒ `oracle: dftb+`).

Homonuclear O₂ has \(\Delta q\equiv 0\), so this gate does not exercise the
charge-dependent \(\gamma\) gradient. That discriminator is the NO doublet in
`dftb2-spin-analytic-stress`.

### Perf

```text
perf_exempt: true
perf_exempt_reason: DFTB+ 24.1 cold wall includes I/O; the analytic path
  replaces 6N re-SCC force evaluations with one post-SCC contraction
```

### Units

Public ATV: energy **eV**, positions **Å**, forces **eV/Å**.


## Reference — collinear spin-DFTB2 analytic cell stress (O₂ triplet, NO doublet)

```text
oracle: dftb+
oracle_version: 24.1 (energy + forces). Cluster DFTB+ has no cell, so it
  cannot report stress; the stress gate is analytic vs strain-FD of the
  same ATV energy.
```

Offline twin: `tools/tb_oracle/inputs/dftbplus/dftb2-spin-analytic-stress/`
(`geo.gen`, `dftb_in.hsd`, archived `dftb.out.txt`). Cluster (`C`) O₂ with
the regression's tilted bond \(|R|=1.30\) Å along
\(\hat u=(0.6,0.7,\sqrt{0.15})\). ATV uses `DftbBoundary::cluster` and a
cubic 20 Å box only to define \(\Omega\) for the intensive virial — that is
still a cluster Hamiltonian. A DFTB+ `S` geometry would add Ewald images ATV
does not use, so the twin stays `C`. **No DFTB+ stress number is claimed
and none is invented.**

Same spin block as `spin-dftb2-o2`. ctest never launches DFTB+.

### Method

Collinear unrestricted SCC-DFTB2:

\[
E = \mathrm{Tr}(\rho^\alpha H^0)+\mathrm{Tr}(\rho^\beta H^0)
  + \tfrac12\sum_{AB}\gamma_{AB}\,\Delta q_A\Delta q_B
  + \tfrac12\sum_A W_A m_A^2
  + E_{\mathrm{rep}}
\]

Intensive cell stress (mechanical / DFTB+ / PW–GPW convention):

\[
\sigma_{\alpha\beta}=-\frac{1}{\Omega}\frac{\partial E}{\partial\varepsilon_{\alpha\beta}},
\qquad \text{Voigt } (xx,yy,zz,xy,xz,yz)\ \ [\mathrm{eV/\AA^3}]
\]

evaluated **closed form** at the SCC density as the pair virial of the same
bond terms as the analytic nuclear force (Hellmann–Feynman, Pulay including
the \(\pm W_A m_A\) half of \(\varepsilon^\sigma_A\), SCC \(\gamma\),
repulsive). \(E_{\mathrm{spin}}\) has no explicit strain dependence; the
implicit \(m_A(\varepsilon)\) response reduces variationally to that Pulay
term. It is included; it is not assumed to be zero.

### Hamiltonian / tables

- ATV class: `cpu::semiempirical::DFTB2` (`sk_set = MioSketch`, transcribed
  mio-1-1), `boundary = cluster`,
  `spin_w_ha = basis_data::kDftbSpinConstantsPbeHa`.

### Geometry (Å)

Both molecules use the tilted bond
\(\hat u = (0.6,\,0.7,\,\sqrt{0.15})\) so all six Voigt components are
non-trivial.

**Case 1 — O₂ triplet (headline).** `charge = 0`, `multiplicity = 3`,
\(r = 1.30\) Å:

| atom | Z | x | y | z |
| ---- | - | - | - | - |
| O | 8 | 0.00 | 0.00 | 0.00 |
| O | 8 | 0.78 | 0.91 | 0.503487835 |

**Case 2 — NO doublet (discriminator).** `charge = 0`, `multiplicity = 2`,
\(r = 1.20\) Å. O₂ is degenerate: \(\Delta q\equiv 0\) and the spin shift is
uniform, so a gate built on O₂ alone would pass an implementation that never
wrote the spin virial. NO restores both \(\Delta q\neq 0\) and
\(W_{\mathrm{N}}m_{\mathrm{N}}\neq W_{\mathrm{O}}m_{\mathrm{O}}\). No DFTB+
twin is archived for NO (this spec's twin is O₂).

Isolated cluster, cubic 20 Å box (\(\Omega=8000\) Å³; every lattice image is
beyond the SK cutoff). `scc_tol = 1e-12`, `max_scc = 200`,
forces and stress requested by Evaluate.

### Pins (hard-coded gates)

Per case:

1. **Energy:** finite, \(|E| > 10^{-3}\) eV.
2. **Translation:** \(|\sum_i F_i|\le 10^{-6}\) eV/Å per Cartesian.
3. **Stress:** all six Voigt components finite.
4. **Strain-FD identity:** analytic \(\sigma_v\) vs central affine strain-FD of
   the same converged \(E\) (\(h=2\times10^{-4}\)), **all six** components,
   within **1×10⁻⁸ eV/Å³**.

One-thread internal consistency replay. For shear, change only Fᵢⱼ and
keep Fⱼᵢ fixed. The table gives the analytic tensor entries and the largest
absolute residual across all six components in eV/Å³.

| Molecule | xy | xz | yz | Max strain-FD error |
| --- | ---: | ---: | ---: | ---: |
| O₂ triplet | −3.35208026e−4 | −1.85465015e−4 | −2.16375851e−4 | 5.730e−11 |
| NO doublet | −3.12236134e−4 | −1.72755049e−4 | −2.01547558e−4 | 8.687e−11 |

### Offline DFTB+ 24.1 (O₂ only)

From archived `dftb.out.txt`. Same \(|R|=1.30\) Å as the linear force twin,
so the energy is identical (orientation does not enter a cluster Hamiltonian):

| Quantity | DFTB+ | Converted |
| -------- | ----- | --------- |
| Total energy | −6.4963341184 H | **−176.774256878772 eV** |
| Energy SPIN | −0.0280000000 H | −0.761918814888 eV |
| \(F_1\) | (0.057307719745, 0.066859006948, 0.036991973513) Ha/Bohr | (2.94688143, 3.43802837, 1.90220376) eV/Å |
| \(F_2\) | opposite | opposite |

\(\lvert E_{\mathrm{ATV}}-E_{\mathrm{DFTB+}}\rvert=4.6\times10^{-7}\) eV
(≤ \(10^{-3}\) ⇒ energy/forces `oracle: dftb+`). The DFTB+ force lies along
\(\hat u\) with magnitude 4.91146906 eV/Å, matching the linear 1.30 Å twin.
**No stress tensor is present in `detailed.out` or `results.tag`.**

### Gaps (still open)

1. **D3 dispersion is absent from the stress** unless `d3 = true` (the
   closed-shell D3 virial lives on `dftb2-analytic-stress`).
2. **No periodic open-shell stress twin.** This geometry is a molecule in a
   20 Å box without image interactions.
3. **Cluster DFTB+ cannot pin \(\sigma\).** Closing an absolute stress pin
   would need a periodic Hamiltonian ATV actually uses, not a dummy `S` box.

### Citations

- M. Elstner et al., Phys. Rev. B **58**, 7260 (1998). DOI 10.1103/PhysRevB.58.7260.
- C. Köhler, G. Seifert, U. Gerstmann, M. Elstner, H. Overhof, Th. Frauenheim,
  Phys. Chem. Chem. Phys. **3**, 5109 (2001). DOI 10.1039/b105782k.
- C. Köhler, Th. Frauenheim, B. Hourahine, G. Seifert, M. Sternberg,
  J. Phys. Chem. A **111**, 5622 (2007). DOI 10.1021/jp068802p.
- B. Hourahine et al., J. Chem. Phys. **152**, 124101 (2020). DOI 10.1063/1.5143190.

### Perf

```text
perf_exempt: true
perf_exempt_reason: DFTB+ 24.1 cluster run has no stress to wall-clock
  against; analytic virial replaces 12 multi-SCC strain evaluations
```

### Units

Public ATV: energy **eV**, positions **Å**, forces **eV/Å**, stress
**eV/Å³** Voigt \((xx,yy,zz,xy,xz,yz)\).


## dftb-plus-u

**oracle:** literature (formula)
**oracle_version:** Dudarev PRB 57 1505 (1998); design [dftb-plus-u.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/dftb-plus-u.md)

### Method

SCC-DFTB2 (MioSketch) water + oxygen \(U_{\mathrm{eff}}=4\) eV. Energy-only.

### Gates

- \(E_U = \tfrac12 U n(1-n/N)\) on O with \(n=n_{\mathrm{val}}-\Delta q\), \(N=2n_{\mathrm{AO}}\)
- \(E(U)-E(0)=E_U\)
- Nuclear forces: central FD of \(E_{\mathrm{SCC}}+E_U\) matches independent energy FD (tol 5e-4 eV/Å)

### Gaps

- No absolute DFTB+ +U pin (Dudarev shell details differ by engine).
- Stress / multi-k / shell-resolved \(U_\ell\) still open.
- Forces are re-SCC FD, not analytic \(\partial n/\partial R\).

### Repeated Frame evaluation checks

The existing `h2o_dftb2_mio` section additionally compares retained-workspace
and fresh-object results after geometry displacement, O-to-C substitution
(same atom and AO counts), an H2 solve (different sizes), and return to the
externally pinned water. Energy, charges and every force component must agree
within 1e-10 in their native eV, e and eV/Å units. Unsupported-element rejection
must leave the method retryable. These are internal consistency checks that
supplement the unchanged DFTB+ oracle; they are not new external evidence.

## Polar multi-k SCC-DFTB2

DFTB+ 26.1 (conda nompi 101), mio-1-1, neutral restricted water in the
24-atom 7 Å cube of `dftb2-ewald-gamma`. The processed input selects
Relatively Robust diagonalization and the banner reports six Anderson
vectors. Both calculations start from neutral atoms with mixing 0.3,
200 iterations at most and SCC and Ewald tolerances of 1e-11. No D3 or
third-order term enters. The three fractional x coordinates are −1/3, 0,
1/3 with equal weights. At zero temperature each point has 32 occupied
bands. The highest occupied and lowest empty levels over the entire mesh
are −0.264175354232343 and 0.332203636659019 Ha.

Run from the repository root with DFTB+ on PATH, `MIO` set to the
mio-1-1 directory and `TMPDIR` set to a writable scratch directory.

```sh
I=tools/tb_oracle/inputs/dftbplus
R=regressions/semiempirical/dftb2
python tools/tb_oracle/pin_dftb2_k.py --executable "$(command -v dftb+)" \
  --sk-dir "$MIO" --input "$I/dftb2-kpoints/polar.hsd" \
  --geometry "$I/dftb2-ewald-gamma/geo.gen" --scratch "$TMPDIR" \
  --output "$R/dftb2-k-pin.json"
python "$R/dftb2_k.py"
```

The [tagged pin](dftb2-k-pin.json) records input and ordered SKF hashes,
forces in atom-major xyz triples and the full column-major stress tensor
in native and electronic units. Conversion uses 27.211386245988 eV/Ha
and 0.529177210903 Å/bohr. Regenerating the tables in scratch with
`tools/gen_dftb_mio_tables.py` reproduced both checked-in headers.

| DFTB+ output | Ha |
| --- | ---: |
| results.tag mermin_energy (zero temperature) | −32.6358422295459 |
| detailed.out Energy SCC | 0.1379630988 |
| detailed.out Repulsive energy | 0.6186556656 |

The total is −888.0665083712996 eV. Absolute bounds are 1e-6 eV for
both public solves, 1e-5 eV/Å per force and 1e-5 eV/Å³ per stress entry.
The SCC and repulsive diagnostics use 1e-3 eV. Require max |Δq| above
0.1 e and SCC residual at most 1e-11 e. Compare all entries for folded
and full meshes within 1e-10 in their respective units, and repeat with
the real-space cutoff raised from 10 to 14 Å within 1e-7.
Γ alone and a DFTB+ mesh with weights (1/4, 1/2, 1/4) must miss the
energy bound. The latter gives −888.0647309533357 eV.

At fixed fractional coordinates and k points, differentiate the two DFTB+
energy pairs at h = ±1e-4 using −[E(h)−E(−h)]/(2hΩ). Simple xy shear
adds hy to x. Symmetric shear adds hy/2 to x and hx/2 to y. Both recover
the printed xy stress (0.00016365765 eV/Å³) within the stress bound.
The analytic kernel varies xy and yx together by the full step, so its
combined bond, self-image and Ewald derivative needs a factor of 1/2
for shear only.

DFTB+ 26.1 source under `src/dftbp` uses `readKPoints` in
`dftbplus/parser.F90`, `unpackHS_cmplx_kpts` in `dftb/sparse2dense.F90`,
`getDensityMatrix_cmplx` and `getEDensityMatrix_cmplx` in
`dftb/densitymatrix.F90`, and `addStress` in `dftb/coulomb.F90`.
For each k, Atomiverse tests that S − 1e-12 I is positive definite and
caches the Cholesky factor of the unshifted overlap S = LL†. LAPACK
ZHEGST reduces H to L⁻¹ H L⁻†. For its eigenvectors Y, solving L†C = Y
gives HC = SC diag(ε) and C†SC = I without forming an inverse or
diagonalizing S. The restricted occupied columns
give P = 2CC† and W = 2C diag(ε) C†. BLAS forms these products.
Only diag(PS) enters the Mulliken populations, so contracting rows with
conjugated overlap rows takes quadratic work. Diagonalization remains
cubic per k and iteration, with quadratic storage per k.
As in the restricted Γ solve, the restricted mesh retains the eigenpairs
that produced the accepted Mulliken populations. The band sum and Pulay
density W use those eigenpairs, so P, W and the reported charges all
describe the same iterate. This saves one diagonalization per k after
convergence without changing the charge residual or mixing rule.

The CPU Anderson mixer divides its residual Gram block by the largest
absolute entry before solving the constrained Pulay system. This positive
scalar leaves the minimum of the squared residual under Σ c = 1 unchanged.
It keeps the pivot test relative to the residual scale as charges converge.
The SCC stopping decision still uses the original charge residual in e.

## Molecular shell spin

DFTB+ 26.1 (conda nompi 101), mio-1-1 and the PBE spin matrices in the
input decks. Run from the repository root with the offline DFTB+ environment
and the Python package available.

```bash
for name in o2 no o2-stretched; do
  bash tools/tb_oracle/run_dftbplus_pin.sh tools/tb_oracle/inputs/dftbplus/shell-spin-$name mio
done
python benchmarks/compare/dftb2-shell-spin-dftbplus/run.py
```

All three cases converged at SCC tolerance 1e-10 within 100 iterations.
[shell-spin.json](shell-spin.json) records the final SCC row and the
`results.tag` arrays in printed order. At zero temperature the total energy
is `extrapolated0_energy` in this release. Convert Ha to eV by multiplying
by 27.211386245988 and Ha/bohr to eV/Å by multiplying by that factor
and 1.8897261245650618. Each force on atom two is opposite to atom one's.

| Molecule | Bond (Å) | Total (Ha) | First Fx (Ha/bohr) | Atomic spins (e) |
|---|---:|---:|---:|---|
| O₂ triplet | 1.21 | -6.50479665490979 | -0.00848167163347602 | 1, 1 |
| NO doublet | 1.20 | -5.61667150394443 | 0.0963792001711212 | 0.681176609220274, 0.318823390779725 |
| O₂ triplet | 1.30 | -6.49633528327569 | 0.0955135156934253 | 1, 1 |

Absolute gates are 1e-3 eV for energy, 1e-3 eV/Å per Cartesian component,
1e-5 e per spin and 1e-10 e for the spin sum. Replacing every W entry
with its element's pp value must fail the NO spin gate.

DFTB+ 26.1 `dftb/spin.F90` (`getSpinShift`, `Spin_getOrbitalEquiv`) groups
Mulliken spin by shell. As in `dftb/hamiltonian.F90` (`getSccHamiltonian`),
each AO pair adds half its overlap times the sum of endpoint potentials
\(V_A\pm (W_A m_A)_l\). The same factor multiplies the overlap derivative
in the force. W is constant. The energy adds half the quadratic form
\(m_A^T W_A m_A\) to the ordinary SCC functional, following
`dftb/getenergies.F90` (`calcEnergies`). The shell contraction takes linear
time in atom count for mio. The two dense generalized eigensolves dominate
at cubic cost in AO count. The force calculation reuses their densities.

For five alternating fresh energy and force calculations, append `--side 5`
to the Python command. This places 125 parallel triplet O₂ molecules on a
6 Å grid in vacuum with fixed total spin imbalance 250. Set the same thread
count in `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS`. Timing includes
the public Python forces call and the DFTB+ executable invocation respectively.

## Polar Γ-point mechanical shear

Use the polar multi-k settings above with one Γ point of weight one.
The neutral restricted 24-atom cell has 48 orbitals, 32 doubly occupied,
and a gap from −0.264170366829758 to 0.332308321314944 Ha. DFTB+ 26.1
prints −32.6355809497209 Ha for `mermin_energy` at zero temperature.
The unstrained `results.tag` forces and Fortran-order stress, unit conversions,
input hashes and six deformed energies are in `dftb2-gamma-shear.json`.
From the repository root with `MIO` pointing to mio-1-1, run

```sh
I=tools/tb_oracle/inputs/dftbplus/dftb2-ewald-gamma
R=regressions/semiempirical/dftb2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/tb_oracle/pin_dftb2_k.py \
    --gamma --executable "$(command -v dftb+)" --sk-dir "$MIO" \
    --input "$I/shear.hsd" --geometry "$I/geo.gen" --scratch "${TMPDIR:-/tmp}" \
    --output "$R/dftb2-gamma-shear.json"
python "$R/dftb2_gamma_shear.py"
python "$R/dftb2_k.py"
```

DFTB+ 26.1 `src/dftbp/dftb/stress.F90` (`getBlockStress`) contracts the
image bond derivatives with the density and energy-weighted density from
`dftb/densitymatrix.F90`. The electronic term includes the SCC overlap
shift. `dftbplus/main.F90` (`getStress`) adds repulsion and electrostatics
(`TCoulomb.addStress` in `dftb/coulomb.F90`). The Γ contraction in Atomiverse
already includes the bond and Ewald derivatives for a symmetric deformation.
For i ≠ j this gives −Ω(σᵢⱼ + σⱼᵢ). Symmetry permits dividing the three
shears by two once after contraction, with constant work and no extra SCC
solve. D3 uses the same paired deformation independently of the k mesh.

For each of xy, xz and yz, add h times coordinate j to coordinate i of every
position and lattice vector. With h = 1e−4 and Ω = 343 Å³, compare
−[E(+h)−E(−h)]/(2hΩ) to the printed σᵢⱼ. The three DFTB+ values are
0.00012572156, −0.00257693888 and −0.00068726711 eV/Å³. Doubling any
one must fail the absolute 1e−5 eV/Å³ bound. Apply that bound to all nine
entries, 1e−5 eV/Å to each force component and 1e−6 eV to each energy
from `forces`, `stress` and simultaneous `Evaluate` as applicable. Require
SCC residual ≤ 1e−11 e and maximum absolute charge transfer above 0.1 e.

## Displaced diamond multi-k SCC-DFTB2

The [DFTB+ 26.1 pin](dftb2-carbon-energy.json) uses mio-1-1 C-C,
the 4×4×4 conventional diamond cell (512 atoms, 3.567 Å lattice constant)
and a +0.01 Å x displacement of the second fcc sublattice. The four
representatives (−¼, ±¼, ±¼) have equal weights. Each has 1024 doubly
occupied bands out of 2048 at zero temperature, with a common gap.
The SCC and Ewald tolerances are 1e-11.

DFTB+ 26.1 reads Cartesian GEN lengths with 0.529177249 Å/bohr
(`common/constants.F90`, `type/typegeometryhsd.F90`). Multiply positions
and cell vectors by 0.529177249 / 0.529177210903 when writing GEN so
both solvers see the same Bohr coordinates. The public Frame stays in Å.
The tagged Mermin energy is −888.66746067778 Ha (−24181.873516744425 eV
at 27.211386245988 eV/Ha). Without scaling, DFTB+ gives
−24181.873532405283 eV. The increase agrees with the first-order
prediction −V tr(σ) ΔL/L of +1.5661e-5 eV from the tagged stress.

From the repository root with mio-1-1 in `$MIO` and writable `$TMPDIR`,
regenerate the pin and replay the public client with

```sh
I=tools/tb_oracle/inputs/dftbplus/dftb2-kpoints
R=regressions/semiempirical/dftb2
python tools/tb_oracle/pin_dftb2_k.py --executable "$(command -v dftb+)" \
  --sk-dir "$MIO" --input "$I/diamond.hsd" --geometry "$I/diamond.gen" \
  --scratch "$TMPDIR" --output "$R/dftb2-carbon-energy.json"
python "$R/dftb2_carbon.py"
```

The client checks total energy within 1e-6 eV, each force within
1e-5 eV/Å and all nine mechanical stress entries within 1e-5 eV/Å³.
It checks the neutral populations and SCC residual within 1e-11 e and
requires the unscaled control to miss the energy bound.

## Restricted molecular Fermi filling

Reproduce `fermi.jsonl` with DFTB+ 26.1 and the original licensed mio-1-1
and 3ob-3-1 directories. The pin records SHA-256 digests for each ordered
pair and the HSD template. Positions in the record are Å. The deck supplies
Bohr directly using 0.529177210903 Å per Bohr to avoid the independent
GenFormat conversion. The width is kBT in Ha, with SCC tolerance 1e-12 e
and a 200 iteration limit.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/tb_oracle/pin_dftb2_fermi.py --executable "$(command -v dftb+)" \
  --mio-dir "$SK_MIO" --threeob-dir "$SK_3OB" --scratch "$TMPDIR" \
  --output regressions/semiempirical/dftb2/fermi.jsonl
python regressions/semiempirical/dftb2/fermi.py
PYTHONPATH=. python benchmarks/compare/dftb2-fermi/time_forces.py --mio-dir "$SK_MIO"
```

DFTB+ `dftb/etemp.F90` (`Efilling`, `electronCount`, `electronFill`) and
`dftbplus/main.F90` (`getFillingsAndBandEnergies`, `getMullikenPopulation`)
define the spin factors. Each SCC diagonalization uses the same factored
overlap. A bracketed Newton solve enforces Σn = N with n = 2f, summing
deviations from integer filling. P = C diag(n) Cᵀ supplies diag(PS) in
quadratic time. As in `dftb/densitymatrix.F90`, the gradient also uses
W = C diag(nε) Cᵀ. The density products cost O(M²a) for M basis functions
and a active columns. W uses signed weights and is formed once after SCC.
At fixed N, the occupation term in dU cancels T dS. The Frame publishes
F = Tr(PH⁰) + ΔqᵀγΔq/2 + Erep − TS, plus optional molecular dispersion.

The stretched H₂ and asymmetric water pins exercise fractional occupations.
Ethylene checks the carbon p shell used in the timing deck. That deck
builds a planar all-trans C₂₅₆H₂₅₈ chain with alternating 1.34 and 1.46 Å
bonds, 1.09 Å C–H distances and 120° angles. Adjust its length with
`--double-bonds`. Both programs use the same coordinates and kBT = 0.01 Ha.
The short H₂ bond controls zero temperature. Compare `results.tag` Mermin
energy and `detailed.out` total energy and TS to 1e-8 Ha each, S/kB to
1e-8 divided by the positive width (exact zero at 0 K), every tagged
occupation, gross charge and electron count to 1e-8 e and every signed
force component to 1e-7 Ha/Bohr. Substituting U for F must fail on stretched H₂.

## DFTB2 Axilrod–Teller–Muto dispersion

Use DFTB+ 26.1 with simple-dftd3 1.7.0 and set `MIO` to the mio-1-1
directory. Generate the paired reference from the repository root with

```sh
python tools/tb_oracle/pin_dftb2_atm.py --executable "$(command -v dftb+)" \
  --sk-dir "$MIO" --input tools/tb_oracle/inputs/dftbplus/dftb2-atm \
  --scratch "${TMPDIR:-/tmp}" --output regressions/semiempirical/dftb2/atm.jsonl
python regressions/semiempirical/dftb2/atm.py
```

The water dimer, nonplanar trimer and two orthorhombic cells use
`Dispersion = DftD3`, rational BJ damping and matched `Cutoff` and
`CutoffCN` of 40 Bohr. The dimer also checks the default pair cutoff.
The GEN writer corrects for the DFTB+ length constant as in the diamond
case. Each record pairs `Threebody = No` and `Yes` with input hashes,
SCC results, tagged Mermin energy at zero temperature, Cartesian forces
and periodic stress (Fortran order), and the printed dispersion energy
from `detailed.out`. Units are eV and Å.

DFTB+ `src/dftbp/extlibs/sdftd3.F90` (`TSDFTD3_init`, `updateCoords`,
`addGradients`, `getStress`) selects the simple-dftd3 `get_dispersion`
path. For each ordered triple, use `damping/atm.f90`'s `triple_scale`
weights 1, 1/2 and 1/6 for three, two and one distinct atom indices.
Keep different images of a repeated index. With squared edges x,y,z,
P = xyz and R the product of the three reference radii, the energy is

\[
 w\sqrt{C_{6,ij} C_{6,ik} C_{6,jk}}
 \frac{1+3(y+z-x)(x+z-y)(x+y-z)/(8P)}
 {P^{3/2}[1+6((4/3)^6 R^2/P)^{8/3}]} .
\]

Each edge contributes its squared-distance derivative to the image
virial and forces, and its logarithmic derivative of √C6 to the existing
coordination chain. CP2K uses a different coordination function and
ties s9 to s6. DFTB2 keeps s9 at one independently of BJ scaling.
For N atoms and T threads, setup reserves O(N² M + TN)
storage, where M bounds the images per pair in the 80 Bohr bounding box.
Testing closing edges costs O(Σ mᵢ²) for mᵢ actual images at anchor i.

Absolute gates for totals and on-minus-off differences are 1e-6 eV
for energy and dispersion, 1e-8 eV for additive accounting, 1e-5 and
1e-6 eV/Å for total and difference forces, and 1e-5 and 1e-8 eV/Å³ for
total and difference stress on all nine entries. Tagged stress has
sufficient digits to use the analytic strain gate of 1e-8 eV/Å³ on
the difference. The client also differentiates the ATM energy under
xx strain at that tolerance and requires SCC residual at most 1e-11 e.

For the 24-atom water cell the nearest image crosses the cutoff at
9.85e-7 xx strain. Use ±2e-7 so the finite difference keeps the same
neighbors. The analytic comparison checks every tensor component.

The independent simple-dftd3 1.7.0 check uses the original water dimer
decks and an idealized benzene lattice constructed for this case. Each
planar regular hexagon has a 1.40 Å C–C side and radial 1.08 Å C–H bonds,
with one ring per 8 × 8.5 × 4.2 Å cell. This is a synthetic geometry,
not a measured crystal structure.

```sh
bash tools/tb_oracle/pin_atm.sh regressions/semiempirical/dftb2/atm-d3.jsonl
python regressions/semiempirical/dftb2/atm_d3.py
```

The JSON records retain the printed gradient and virial. At 60 Bohr
pair and 40 Bohr CN and ATM cutoffs, compare the dispersion energy,
negative force increment and −V times the mechanical stress increment
with 1e-7 Ha, 1e-6 Ha/Bohr and 1e-5 Ha absolute limits. Apply the same
checks to the difference between enabled and disabled triples.
