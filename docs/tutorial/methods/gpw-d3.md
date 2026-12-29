# GPW DFT-D3 dispersion

Grimme's DFT-D3 London correction on the GPW path, on top of PBE: two-body
zero ("original") damping, two-body Becke–Johnson (rational) damping, and the
optional Axilrod–Teller–Muto (ATM) three-body C9 term. D3 is geometry-only —
it never enters the Kohn–Sham potential — so it is reported on
`GpwResult::e_disp` [Hartree], folded into `energy_ha`, and its exact gradient
and strain derivative are added to the analytic ionic forces and cell stress.

`GpwDft::set_dispersion` takes a `gpw::D3` value: `damping` (zero or
Becke–Johnson), `three_body` (the C9 term) and `cutoff_bohr` (pair /
triple hard cutoff, default `kD3CutoffBohr`). Energies come from `gpw.build(frame)` +
`gpw.calc_energy(frame)`; forces from `GpwDft::calc_forces(frame)` or
`cpu::gpw::GPWEvaluator(std::move(dft), /*compute_forces=*/true)`; stress from
`GPWEvaluator` with `set_compute_stress(true)` on a
`cpu::Evaluate` driver (`last_stress_ha_bohr3()` [Ha/Bohr³], Frame `kStress`
= σ·Ω [eV]), or `GpwDft::calc_stress`. `gpw_stress_fd` converges the SCF at every
strained cell instead and serves as a check.

The sections cover the CPU backend only: dispersion energy
([gpw-d3-atm](#gpw-d3-atm), [gpw-pbe-d3bj-ice](#gpw-pbe-d3bj-ice)), analytic
ionic forces ([gpw-d3-forces](#gpw-d3-forces),
[gpw-d3bj-forces](#gpw-d3bj-forces), [gpw-d3-atm-forces](#gpw-d3-atm-forces))
and analytic cell stress ([gpw-d3-stress](#gpw-d3-stress),
[gpw-d3bj-stress](#gpw-d3bj-stress), [gpw-d3-atm-stress](#gpw-d3-atm-stress)),
so the forces are compared for both damping functions, isolated and
periodic. They need a CPU build with `-DATV_BUILD_GPW=ON`.

Record of the comparison with the reference program: [`regressions/gpw/d3/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/d3).

## Method

### Two-body zero damping

DFT-D3 zero damping (Grimme et al., *J. Chem. Phys.* **132**, 154104
(2010)), matching CP2K `qs_dispersion_d3`:

\[
E_{\mathrm{disp}}^{(2)} = -\sum_{A<B}\sum_{n=6,8}
  s_n\,\frac{C_n^{AB}}{R_{AB}^{n}}\,f_{d,n}(R_{AB}),
\quad
f_{d,n}(R)=\frac{1}{1+6\bigl(R/(s_{r,n} R_0^{AB})\bigr)^{-\alpha_n}},
\]

with \(\alpha_6=14\), \(\alpha_8=16\),
\(C_8^{AB}=3\,C_6^{AB}\,r_{2r4}^{A} r_{2r4}^{B}\), and CN-interpolated
reference \(C_6\) (\(k_3=-4\)). The coordination-number dependence of
\(C_6\) makes the gradient non-trivial.

**PBE-D3 (zero) parameters** (CP2K `REFERENCE_FUNCTIONAL PBE`):

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| \(s_6\) | 1.0 | dimensionless |
| \(s_8\) | 0.722 | dimensionless |
| \(s_{r,6}\) | 1.217 | dimensionless |
| \(s_{r,8}\) | 1.0 | dimensionless |

### Two-body Becke–Johnson damping

DFT-D3(BJ) (Grimme, Ehrlich, Goerigk, *J. Comput. Chem.* **32**, 1456
(2011)), periodic lattice sum over image vectors \(\mathbf{T}\):

\[
E_{\mathrm{disp}} = -\sum_{A<B,\,T}\left[
  \frac{s_6\,C_6^{AB}}{R_{AB,T}^6 + f^6}
  + \frac{s_8\,C_8^{AB}}{R_{AB,T}^8 + f^8}
\right],
\quad
f = a_1\sqrt{C_8^{AB}/C_6^{AB}} + a_2.
\]

**PBE-D3(BJ) parameters** (CP2K `REFERENCE_FUNCTIONAL PBE`):

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| \(s_6\) | 1.0 | dimensionless |
| \(s_8\) | 0.7875 | dimensionless |
| \(a_1\) | 0.4289 | dimensionless |
| \(a_2\) | 4.4407 | Bohr |

### Three-body ATM / C9

CP2K `CALCULATE_C9_TERM`:

\[
C_9^{ABC} = -\sqrt{C_6^{AB}\,C_6^{BC}\,C_6^{CA}},
\quad
E_9 \;\text{contrib.}\; \propto -s_9\,f_d\,C_9\,\mathrm{ang}\big/
  (R_{AB}^{2} R_{BC}^{2} R_{CA}^{2})^{3/2},
\]

with \(s_9 = s_6\), zero damping of the mean leg length with
\(s_r = 4/3\) and \(\alpha = 16\), the angle factor in CP2K's
\(s_1\cdot s_2\cdot s_3\) form, and half-neighbor-list triple enumeration. A smooth fifth-order cutoff zeroes each term over
\([r_{\mathrm{cut}}-1,\, r_{\mathrm{cut}}]\). In periodic cells the triple
loop covers CP2K's `doabc` lattice-image classes (AB home + C off-home; B and
C off-home with `fac0 = 1/3`) on `pbc()`-wrapped coordinates
(`accumulate_atm_c9`).

### Coordination numbers and pair cutoff

- **CN form (CP2K parity).** The GPW path uses CP2K coordination numbers
  (`cnparam_d3`, including the long-range
  \(\tfrac12(1-\tanh(R-2 r_{\mathrm{cov}}))\) factor) so \(E_{\mathrm{disp}}\)
  matches offline `TYPE DFTD3` / `TYPE DFTD3(BJ)`. Molecular `cpu::scf::D3BJ`
  keeps the original Grimme CN (as PySCF and simple-dftd3 do); the two
  energies differ.
- **Pair / triple cutoff.** `kD3CutoffBohr` = 2 × `R_CUTOFF 20` Å =
  75.589 Bohr (≈ 75.59; CP2K prints `Cutoff Radius [Bohr]: 37.79` for
  `R_CUTOFF 20`). A periodic D3-zero CP2K run fixes the convention: 75.589
  Bohr reproduces CP2K's `E_disp` to 6.7e−11 Ha, a 40 Bohr cutoff misses by
  3.9e−7. Energy, force and stress all fold the one configured value, so they
  differentiate the same functional; `D3::cutoff_bohr` matches any CP2K D3 input
  (e.g. `R_CUTOFF 10.0` → 37.79 Bohr). The convention matters for a periodic
  cell, not for an isolated dimer. The CP2K runs use
  `LONG_RANGE_CORRECTION .FALSE.`.

### Electronic host

Γ-RKS GPW Kohn–Sham (VandeVondele et al., *Comput. Phys. Commun.* **167**,
103 (2005)), PBE XC, `DZVP-MOLOPT-SR-GTH` + GTH-PBE PPs. Energy-only sections
run a short SCF, since `e_disp` does not depend on the density.

**Martyna–Tuckerman placement.** With `set_nonperiodic(true)` the collocation
does not wrap, so a Gaussian near a cell face is clipped: the energy stays
plausible while the forces gain a boundary term. `GpwDft::build` throws on an
off-centre nonperiodic system; at CP2K's origin-based coordinates
`max|F_atv − F_cp2k|` is **31.9 Ha/Bohr** versus 7.5e−3 with the dimer
centred. The isolated runs therefore put the dimer at the cell centre
(E_disp is translation invariant).

### Reference as a difference of two CP2K runs

Because D3 never enters the KS potential, two CP2K runs on the same geometry
that differ only in the dispersion block converge to the same density, so

\[
F_A(\mathrm{D3}) - F_A(\mathrm{plain}) = -\nabla_A E_{\mathrm{disp}},
\]

and the `STRESS_TENSOR NUMERICAL` difference is the strain derivative of
\(E_{\mathrm{disp}}\) alone: the much larger electronic force / stress (and
CP2K's FD truncation) cancels. ATV isolates its own dispersion term the same
way — the run with D3 minus a run without. The "wiring" rows below compare
that difference with the D3 kernel alone.

### Analytic fixed-\(P\) cell stress

One SCF at the unstrained cell → \(P\), \(W\). Central FD of the
non-self-consistent Lagrangian under orthorhombic diagonal strain at fixed
fractional coordinates, with the geometry-only dispersion rebuilt at each
strained cell (Γ + multi-k, `src/cpu/gpw/internal/gpw_stress.cpp`):

\[
E_L[P,W;\varepsilon]
  = \mathrm{Tr}(P\,T) + \mathrm{Tr}(P\,V_{\mathrm{pp}})
  + E_{\mathrm{es}}[\rho_P] + E_{\mathrm{xc}}[\rho_P]
  + E_{\mathrm{disp}}^{\mathrm{D3}}(\{\mathbf{R}\},\mathbf{h})
  - \mathrm{Tr}(W\,S),
\qquad
\sigma_{aa} = -\Omega^{-1}\,\partial E_L/\partial\varepsilon_{aa}.
\]

Sign matches CP2K `STRESS_TENSOR`; Voigt order xx,yy,zz,xy,xz,yz;
off-diagonals ~0 (orthorhombic); \(h = 2\times10^{-3}\) (`set_stress_strain`).

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);  // CP2K EPS_SCF
dft.set_mixing(0.3);
dft.set_dispersion(ATV::gpw::D3{});  // zero damping, two-body

cpu::gpw::GPWEvaluator eval(std::move(dft));
eval.set_compute_stress(true);  // analytic fixed-P

cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(eval);
driver.build();
driver.run(frame);

const double e_disp = eval.last_result().e_disp;   // [Ha]
const auto& san = eval.last_stress_ha_bohr3();     // [Ha/Bohr³] Voigt
// frame.meta.get(kStress)                          // [eV] (σ·Ω)
```

## Common setup

| Item | Value |
| ---- | ----- |
| System | Water dimer (ice-relevant H-bond pair; not bulk ice Ih) |
| Geometry [Å] | O (0,0,0); H (0.758602, 0, ±0.504284); O (3,0,0); H (3.758602, 0, ±0.504284) (isolated runs translated to the cell centre) |
| Cells | ABC **12.0 12.0 12.0 Å** PERIODIC XYZ; 12 Å **PERIODIC NONE** (MT, `set_nonperiodic(true)`); compressed 6 Å PERIODIC XYZ for the ATM image triples |
| Basis / PP | `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q6` (O) / `GTH-PBE-q1` (H) |
| XC + disp | PBE + `TYPE DFTD3` / `TYPE DFTD3(BJ)`, `REFERENCE_FUNCTIONAL PBE`; `R_CUTOFF 20.0` Å (`cutoff_bohr` = 2× ≈ 75.59 Bohr) unless stated |
| Occupations | RKS, 16 valence e⁻ → `n_occ = 8` |

As an evaluator of a driver:

```cpp
// kinds = {O, H} Kind{Element, GaussianBasis, GthPotential}
ATV::cpu::gpw::GpwDft dft{kinds, 300.0, ATV::cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_dispersion(ATV::gpw::D3{.damping = ATV::pw::D3Damping::bj});
ATV::cpu::gpw::GPWEvaluator eval(std::move(dft));
// add to Evaluate, MD or Minimize
// eval.last_result().e_disp  [Hartree]
```

| Path | Role |
| ---- | ---- |
| `gpw.h` | `GpwDft`, `GpwResult::e_disp`, `set_dispersion`, `GpwDft::calc_stress` / `gpw_stress_fd` |
| `gpw_evaluator.h` | `GPWEvaluator` (`compute_forces()`, `set_compute_stress`, `last_stress_ha_bohr3`) |
| `core/gpw/dispersion.h` | `D3`, `kD3CutoffBohr` |
| `internal/dftd3.h` | `dftd3_pbe(..., calculate_c9)`, `dftd3_pbe_bj` (private) |
| `core/dispersion/dftd3_parameters.h` | In-tree D3 tables shared with PW (`dispersion::D3Params{}`) |
| `src/cpu/gpw/internal/dftd3.cpp` | `accumulate_atm_c9` (image triples, wrapped coordinates) |
| `src/cpu/gpw/internal/gpw_stress.cpp` | Fixed-\(P\)+Pulay Lagrangian; D3 / D3(BJ) / ATM rebuilt under strain |

## Oracle

**CP2K 2026.1** (git:5e54ba2), 2 ranks × 2 OMP. The linked record has the
inputs. The reference values are CP2K's printed `Dispersion energy` line,
differences of `FORCES|` tables (`ENERGY_FORCE`), and differences of
`STRESS_TENSOR NUMERICAL` diagonals (bar; converted at
1 Ha/Bohr³ = 2.94210107994716×10⁸ bar). CP2K's numerical stress uses the
`&NUMERICAL_STRESS` default `DX 0.001` Bohr.

D3 costs \(O(N^2)\), and \(O(N^3)\) with ATM: microseconds for this 6-atom cell.
The time ratios below compare whole force and stress calculations,
\(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\).

## Limitations

- **PBE parameters only.**
- **Orthorhombic diagonal stress only.**
- The comparisons cover Γ RKS water-dimer cells. D3(BJ) with ATM is not
  compared.
- DFT-D4 and its ATM: [gpw-d4-atm](gpw-d4.md#gpw-d4-atm),
  [gpw-d4-atm-stress](gpw-d4.md#gpw-d4-atm-stress).

## References

- S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**,
  154104 (2010) (DFT-D3, zero damping, ATM)
- S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456 (2011)
  (D3(BJ) damping)
- B. M. Axilrod, E. Teller, *J. Chem. Phys.* **11**, 299 (1943); Y. Muto,
  *Proc. Phys.-Math. Soc. Jpn.* **17**, 629 (1943) (three-body ATM /
  triple-dipole term)
- J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005)
  (Quickstep GPW)
- Nielsen & Martin, *Phys. Rev. B* **32**, 3780 (1985) (stress context)
- Coverage: [DFT roadmap](../../roadmap/dft.md)
- Tutorial: [GPW](../ch09-gpw.md)
- Related: [gpw-d4-stress](gpw-d4.md#gpw-d4-stress),
  [gpw-d4-atm-forces](gpw-d4.md#gpw-d4-atm-forces),
  [gpw-mbd-stress](gpw-mbd.md#gpw-mbd-stress),
  [gpw-stress-water](gpw-rks.md#gpw-stress-water)

## gpw-d3-forces — D3 zero-damping ionic forces, isolated water dimer {#gpw-d3-forces}

D3 zero damping contributes to the **ionic forces** as the exact gradient of
the same additive \(E_{\mathrm{disp}}\) the SCF converged, including the CN
dependence of \(C_6\). It is compared with two CP2K `ENERGY_FORCE` runs (with
and without `&VDW_POTENTIAL`) on the isolated (MT) water dimer.

```cpp
cpu::gpw::GpwDft m{{O, H}, 300.0, cpu::xc::XCType::PBE};  // CP2K CUTOFF 300
m.set_max_iter(120);
m.set_convergence(1e-7);  // CP2K EPS_SCF 1e-7
m.set_mixing(0.4);
m.set_nonperiodic(true);  // CP2K PERIODIC NONE + PSOLVER MT
m.set_dispersion(ATV::gpw::D3{});
cpu::gpw::GPWEvaluator eval(std::move(m), /*compute_forces=*/true);
// without dispersion: the same method, no set_dispersion, GpwDft::calc_forces(frame)
```

### Validation

| Quantity | Tol | Measured |
| ---- | --- | -------- |
| \(E_{\mathrm{disp}}\) vs CP2K | 1e−8 Ha | **6.4e−11** |
| \(F_{\mathrm{disp}}\) vs CP2K difference | 5e−6 Ha/Bohr | **7.8e−07** |
| Total \(F\) vs CP2K | 1e−2 Ha/Bohr | **7.5e−03** |
| \(\lvert\sum_A F_A\rvert\) | 1e−3 Ha/Bohr | **2.2e−04** |
| Wiring \((F_{d3}-F_{plain})\) vs standalone | 1e−7 Ha/Bohr | **9.1e−11** |

Analytic vs multi-SCF energy FD agreed to **2.4e−6 Ha/Bohr** on cheap MT H₂
.

### Performance

CP2K `ENERGY_FORCE` 12.3 s vs Atomiverse 17.8 s on the same host → ratio
**1.4**. The Atomiverse time includes the extra SCF without D3.

## gpw-d3-stress — D3 zero-damping cell stress, periodic water dimer {#gpw-d3-stress}

Fixed-\(P\) orthorhombic cell stress on Γ-point GPW PBE with two-body D3 zero
damping (`CALCULATE_C9_TERM .FALSE.`) on the 12 Å periodic water dimer (same
cell as the [gpw-d4-stress](gpw-d4.md#gpw-d4-stress) dimer). Lattice sums run
to `kD3CutoffBohr` = 75.589 Bohr. The reference is the difference of two CP2K
`STRESS_TENSOR NUMERICAL` runs ([`water_dimer_d3_stress.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d3-stress/water_dimer_d3_stress.inp) −
[`water_dimer_plain_stress.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d3-stress/water_dimer_plain_stress.inp)); the analytic stress is also
compared with `gpw_stress_fd` of the same method. Subtracting a run without
dispersion isolates ATV's dispersion stress (snippet in [Method](#method)).

### Validation

CP2K printed (Hartree): total (plain) −34.338293290245112, total (D3)
−34.339114184921726, `Dispersion energy` **−0.00082089467662**. The stress
reference is σ_num(D3) − σ_num(plain).

ATV: 11 SCF iters, E_tot = −34.331152296855 Ha (single 200 Ry grid vs CP2K
NGRIDS 4 / REL_CUTOFF 40; \(E_{\mathrm{disp}}\) does not depend on the grid).

| Quantity | CP2K | Tol | ATV measured |
| ---- | -------- | --- | ------------ |
| \(E_{\mathrm{disp}}\) [Ha] | **−0.00082089467662** | 1×10⁻⁸ | −8.20894731919×10⁻⁴ (\|Δ\| = 5.53×10⁻¹¹) |
| Δσ_xx [Ha/Bohr³] | **−1.70641140246×10⁻⁸** | 2×10⁻⁹ | \|Δ\| = 2.27×10⁻¹⁰ |
| Δσ_yy [Ha/Bohr³] | **−9.03962616420×10⁻¹⁰** | 2×10⁻⁹ | \|Δ\| = 2.26×10⁻¹² |
| Δσ_zz [Ha/Bohr³] | **+3.74278507120×10⁻⁹** | 2×10⁻⁹ | \|Δ\| = 1.92×10⁻¹¹ |
| max\|σ_an − σ_fd\| diag (own multi-SCF FD, with D3) | — | 2×10⁻⁵ | 7.39×10⁻⁷ (xx; yy 2.46×10⁻⁸, zz 1.24×10⁻⁹) |
| max\|σ_tot − σ_cp2k\| diag (single grid vs multigrid) | (1.85034×10⁻⁵, −3.62033×10⁻⁷, 4.35412×10⁻⁵) | 1×10⁻⁴ | 4.02×10⁻⁵ |
| off-diagonal | 0 (orthorhombic) | 1×10⁻⁸ | ~0 |

Analytic diagonals [Ha/Bohr³]: xx −2.16997707×10⁻⁵,
yy +2.00723305×10⁻⁵, zz +5.82684354×10⁻⁵.

The Δσ residual (2.27×10⁻¹⁰ on xx) is the SCF noise of two runs converged to
`tol = 1e−7`; the xx signal, 1.71×10⁻⁸, is 75× larger.

### Performance

Same observable (this cell's stress). CP2K uses NUMERICAL strain-FD (many
SCFs); ATV runs one SCF + fixed-\(P\) analytic stress. ATV: single 200 Ry
grid, OMP 8; CP2K: NGRIDS 4, 2 ranks × 2 OMP.

| Run | Wall [s] |
| --- | -------: |
| CP2K NUMERICAL stress, D3 | 33.6 |
| CP2K NUMERICAL stress, plain | 38.9 |
| ATV analytic stress (one SCF, OMP 8) | **18.5** |

**Ratio (ATV / CP2K with D3) = 18.5 / 33.6 ≈ 0.55.**

## gpw-d3-atm — D3 + ATM dispersion energy, isolated water dimer {#gpw-d3-atm}

D3 zero damping with the ATM three-body C9 term on the isolated water dimer
in a 12 Å cubic box (`PERIODIC NONE` / MT), with the **dispersion energy**
compared with CP2K `TYPE DFTD3` with `CALCULATE_C9_TERM .TRUE.`.

```cpp
GpwDft gpw{{O, H}, 200.0, cpu::xc::XCType::PBE};  // e_disp is geometry-only; SCF only needs to run
gpw.set_max_iter(8);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_nonperiodic(true);  // isolated / MT, CP2K PERIODIC NONE
gpw.set_dispersion(ATV::gpw::D3{.three_body = true});  // zero damping and the C9 term

gpw.build(frame);
const auto& res = gpw.calc_energy(frame);
// res.e_disp [Ha]; res.energy_ha includes it
```

### Validation

CP2K prints `Dispersion energy: -0.00081414118193`; ATV agrees within
10⁻⁹ Ha. Without the ATM term the energy is −0.00081399213205 Ha, so ATM is
attractive here and small (≈ −1.49×10⁻⁷ Ha). A unit test compares the virial
of the ATM term with its strain derivative.

## gpw-d3-atm-forces — ATM (C9) ionic forces, isolated and periodic {#gpw-d3-atm-forces}

The ATM term contributes its **analytic gradient** to the GPW ionic forces:
the explicit-geometry legs of every ABC triple *and* the CN chain
\(\partial C_6/\partial \mathrm{CN}\) folded into `dEdCN`. It is compared
in both boundary conditions:

- **isolated** water dimer (12 Å, MT) — home-cell triples;
- **periodic 6 Å cell** — the lattice-image triple classes of CP2K's
  `doabc` (AB home + C off-home; B and C off-home with `fac0 = 1/3`), which
  only a compressed periodic cell makes measurable.

Per boundary condition two CP2K `ENERGY_FORCE` runs differ only in
`CALCULATE_C9_TERM`, so

\[
F_A(\mathrm{C9}) - F_A(\mathrm{two\text{-}body}) = -\nabla_A E_{\mathrm{ATM}} .
\]

The electronic force cancels to ~2e−15 Ha/Bohr (the symmetry-zero
y-components of the printed tables differ only in the 15th digit), leaving
the pure ATM gradient at 4.6e−7 (iso) / 6.9e−7 (per) Ha/Bohr — ~500× above
the `FORCES|` print resolution. ATV takes the same difference (cutoff 300 Ry,
`tol = 1e-7`).

### Validation

| Quantity | Tol | Measured |
| ---- | --- | -------- |
| Iso / per \(E_{\mathrm{disp}}\)(ATM) vs CP2K | 1e−9 Ha | 6.4e−11 / 2.8e−10 |
| Iso ATM force vs CP2K diff | 1e−8 Ha/Bohr | **5.0e−10** (signal 4.6e−7) |
| Per ATM force vs CP2K diff | 1e−8 Ha/Bohr | **9.8e−10** (signal 6.9e−7) |
| Wiring | 1e−7 Ha/Bohr | 2.2e−17 |
| Analytic vs FD iso / per | 1e−7 Ha/Bohr | 4.1e−14 / 2.2e−13 |

### Image-triple bookkeeping

- **Half neighbor list.** The triple loop's AB pairs replicate CP2K's
  *half* list (`iatom ≤ jatom`, one orientation per off-home image), as the
  two-body loop does. Taking both orientations gives every lattice-image
  triple class 6 anchored representatives against `fac0 = 1/3` and inflates
  the periodic ATM energy 8× (+6.25e−6 vs +7.85e−7 Ha) on this cell.
- **pbc anchoring.** CP2K's `doabc` runs on `pbc()`-wrapped coordinates, and
  the sharp `r < r_cut` tests over a finite image window make the per-atom
  force split depend on the wrap while the energy is invariant (4e−19). With
  raw coordinates the two molecules' ATM forces come out exactly *swapped*
  relative to CP2K (1.8e−7 err, each value matching the other molecule to
  ~1e−10); `accumulate_atm_c9` wraps first.

### Performance

CP2K: 2 ranks × 2 OMP. The ATV time covers both cells, the CP2K time only the
isolated one.

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | -----------------------: | ----: |
| water dimer iso 12 Å + per 6 Å, PBE-D3(ATM) forces | 10.5 | 34.5 | 3.3 |

## gpw-d3-atm-stress — ATM (C9) cell stress, periodic 6 Å water dimer {#gpw-d3-atm-stress}

The **three-body ATM contribution to the fixed-\(P\) cell stress** on
Γ-point GPW PBE (D3 zero damping + C9) on the periodic **6 Å** cell of
[gpw-d3-atm-forces](#gpw-d3-atm-forces). The reference is the difference of two
CP2K `STRESS_TENSOR NUMERICAL` runs (`CALCULATE_C9_TERM` `.TRUE.` −
`.FALSE.`, otherwise identical): the electronic **and two-body dispersion**
stress cancel exactly, isolating
\(-\Omega^{-1}\partial E_{\mathrm{ATM}}/\partial\varepsilon\). The fixed-\(P\)
path rebuilds \(E_{\mathrm{disp}}^{\mathrm{D3+ATM}}\) at each strained cell.
CP2K uses `R_CUTOFF 10.0`, matched through `D3::cutoff_bohr`.

**ATM strain-FD is step-locked.** The triple sum applies sharp `r < r_cut` and
empirical-scaling tests, so its included boundary set jumps (~5e−11 Ha) at
discrete strains. The ATM-only FD therefore uses **exactly CP2K's
cell-perturbation step** (`DX 0.001` Bohr ⇒ ε = DX/L): at h = 1e−4 the xx/zz
parity degrades to 1.6e−10 Ha/Bohr³; at the CP2K step it is 1.1e−13.

```cpp
cpu::gpw::GpwDft dft{{O, H}, 150.0, cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-6);
dft.set_mixing(0.3);
dft.set_dispersion(ATV::gpw::D3{.three_body = true, .cutoff_bohr = 2.0 * 10.0 * ATV::units::kAngstromInBohr});  // CP2K R_CUTOFF 10.0
cpu::gpw::GPWEvaluator eval(std::move(dft));
eval.set_compute_stress(true);
// … cpu::Evaluate as in Method; eval.last_stress_ha_bohr3() [Ha/Bohr³]
```

### Validation

Two CP2K runs (2 ranks × 2 OMP, `EPS_SCF 1e-8`, CUTOFF 300, 6 Å cell):
[`water_dimer_d3_atm_per6_stress.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d3-atm-stress/water_dimer_d3_atm_per6_stress.inp) and
[`water_dimer_d3_per6_stress.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d3-atm-stress/water_dimer_d3_per6_stress.inp).

| Quantity | CP2K | ATV | Tol |
| -------- | -------: | --: | --- |
| \(E_{\mathrm{disp}}\)(C9) [Ha] | −0.00195809486938 | \|d\| = 2.8e−10 | 1e−9 Ha |
| \(E_{\mathrm{disp}}\)(2b) [Ha] | −0.00195887984277 | \|d\| = 2.8e−10 | 1e−9 Ha |
| \(\Delta\sigma_{xx}\) [Ha/Bohr³] | −1.7148335571e−08 | \|d\| = 1.1e−13 | 5e−12 |
| \(\Delta\sigma_{yy}\) [Ha/Bohr³] | +4.3332828109e−08 | \|d\| = 1.1e−14 | 5e−12 |
| \(\Delta\sigma_{zz}\) [Ha/Bohr³] | +9.0917867267e−09 | \|d\| = 3.7e−14 | 5e−12 |
| \(\lvert\sigma_{\mathrm{an}}-\sigma_{\mathrm{fd}}\rvert\) (xx, own multi-SCF FD) | — | 2.4e−7 | 2e−5 Ha/Bohr³ |

### Performance

| System | \(T\) [s] |
| ---- | --------: |
| CP2K numerical-stress C9 run (18 perturbed SCFs + ref, 2×2 cores) | 54.5 |
| ATV analytic stress (1 SCF + 7 fixed-\(P\) evals, OMP 8) | 40.8 |

Ratio \(T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\) ≈ **0.75**, on a loaded machine.

## gpw-d3bj-forces — D3(BJ) ionic forces, periodic water dimer {#gpw-d3bj-forces}

The BJ sibling of [gpw-d3-forces](#gpw-d3-forces), on the **periodic** 12 Å
cell, so the dispersion lattice sum and its gradient are both exercised
(CUTOFF 300 Ry, `tol = 1e-7` = CP2K EPS_SCF, PERIODIC XYZ).

### Validation

| Quantity | Tol | Measured |
| ---- | --- | -------- |
| \(E_{\mathrm{disp}}\) vs CP2K | 1e−8 Ha | **8.9e−11** |
| \(F_{\mathrm{disp}}\) vs CP2K difference | 5e−6 Ha/Bohr | **1.21e−06** |
| Total \(F\) vs CP2K | 1e−2 Ha/Bohr | **4.30e−03** |
| \(\lvert\sum_A F_A\rvert\) | 3e−3 Ha/Bohr | **1.34e−03** |
| Wiring | 1e−7 Ha/Bohr | **5.9e−12** |
| Time | — | **32.2 s** (CP2K 11.9 s → ratio 2.7) |

Analytic vs FD forces agreed to **2.4e−6 Ha/Bohr** on MT H₂.

**Reading the tolerances.** CP2K's own force error limits the total-force
comparison: its `FORCES| Sum` here is 5.43e−3
Ha/Bohr, i.e. its force field is not translation invariant at `CUTOFF 300`.
Atomiverse's own net force is 1.34e−3 — 4× tighter — and both shrink with
cutoff. The dispersion rows and the net force are the meaningful checks.

## gpw-d3bj-stress — D3(BJ) cell stress, periodic water dimer {#gpw-d3bj-stress}

Fixed-\(P\) orthorhombic cell stress on Γ-point GPW PBE with two-body D3(BJ)
(ATM off), compared with CP2K `STRESS_TENSOR NUMERICAL`. All geometry-only
dispersion models share this stress code (`gpw_stress.cpp`). Same construction
as [gpw-d3bj-forces](#gpw-d3bj-forces) (D3BJ − plain); pair cutoff 2 × `R_CUTOFF 20 Å` = 75.589 Bohr.

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-6);
dft.set_mixing(0.4);
dft.set_dispersion(ATV::gpw::D3{.damping = ATV::pw::D3Damping::bj});
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);
eval.set_compute_stress(true);  // analytic fixed-P
```

### Validation

Two CP2K runs (2 ranks × 2 OMP, `EPS_SCF 1e-8`, CUTOFF 300):
[`water_dimer_d3bj_stress.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d3bj-stress/water_dimer_d3bj_stress.inp) and
[`water_dimer_plain_stress.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d3bj-stress/water_dimer_plain_stress.inp), both
`STRESS_TENSOR NUMERICAL`.

| Quantity | CP2K | ATV | Tol |
| -------- | -------: | --: | --- |
| \(E_{\mathrm{disp}}\) [Ha] | −0.00137627769481 | \|d\| = 7.6e−12 | 1e−8 Ha |
| \(\Delta\sigma_{xx}\) [Ha/Bohr³] | −1.1485894562e−07 | \|d\| = 3.9e−14 | 1e−10 |
| \(\Delta\sigma_{yy}\) [Ha/Bohr³] | −8.9319862445e−10 | \|d\| = 2.7e−14 | 1e−10 |
| \(\Delta\sigma_{zz}\) [Ha/Bohr³] | +9.6563695465e−10 | \|d\| = 3.2e−14 | 1e−10 |
| \(\lvert\sigma_{\mathrm{an}}-\sigma_{\mathrm{fd}}\rvert\) (own multi-SCF FD) | — | xx 7.4e−7, yy 2.5e−8, zz 1.2e−9 | 2e−5 Ha/Bohr³ |

### Performance

| System | \(T\) [s] |
| ---- | --------: |
| CP2K numerical-stress D3BJ run (18 perturbed SCFs + ref, 2×2 cores) | 83.8 |
| ATV analytic stress (1 SCF + 7 fixed-\(P\) evals, OMP 8) | 28.4 |

Ratio \(T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\) ≈ **0.37**.

## gpw-pbe-d3bj-ice — D3(BJ) dispersion energy, periodic water dimer {#gpw-pbe-d3bj-ice}

D3(BJ) on Γ-point GPW PBE for the periodic 12 Å water-dimer cell
(ice-relevant H-bonded pair), with the **dispersion energy** compared with CP2K
`TYPE DFTD3(BJ)`; three-body ATM off (`CALCULATE_C9_TERM .FALSE.`). D4 and TS
use the same cell ([gpw-d4-water](gpw-d4.md#gpw-d4-water),
[gpw-ts-ice](gpw-tkatchenko-scheffler.md#gpw-ts-ice)).

```cpp
frame.box = cpu::Box::cubic(12.0);   // Å
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};  // e_disp is geometry-only; SCF only needs to run
gpw.set_max_iter(8);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::D3{.damping = ATV::pw::D3Damping::bj});

gpw.build(frame);
const auto& res = gpw.calc_energy(frame);
// res.e_disp [Ha]; res.energy_ha includes it
```

### Validation

CP2K prints `Dispersion energy: -0.00137627769481`; ATV agrees within
10⁻⁸ Ha.
