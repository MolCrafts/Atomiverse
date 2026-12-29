# GPW DFT-D4 dispersion

Grimme / Caldeweyher DFT-D4 London correction on the Γ-point GPW path, on top
of PBE: two-body Becke–Johnson (rational) damping with EEQ2019 charges and
periodic lattice sums, plus the optional Axilrod–Teller–Muto (ATM) three-body
term at \(s_9 = 1\) (dftd4 `pbe-D4-ATM`). D4 is geometry-only — it never
enters the Kohn–Sham potential — so it is reported on `GpwResult::e_disp`
[Hartree], folded into `energy_ha`, and its analytic gradient and strain
derivative are added to the ionic forces and cell stress.

`GpwDft::set_dispersion` takes a `gpw::D4` value; its `three_body` adds the
ATM term (\(s_9 = 1\), default off). Energies come from
`gpw.build(frame)` + `gpw.calc_energy(frame)`; forces from `GpwDft::calc_forces(frame)` or
`cpu::gpw::GPWEvaluator(std::move(dft), /*compute_forces=*/true)`; stress from
`GPWEvaluator` with `set_compute_stress(true)` on a
`cpu::Evaluate` driver (`last_stress_ha_bohr3()` [Ha/Bohr³], Frame `kStress`
= σ·Ω [eV]) or `GpwDft::calc_stress`. `gpw_stress_fd` converges the SCF at every
strained cell instead and serves as a check. The standalone kernel is `cpu::scf::dftd4` /
`cpu::scf::dftd4_energy` (`D4Result`).

The sections cover the CPU backend only, on one periodic water-dimer cell:
two-body energy ([gpw-d4-water](#gpw-d4-water)), forces
([gpw-d4-forces](#gpw-d4-forces)) and stress
([gpw-d4-stress](#gpw-d4-stress)); ATM energy ([gpw-d4-atm](#gpw-d4-atm)),
forces ([gpw-d4-atm-forces](#gpw-d4-atm-forces)) and stress
([gpw-d4-atm-stress](#gpw-d4-atm-stress)). With k points the same term is added
([gpw-d4-kpoint-forces](#gpw-d4-kpoint-forces)). They need a CPU build with
`-DATV_BUILD_GPW=ON`.

Record of the comparison with the reference program: [`regressions/gpw/d4/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/d4).

## Method

### Two-body D4 with BJ damping

Caldeweyher et al., *J. Chem. Phys.* **150**, 154122 (2019), with
**periodic** lattice sums over image vectors \(\mathbf{T}\):

\[
E_{\mathrm{disp}}^{(2)} = -\sum_{A\le B}\sum_{\mathbf{T}}{}^{\prime}
\left[
  \frac{s_6\,C_6^{AB}}{R_{AB,T}^6 + f^6}
  + \frac{s_8\,C_8^{AB}}{R_{AB,T}^8 + f^8}
\right],
\quad
f = a_1\sqrt{3\,r_4^{A} r_4^{B}} + a_2,
\]

where the prime excludes the singular \(R=0\) self term and
\(C_8^{AB} = 3\,C_6^{AB}\,r_4^{A} r_4^{B}\).

**Charge / CN model (periodic).** Partial charges from **EEQ2019**;
coordination numbers are EN-weighted erf CNs; \(C_6\) from reference
polarizability interpolation (in-tree tables). Periodic EEQ uses an
**Ewald-split A-matrix** (multicharge-style). Default cutoffs match dftd4:
CN **30 Bohr**, two-body disp **60 Bohr**, three-body **40 Bohr**.

### Three-body ATM

\[
E_{\mathrm{disp}} = E_{\mathrm{disp}}^{(2)} + s_9\, E_{\mathrm{ATM}},
\]

with \(s_9 = 1\) for `pbe-D4-ATM` (`D4::three_body`) and \(s_9 = 0\) for the two-body
model (dftd4 flag `--mbdscale 0.0`). ATM C9 triples run over atoms
\(A,B,C\) and lattice images (dftd4 / simple-dftd4 `disp.f90` form; cutoff
**disp3 = 40 Bohr**; damping exponent **alp = 16**). ATM reweights C6 with
**neutral-charge** partial charges (\(q = 0\)), matching simple-dftd4; CN and
two-body \(C_6\) still use EEQ2019. The dispersion
term of the method passes \(s_9\) into `dftd4_energy`.

**PBE-D4 parameters** (SAW190103 BJ set; dftd4 `pbe-D4` / `pbe-D4-ATM`):

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| \(s_6\) | 1.0 | dimensionless |
| \(s_8\) | 0.95948085 | dimensionless |
| \(s_9\) | 0 (two-body) / **1.0** (ATM on) | dimensionless |
| \(a_1\) | 0.38574991 | dimensionless |
| \(a_2\) | 4.80688534 | Bohr |
| alp (ATM) | 16 | dimensionless |

### Forces

The ionic force on atom \(A\):

\[
\mathbf{F}_A = \mathbf{F}_A^{\mathrm{elec}} + \mathbf{F}_A^{\mathrm{D4}},
\qquad
\mathbf{F}_A^{\mathrm{D4}} = -\frac{\partial E_{\mathrm{disp}}}{\partial\mathbf{R}_A}
\quad[\mathrm{Ha/Bohr}],
\]

where \(\mathbf{F}_A^{\mathrm{elec}}\) is the GPW analytic electronic force
(Hellmann–Feynman + Pulay + grid/core terms, see
[gpw-forces-water](gpw-rks.md#gpw-forces-water)). `cpu::scf::dftd4` returns the **analytic** gradient: for the
two-body term the BJ pair + CN\(_\mathrm{d4}\) weight chain + EEQ
charge-response adjoint; for ATM closed-form damped Axilrod–Teller triple
derivatives plus the C9 → neutral-C6 → CN\(_\mathrm{d4}\) chain (the
neutral-charge reweight is geometry-independent, so the ATM leg has **no EEQ
adjoint**). dftd4 prints the **gradient** \(g = +\partial E/\partial
R\); the comparison is \(F_{\mathrm{ATV}} \stackrel{?}{=} -g_{\mathrm{dftd4}}\).
Because D4 does not change the SCF density,

\[
\mathbf{F}^{\mathrm{d4\,on}} - \mathbf{F}^{\mathrm{plain}}
\;\approx\;
\mathbf{F}^{\mathrm{D4\,standalone}}
\]

within the SCF residual (tol \(1\times 10^{-7}\) Ha/Bohr). The "wiring" rows
below measure this difference.

### Analytic fixed-\(P\) cell stress

One SCF at the unstrained cell → density matrix \(P\) and energy-weighted
\(W = \sum_i 2\varepsilon_i c_i c_i^\top\). Then central FD of the
non-self-consistent Lagrangian under orthorhombic diagonal strain at
**fixed fractional coordinates** (`scale_axis` convention: cell row \(a\)
**and** Cartesian \(a\)-components scaled by \(1 \pm h\)):

\[
E_L[P,W;\varepsilon]
  = \mathrm{Tr}(P\,T) + \mathrm{Tr}(P\,V_{\mathrm{pp}})
  + E_{\mathrm{es}}[\rho_P] + E_{\mathrm{xc}}[\rho_P]
  + E_{\mathrm{disp}}^{\mathrm{D4}}(\{\mathbf{R}\},\mathbf{h})
  - \mathrm{Tr}(W\,S),
\qquad
\sigma_{aa} = -\Omega^{-1}\frac{\partial E_L}{\partial\varepsilon_{aa}},
\quad a\in\{x,y,z\}.
\]

The \(-\mathrm{Tr}(W\,S)\) term is the Pulay contribution; D4 (with
\(s_9 = 1\) when `D4::three_body`) is rebuilt from the strained positions / cell.
\(E\) in Hartree, \(\Omega\) in Bohr³; sign matches CP2K `STRESS_TENSOR`;
Voigt order \((\sigma_{xx},\sigma_{yy},\sigma_{zz},\sigma_{xy},\sigma_{xz},\sigma_{yz})\);
off-diagonals ~0 on the orthorhombic cell; default \(h = 2\times 10^{-3}\)
(`set_stress_strain`).

### Electronic host and molecular D4

Γ-RKS GPW (VandeVondele et al., *Comput. Phys. Commun.* **167**, 103
(2005)), PBE XC, GTH PBE PPs. Energy-only sections run a short SCF, since
`e_disp` does not depend on the density.
Non-periodic `cpu::scf::D4` ([dft-d4-h2o-pbe](scf-dispersion.md#dft-d4-h2o-pbe),
default `s9 = 0`) is the isolated-molecule model; GPW `D4` adds
periodic lattice CN/EEQ/dispersion on the same in-tree parameter tables.

## Common setup

| Item | Value |
| ---- | ----- |
| System | Water dimer (ice-relevant H-bond pair; not bulk ice Ih), **6 atoms**, order **O H H O H H** — the cell of [gpw-pbe-d3bj-ice](gpw-d3.md#gpw-pbe-d3bj-ice) |
| Geometry [Å] | O (0,0,0); H (0.758602, 0, ±0.504284); O (3,0,0); H (3.758602, 0, ±0.504284) |
| Cell | ABC **12.0 12.0 12.0 Å** (12 × 12 × 12 Å), PERIODIC XYZ (Ω = 11661.119488 Bohr³) |
| Basis / PP | `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q6` (O) / `GTH-PBE-q1` (H) (E_disp / F_D4 are basis-independent) |
| Occupations | RKS, 16 valence e⁻ → `n_occ = 8` |
| Grid | CUTOFF **200** Ry |

**Atom order.** POSCAR / dftd4 JSON is **O O H H H H**; the force
tables use **O H H O H H**. Gradients below are already remapped.

As an evaluator of a driver:

```cpp
// kinds = {O, H} Kind{Element, GaussianBasis, GthPotential}
ATV::cpu::gpw::GpwDft dft{kinds, 300.0, ATV::cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_dispersion(ATV::gpw::D4{.three_body = true});  // optional, s9 = 1
ATV::cpu::gpw::GPWEvaluator eval(std::move(dft));
// add to Evaluate, MD or Minimize
// eval.last_result().e_disp  [Hartree]
```

| Path | Role |
| ---- | ---- |
| `gpw.h` | `set_dispersion`, `GpwResult::e_disp`, `GpwDft::calc_stress` / `gpw_stress_fd` |
| `gpw_evaluator.h` | `GPWEvaluator` (`compute_forces()`, `set_compute_stress`, `last_stress_ha_bohr3`) |
| `dftd4.h` / tables | `dftd4` / `dftd4_energy(..., s9)` / `D4Result`, molecular `D4`, shared parameter tables |
| `src/cpu/gpw/internal/gpw_forces.cpp` | Adds the D4 forces |
| `src/cpu/gpw/internal/gpw_stress.cpp` | Fixed-\(P\)+Pulay + D4 rebuild; multi-SCF FD |

## Oracle

The reference is **dftd4 3.7.0**, the library that CP2K calls for `TYPE DFTD4`.
Its inputs and outputs are in
[`gpw-d4-atm`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d4-atm/README.md), with
the matching CP2K input
[`water_dimer_d4.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-d4-water/water_dimer_d4.inp).

| Quantity | dftd4 3.7.0 [Ha] | Command |
| -------- | ---------------: | ------- |
| \(E_{\mathrm{disp}}\) two-body, periodic | −0.00099458842745846774 (`Dispersion energy: -9.9458842745847E-04 Eh`) | `dftd4 -f pbe --mbdscale 0.0 --json pin.json POSCAR` |
| \(E_{\mathrm{disp}}\) two-body, isolated nuclei | −9.8816586433966×10⁻⁴ | the same without a cell |
| \(E_{\mathrm{disp}}\) D4+ATM, periodic | −0.00099554475834240288 (`Dispersion energy: -9.9554475834240E-04 Eh`) | `dftd4 -f pbe --json pin_periodic_atm.json POSCAR` |
| \(E_{\mathrm{disp}}\) D4+ATM, isolated nuclei | −9.8819741533958208×10⁻⁴ | the same without a cell |

With `--grad` dftd4 also writes the gradient:

```bash
dftd4 -f pbe --mbdscale 0.0 --grad pin_grad.txt --json pin.json POSCAR   # two-body + gradient
# remap O O H H H H → O H H O H H before comparing to ATV
```

D4 costs \(O(N^2 \times N_{\mathrm{images}})\) for the two-body energy and forces
and \(O(N^3 \times N_{\mathrm{images}}^2)\) with ATM: micro- to milliseconds on this
6-atom cell. The times below are those of the SCF, forces and stress.

## Limitations

- **PBE SAW190103 parameters only.**
- **Orthorhombic diagonal stress only.**
- The comparisons cover one Γ-RKS water-dimer cell and the dispersion term;
  total energies, forces and stresses are not compared with CP2K.
- D3 C9 / ATM is `D3::three_body` ([gpw-d3-atm](gpw-d3.md#gpw-d3-atm)).
- Frame forces are eV/Å; the tables convert to Ha/Bohr
  (`units::kEvPerAngstromInHartreePerBohr`).

## References

- E. Caldeweyher, C. Bannwarth, S. Grimme, *J. Chem. Phys.* **150**, 154122
  (2019) (DFT-D4) and follow-ons (periodic D4 / EEQ2019; ATM via \(s_9\))
- B. M. Axilrod, E. Teller, *J. Chem. Phys.* **11**, 299 (1943); Y. Muto,
  *Proc. Phys. Math. Soc. Jpn.* **17**, 629 (1943) (three-body dispersion)
- J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005)
  (Quickstep GPW)
- Nielsen & Martin, *Phys. Rev. B* **32**, 3780 (1985) (stress context)
- Coverage: [DFT roadmap](../../roadmap/dft.md)
- Tutorial: [GPW](../ch09-gpw.md)
- Related: [gpw-pbe-d3bj-ice](gpw-d3.md#gpw-pbe-d3bj-ice),
  [gpw-d3-atm-forces](gpw-d3.md#gpw-d3-atm-forces),
  [gpw-d3-atm-stress](gpw-d3.md#gpw-d3-atm-stress),
  [gpw-forces-water](gpw-rks.md#gpw-forces-water),
  [gpw-analytic-stress](gpw-rks.md#gpw-analytic-stress),
  [gpw-stress-water](gpw-rks.md#gpw-stress-water)

## gpw-d4-water — two-body D4 dispersion energy {#gpw-d4-water}

The periodic two-body (\(s_9 = 0\)) **dispersion energy** of the
water-dimer cell, compared with dftd4 3.7.0 (`-f pbe --mbdscale 0.0`).

```cpp
frame.box = ATV::cpu::Box::cubic(12.0); // Å
GpwDft gpw{{O, H}, 200.0, cpu::xc::XCType::PBE};  // e_disp is geometry-only; SCF only needs to run
gpw.set_max_iter(8);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::D4{});

gpw.build(frame);
const auto& res = gpw.calc_energy(frame);
// res.e_disp [Ha]; res.energy_ha includes it
```

### Validation

dftd4 gives \(E_{\mathrm{disp}} =\) −0.00099458842745846774 Ha; ATV agrees
within 10⁻⁸ Ha.

## gpw-d4-forces — two-body D4 ionic forces {#gpw-d4-forces}

Γ-point GPW PBE **analytic ionic forces** with additive two-body D4 (ATM off)
— the exact gradient of the energy in [gpw-d4-water](#gpw-d4-water),
compared with the gradient printed by dftd4 3.7.0 (`--grad`).

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(120);
dft.set_convergence(1e-6);
dft.set_mixing(0.4);
dft.set_dispersion(ATV::gpw::D4{});
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);
// … cpu::Evaluate driver; frame.span(kAtom_f*) [eV/Å] = elec + D4
// Standalone D4 forces [Ha/Bohr]:
//   auto r = cpu::scf::dftd4(Z, pos_bohr, cell_bohr, /*periodic=*/true);
//   r.forces[A] = −∂E_disp/∂R_A
```

### Validation

**dftd4 gradient** \(g = \partial E/\partial R\) [Ha/Bohr], in ATV atom order
(\(F = -g\)):

| Atom | \(g_x\) | \(g_y\) | \(g_z\) |
| ---- | ------- | ------- | ------- |
| O0 | −5.3738961271913915e−05 | ~0 | ~0 |
| H0 | −5.9550148958160894e−05 | ~0 | −1.0810592129949165e−05 |
| H1 | −5.9550148958160921e−05 | ~0 | +1.0810592129949182e−05 |
| O1 | +1.3609823922940861e−04 | ~0 | ~0 |
| H2 | +1.8370509979413634e−05 | ~0 | −8.5497124425277334e−06 |
| H3 | +1.8370509979413539e−05 | ~0 | +8.5497124425278096e−06 |

Gradient norm ≈ **1.719×10⁻⁴** Ha/Bohr.

**Measured ATV:**

| Quantity | Value |
| -------- | ----: |
| \(E\) (Γ PBE-D4 200 Ry) | **−34.3313259463** Ha (SCF 11 iters) |
| \(E_{\mathrm{disp}}\) | **−9.9458849003×10⁻⁴** Ha (\|Δ\| = 6.3×10⁻¹¹) |
| max\|F_d4 + g_dftd4\| | **3.0×10⁻¹¹** Ha/Bohr |
| max\|(F_d4 − F_plain) − F_standalone\| | **2.9×10⁻⁹** Ha/Bohr |
| max\|F\| | **0.136** Ha/Bohr |
| Time with D4 (OMP=8, Release) | **17.6** s |
| Time without D4 (OMP=8) | **17.1** s |

## gpw-d4-stress — two-body D4 cell stress {#gpw-d4-stress}

Fixed-\(P\) orthorhombic cell stress on Γ-point GPW PBE with two-body D4.
The analytic stress is compared with the multi-SCF `gpw_stress_fd` of the same
method. For a comparison of the shared dispersion stress with CP2K see
[gpw-d3bj-stress](gpw-d3.md#gpw-d3bj-stress).

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(120);
dft.set_convergence(1e-6);
dft.set_mixing(0.4);
dft.set_dispersion(ATV::gpw::D4{});
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);
eval.set_compute_stress(true);  // analytic fixed-P
eval.method().set_stress_strain(2e-3);

cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(eval);
driver.build();
driver.run(frame);
const double e_disp = eval.last_result().e_disp;   // [Ha]
const auto& san = eval.last_stress_ha_bohr3();     // [Ha/Bohr³] Voigt
// frame.meta.get(kStress)  // [eV] (σ·Ω)
// check: cpu::gpw::gpw_stress_fd(frame, method, /*h=*/2e-3)  // [eV/Å³]
```

### Validation

The largest diagonal \(\lvert\sigma^{\mathrm{an}}-\sigma^{\mathrm{fd}}\rvert\) is
**7.39×10⁻⁷** Ha/Bohr³. The total energy is −34.3313259463 Ha after 11 SCF
iterations.

**Measured diagonals:**

| Component | Analytic [Ha/Bohr³] |
| --------- | ------------------: |
| \(\sigma_{xx}\) | −2.17585158×10⁻⁵ |
| \(\sigma_{yy}\) | +2.00723219×10⁻⁵ |
| \(\sigma_{zz}\) | +5.82669568×10⁻⁵ |

Time (OMP=8, Release): **21.4** s for one SCF and the analytic stress,
**42.3** s for `gpw_stress_fd` with its six strained SCFs.

## gpw-d4-atm — D4 + ATM dispersion energy {#gpw-d4-atm}

The periodic D4+ATM (\(s_9 = 1\)) **dispersion energy**, compared with dftd4
3.7.0 (`-f pbe`, default ATM scale). On this cell the ATM shift is small
(\(\approx -9.56\times 10^{-7}\) Ha).

```cpp
frame.box = ATV::cpu::Box::cubic(12.0);  // Å
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};  // e_disp is geometry-only; SCF only needs to run
gpw.set_max_iter(8);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::D4{.three_body = true});  // s9 = 1 (pbe-D4-ATM)

gpw.build(frame);
const auto& res = gpw.calc_energy(frame);
// res.e_disp [Ha]; res.energy_ha includes it
```

### Validation

dftd4 gives \(E_{\mathrm{disp}} =\) −0.00099554475834240288 Ha; ATV agrees
within 10⁻⁸ Ha.

## gpw-d4-atm-forces — ATM (s9 = 1) ionic forces {#gpw-d4-atm-forces}

The ATM term contributes its closed-form, FD-free **analytic gradient**
(see [Forces](#forces)): ionic force = electronic Hellmann–Feynman +
Pulay \(+\; F_{\mathrm{disp}} = -\nabla\!\left(E_2 + E_{\mathrm{ATM}}\right)\)
with \(s_9 = 1\), compared on the periodic water dimer with dftd4 3.7.0 `--grad`.

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(120);
dft.set_convergence(1e-6);
dft.set_mixing(0.4);
dft.set_dispersion(ATV::gpw::D4{.three_body = true});  // s9 = 1
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);
cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(eval);
driver.build();
driver.run(frame);       // forces on kAtom_f{x,y,z}; e_disp on last_result()
```

Reference command: `dftd4 -f pbe --grad --json pin_periodic_atm_grad.json POSCAR`,
also for the isolated dimer, with `--mbdscale 0`, and with the first O atom
moved by ±0.001 Å along x. It gives \(E_{\mathrm{disp}}\)(D4+ATM, periodic) =
**−9.9554475834240310×10⁻⁴ Ha**; the ATM part of the force has a largest
component of **4.05×10⁻⁷ Ha/Bohr**.

### dftd4 3.7.0's periodic ATM gradient is non-conservative

From the numbers printed by dftd4 3.7.0:

- **Isolated**: central difference of its own \(s_9 = 1\) energy
  (h = 10⁻³ Å, O0 x) matches its printed gradient to **2.6×10⁻¹⁰** Ha/Bohr —
  conservative.
- **Periodic (12 Å cell)**: the same FD gives −5.3616541919×10⁻⁵ while the
  printed \(g_x(\mathrm{O0})\) is −5.3595427767×10⁻⁵ — a **~2.4×10⁻⁸
  Ha/Bohr** discrepancy against its *own* energy.
- ATV's \(s_9 = 1\) periodic energy equals dftd4's at the base **and**
  displaced geometries to a constant 3.8×10⁻¹² Ha (Bohr-conversion constant,
  cancels in differences): the two codes share **one energy functional**, and
  ATV's analytic force is conservative against it to 3×10⁻¹² (self-FD).

A conservative gradient of the shared functional therefore cannot match the
printed periodic gradient better than ~2.4×10⁻⁸ Ha/Bohr. The sharper check is the
finite difference of dftd4's *printed displaced energies*: ATV agrees with it to
1.7×10⁻¹² Ha/Bohr.

## gpw-d4-atm-stress — ATM (s9 = 1) cell stress {#gpw-d4-atm-stress}

The ATM contribution to the analytic fixed-\(P\) cell stress (`GpwDft::calc_stress`
path, with \(E_{\mathrm{disp}}^{\mathrm{D4+ATM}}\) rebuilt at each strained
cell; see [Method](#method)). The ATM stress on this cell is **~10⁻¹⁰
Ha/Bohr³** — three orders below the difference between analytic and multi-SCF
stress (~7×10⁻⁷) — so it is checked against dftd4 energies of the same
strained cells.

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(120);
dft.set_convergence(1e-6);
dft.set_mixing(0.4);
dft.set_dispersion(ATV::gpw::D4{.three_body = true});  // s9 = 1 in energy AND strained stress rebuild
cpu::gpw::GPWEvaluator eval(std::move(dft));
eval.set_compute_stress(true);  // analytic fixed-P path
eval.method().set_stress_strain(2e-3);
// … cpu::Evaluate; frame.meta.get(kStress) [eV] (σ·Ω); eval.last_stress_ha_bohr3() [Ha/Bohr³]
```

Reference: per axis a, sign ±, scale cell row a **and** Cartesian
a-components by \(1 \pm h\) (\(h = 2\times10^{-3}\)), then
`dftd4 -f pbe --json … POSCAR` and the same with `--mbdscale 0.0`. The dispersion stress is σ_aa = −[E(+h) − E(−h)]/(2hΩ); the ATM part is
σ^ATM = σ(s9=1) − σ(2b), max |σ^ATM| = **7.47×10⁻¹⁰ Ha/Bohr³** (xx).

### Validation

| Quantity | Tol | Measured |
| ---- | --- | -------- |
| strained \|E_disp − dftd4\| (s9=1 and 2b, 12 values) | 1e−9 Ha | 6.30e−11 (Bohr conversion constant) |
| \|σ^disp(s9=1) − FD(dftd4 E)\| per axis | 1e−12 Ha/Bohr³ | 5.19e−15 |
| \|σ^ATM − dftd4\| per axis | 1e−12 Ha/Bohr³ | 3.65e−16 |
| base-cell \|e_disp − dftd4\| | 1e−8 Ha | 2.76e−11 |
| \|σ_xx^an − σ_xx^fd\| (own multi-SCF FD) | 2e−5 Ha/Bohr³ | 7.392e−7 |
| wiring \|(σ_xx(ATM) − σ_xx(2b)) − σ^ATM_xx\| | 3e−10 Ha/Bohr³ | 7.05e−11 |

Analytic stress (Γ PBE-D4+ATM, 200 Ry; E = −34.331326946882 Ha):
σ_xx = −2.17593330×10⁻⁵, σ_yy = +2.00729249×10⁻⁵,
σ_zz = +5.82666928×10⁻⁵ Ha/Bohr³.

The two analytic runs (ATM and 2b) converge their densities independently at SCF
tol 10⁻⁶, which leaves ~7×10⁻¹¹ Ha/Bohr³ of noise in the wiring difference.

Time (OMP=8, Release): 24.4 s for the SCF and the analytic stress.

## gpw-d4-kpoint-forces — multi-k two-body D4 ionic forces {#gpw-d4-kpoint-forces}

**Monkhorst–Pack multi-k GPW** ionic forces with additive two-body D4 BJ
(ATM off, \(s_9 = 0\)): `set_k_points(MonkhorstPack{{1, 1, 2}})` and
`set_dispersion(D4{})`, then `GpwDft::calc_forces(frame)` or
`GPWEvaluator(std::move(dft), /*compute_forces=*/true)`. The same geometry-only
\(F_{\mathrm{disp}} = -\nabla E_2\) as at Γ
([gpw-d4-forces](#gpw-d4-forces)) is added:

\[
\mathbf{F}_A^{\mathrm{tot}}
  = \mathbf{F}_A^{\mathrm{k\text{-}HF/Pulay}}
  + \mathbf{F}_A^{\mathrm{disp}},
\quad
\mathbf{F}_A^{\mathrm{disp}}
  = -\nabla_{R_A} E_2,\quad s_9 = 0.
\]

The energy and the forces were compared with **dftd4 3.7.0** (geometry only,
independent of the k mesh) and with the difference (D4 − plain) of two multi-k
**CP2K 2026.1** `ENERGY_FORCE` runs; the time ratio to CP2K is **2.426**. ATM and
the stress use the same k mesh and `D4` value; multi-k forces without dispersion
are in [gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces).
