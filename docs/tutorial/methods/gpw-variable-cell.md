# GPW variable-cell relaxation (CELL_OPT)

Constrained variable-cell relaxation of a closed-shell Γ-point GPW system
toward a target pressure. The electronic structure is a `cpu::gpw::GpwDft`
bound through `cpu::gpw::GPWEvaluator` with cell stress on
(`set_compute_stress(true)` selects the analytic
fixed-\(P\) stress, `GpwDft::set_stress_axes` masks the constrained edges). The
outer loop is the `cpu::minimizer::Minimize` preset with
`cpu::minimizer::AnisotropicCellRelax` as optimizer, and termination is the
criterion `cpu::StressConverged`.

The example below is a proton-ordered periodic water chain (ice Ih c-axis
strand motif) with a MOLOPT basis and analytic stress, compared with CP2K
2026.1 `CELL_OPT`. The linked record also has the same chain with a compact
GTH-PADE basis and multi-SCF strain-FD stress.

Record of the comparison with the reference program: [`regressions/gpw/variable-cell/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/variable-cell).

## References

- J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005) (GPW / Quickstep)
- Nielsen & Martin, *Phys. Rev. B* **32**, 3780 (1985) (stress context)
- CP2K Quickstep `CELL_OPT` / `STRESS_TENSOR` / `CONSTRAINT` manual
- Analytic stress: [gpw-analytic-stress](gpw-rks.md#gpw-analytic-stress);
  strain-FD stress: [gpw-stress-water](gpw-rks.md#gpw-stress-water)
- Tutorials: [GPW](../ch09-gpw.md), [geometry optimization](../ch12-geometry-optimization.md);
  coverage: [DFT roadmap](../../roadmap/dft.md)

## gpw-variable-cell-molopt — MOLOPT CELL_OPT, ice-like water chain {#gpw-variable-cell-molopt}

Closed-shell Γ-point GPW on a periodic water chain (1 H₂O / cell, H-bonded to
its own \(x\)-images). Ionic fractional coordinates are **fixed**; only the
chain axis \(a\) relaxes under \(P_{\mathrm{target}}=0\) while the \(b=c=8\) Å
vacuum edges stay bit-identical. The model is PBE / DZVP-MOLOPT-SR-GTH /
GTH-PBE with the analytic fixed-\(P\) stress; `set_stress_axes` and
`set_relaxed_axes` select the x axis only. CP2K 2026.1 `CELL_OPT` gives
\(a^\star = 3.200237\) Å, \(E^\star = -17.184075549824836\) Ha; the time
ratio is \(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}} \approx 7.5\).

### Method

#### Electronic structure (GPW / Quickstep)

Gaussian-and-plane-waves Kohn–Sham: density matrix in contracted Gaussians;
Hartree / XC / local short-range GTH PP on a uniform grid; Poisson under
`PERIODIC XYZ`. Public energy on Frame is eV
(`kEnergy`); `last_energy_hartree()` gives Hartree.

**Basis choice.** The example uses the short-range MOLOPT table
**DZVP-MOLOPT-SR-GTH**, which collocates fewer periodic images than the full
**DZVP-MOLOPT-GTH** (same family as [gpw-pbe-d3bj-ice](gpw-d3.md#gpw-pbe-d3bj-ice) /
[gpw-ts-ice](gpw-tkatchenko-scheffler.md#gpw-ts-ice)). CP2K values for the
full basis are listed below for comparison.

#### Cell stress (analytic fixed-\(P\))

Hellmann–Feynman fixed-\(P\) orthorhombic diagonal stress with Pulay
\(-\mathrm{Tr}(W\,S)\), not multi-SCF strain-FD. Sign matches CP2K
`STRESS_TENSOR`:

\[
\sigma_{aa}
=
-\Omega^{-1}
\frac{\partial E}{\partial\varepsilon_{aa}},
\qquad a\in\{x,y,z\},
\]

with Frame `kStress` extensive **[eV]** (σ·Ω) Voigt and
`last_stress_ha_bohr3()` in **[Ha/Bohr³]**. The axes mask
`eval.method().set_stress_axes({true, false, false})` forces
\(\sigma_{yy}=\sigma_{zz}=0\) in the published tensor so constrained edges
never drive residual or scale (CP2K `CONSTRAINT YZ`).

#### Variable-cell optimizer

`AnisotropicCellRelax` independently scales orthorhombic edges toward
\(P_{\mathrm{target}}\) (here 0):

\[
s_a = 1 + \alpha\,\frac{\sigma_{aa}-P_{\mathrm{target}}}{B},
\qquad |s_a-1|\le \texttt{max\_scale},
\]

with soft bulk modulus \(B = \texttt{bulk\_mod}\). Pressures and \(B\) are in
the pressure unit of the run: bar for `metal`, where 1 eV/Å³ = 1.602177×10⁶ bar.
\(B\) comes from the CP2K
\(E(a)\) curvature (full-MOLOPT ENERGY scan →
\(d\sigma_{xx}/d\varepsilon \approx 0.20\,\mathrm{eV/Å}^3\)). Masked axes
(`set_relaxed_axes(true, false, false)`) are never scaled and never enter the residual.
Cartesian ion positions scale affinely with the cell so **fractional**
coordinates stay fixed (CP2K `SCALED T` + `FIXED_ATOMS`). Termination:
`StressConverged` with target 0, tolerance 5×10⁻⁴ eV/Å³ and the x axis only → `Verdict::Converged` when
\(|\sigma_{xx}-0|\le\texttt{stol}\).

### System

| Knob | Value |
| ---- | ----- |
| Motif | 1 H₂O / cell, H-bonded chain along \(a\) |
| Cell | \(a_0 = 3.24\) Å start; \(b = c = 8\) Å fixed; `PERIODIC XYZ` |
| XC | **PBE** |
| Basis | **DZVP-MOLOPT-SR-GTH** (O, H) |
| PP | GTH-PBE-q6 (O), GTH-PBE-q1 (H) |
| CUTOFF | 300 Ry |
| SCF | `tol` / EPS_SCF \(= 1\times 10^{-7}\), mix 0.3, max_iter 200 |
| Stress | analytic fixed-\(P\), \(h=2\times 10^{-3}\), axes `{x}` |
| Relax | \(\alpha=1.0\), `bulk_mod` = 0.20 eV/Å³, `max_scale` = 0.05 |
| Converge | \(\lvert\sigma_{xx}\rvert \le 5\times 10^{-4}\) eV/Å³; at most 6 outer steps |
| Ions | forces off; fractions fixed |

**Fractional coordinates (fixed; CP2K `SCALED T`):**

| Atom | \(f_x\) | \(f_y\) | \(f_z\) |
| ---- | ------: | ------: | ------: |
| O | 0.000000 | 0 | 0.000000 |
| H1 | 0.319067 | 0 | 0.000000 |
| H2 | −0.079900 | 0 | 0.115830 |

Cartesian start: \(x_i = f_{x,i}\,a_0\), \(z_{\mathrm{H2}} = f_{z}\,c\).

#### Comparison with the GTH-PADE chain

| | GTH-PADE | MOLOPT (this section) |
| - | -------------------- | -------------------------- |
| XC / basis / PP | PADE / SZV+DZV-GTH-PADE | PBE / DZVP-MOLOPT-SR-GTH / GTH-PBE |
| \(a^\star\) (CP2K) | 3.211148 Å | **3.200237 Å** |
| Stress path | multi-SCF strain-FD | **analytic fixed-\(P\)** |
| Wall ATV / CP2K | ~5.1 / 3.9 s | **42.5 / 5.67 s** |
| Ratio \(r\) | ~1.3 | **~7.5** |

### Code

```cpp
const cpu::gpw::Kind O{
    molrs::Element::O,
    cpu::gpw::GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-SR-GTH"),
    cpu::gpw::GthPotential(molrs::Element::O, "GTH-PBE-q6")};
const cpu::gpw::Kind H{
    molrs::Element::H,
    cpu::gpw::GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-SR-GTH"),
    cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};

cpu::gpw::GpwDft dft({O, H}, 300.0, cpu::xc::XCType::PBE);
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);

cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);
eval.set_compute_stress(true);  // analytic fixed-P
eval.method().set_stress_strain(2e-3);
eval.method().set_stress_axes({true, false, false});  // chain axis only

const double bar = 1.602177e6;  // one eV/Å³ in bar
cpu::minimizer::Minimize opt;
opt.set_units("metal");         // pressures below are in bar
cpu::minimizer::AnisotropicCellRelax cell(/*P_target*/ 0.0);
cell.set_cell_step(/*alpha0*/ 1.0, /*max_scale*/ 0.05,
                   /*bulk_mod*/ 0.20 * bar);  // E(a) curvature
cell.set_relaxed_axes(true, false, false);
opt.set_optimizer_ref(cell);
opt.add_criterion(cpu::StressConverged{0.0, /*stol=*/5e-4 * bar,
                                       /*x*/ true, /*y*/ false, /*z*/ false});
opt.on(minimizer::Phase::force).add_ref(eval);
opt.build();
opt.run(frame, 6);

// a = frame.box.length(0); E_ha = eval.last_energy_hartree();
// σ_xx = frame.meta.get(kStress)[0] / frame.box.volume();   // eV/Å³
```

Headers involved: `gpw_evaluator.h` (`set_compute_stress`,
`method()`, `last_stress_ha_bohr3()`), `gpw.h`
(`GpwDft::set_stress_strain`, `GpwDft::set_stress_axes`),
`anisotropic_cell_relax.h` (diagonal cell optimizer + axis mask),
`criteria.h` (`StressConverged`), `minimize.h`; the stress is computed in `src/cpu/gpw/internal/gpw_stress.cpp`.

### Validation (vs CP2K)

Reference: **CP2K 2026.1** Quickstep GPW, 1 rank × 4 OMP. Input:
[`chain_cellopt.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-variable-cell-molopt/chain_cellopt.inp)
(SR-MOLOPT, `CELL_OPT`, `CONSTRAINT YZ`, `FIXED_ATOMS`, analytical stress).

#### SR-MOLOPT CELL_OPT

| Quantity | a₀ = 3.328 (scan start) | a₀ = 3.24 |
| -------- | ----------------------: | --------------------: |
| \(a^\star\) [Å] | **3.200237** | 3.200292 |
| \(E^\star\) [Ha] | **−17.184075549824836** | −17.184075557775 |
| Wall (CP2K timing table) | 9.55 s | **5.67 s** |

The two \(a^\star\) agree to \(< 10^{-4}\) Å.

#### Full DZVP-MOLOPT-GTH CELL_OPT

| Quantity | Value |
| -------- | ----: |
| \(a^\star\) | 3.200252 Å |
| \(E^\star\) | −17.185176472246 Ha |
| Wall (timing table) | 23.5 s |

#### \(E(a)\) curvature (full MOLOPT ENERGY scan; `bulk_mod` source)

| \(a\) [Å] | \(E\) [Ha] |
| --------: | ---------: |
| 3.16 | −17.185048204416361 |
| 3.20 | −17.185176430631692 |
| 3.24 | −17.185069177601907 |

\(d^2E/da^2 \approx 0.147\,\mathrm{Ha/Å}^2\) →
\(d\sigma_{xx}/d\varepsilon \approx 0.20\,\mathrm{eV/Å}^3\) →
`bulk_mod` = 0.20 eV/Å³.

#### Measured (Release, 4 OMP)

| Quantity | Tolerance | Measured |
| -------- | --------- | -------- |
| stop reason | — | `stress_converged` |
| \(\lvert a_{\mathrm{ATV}}-a^\star_{\mathrm{CP2K}}\rvert\) | ≤ 0.02 Å | **0.0012 Å** (3.201465 vs 3.200237) |
| \(b\), \(c\) | bit-identical | 8.0 / 8.0 |
| residual \(\lvert\sigma_{xx}\rvert\) | ≤ \(6\times 10^{-4}\) eV/Å³ (1.2 × stol) | **5.1×10⁻⁵** eV/Å³ |
| \(\lvert E_{\mathrm{ATV}}-E_{\mathrm{CP2K}}\rvert\) | ≤ \(1\times 10^{-3}\) Ha | **1.4×10⁻⁴** Ha |
| time | — | **42.5 s** |

### Performance

ATV: the full outer `CELL_OPT` with analytic stress per SCF (**42.5 s**).
CP2K: the same `CELL_OPT` from a₀ = **3.24 Å** (**5.67 s** in its timing
table). Same CPU type, 1 rank × 4 OMP; \(r = 7.5\). Cost drivers: periodic
MOLOPT collocation + several outer stress-SCF cycles; the analytic
fixed-\(P\) stress needs no SCF at the strained cells.

### Limitations

- **Ions fixed** — the example relaxes the cell only.
- **Orthorhombic diagonal only** — no triclinic / shear; masked axes are
  exact zeros in the stress. For an isotropic `CELL_OPT` see
  [pw-variable-cell-si](pw-variable-cell.md#pw-variable-cell-si).
- The comparison covers closed-shell Γ RKS without dispersion; the k-point
  stress is [gpw-kpoint-stress](gpw-rks.md#gpw-kpoint-stress).
- `set_compute_stress(true, /*finite_difference=*/true)` converges the SCF at
  every strained cell instead. It is slow and serves as a check.
