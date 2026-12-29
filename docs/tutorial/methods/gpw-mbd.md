# GPW many-body dispersion (MBD@rsSCS)

Many-body dispersion with range-separated self-consistent screening
(MBD@rsSCS) is an additive London correction on top of GPW PBE. Free-atom
polarizabilities, \(C_6\) coefficients and van der Waals radii are screened
self-consistently and coupled through a long-range dipole Hamiltonian whose
zero-point energy shift is \(E_{\mathrm{disp}}\). With free-atom volumes
(\(V/V_{\mathrm{free}}=1\)) the energy is geometry-only; with `hirshfeld` the
parameters are rescaled from the converged density (see
[GPW Hirshfeld-scaled MBD](gpw-hirshfeld.md)).

`set_dispersion(gpw::MBD{})` of `cpu::gpw::GpwDft` selects it (one `Kind` per element
from `GaussianBasis` / `GthPotential`, `cutoff_ry` and `xc` as constructor
arguments). `MBD{}` without a `k_mesh` evaluates **isolated** MBD on the
nuclear coordinates; a mesh switches to periodic Ewald dipole tensors
with Brillouin-zone k-mesh averaging. `calc_energy(frame)` reports \(E_{\mathrm{disp}}\)
on `GpwResult::e_disp` [Hartree] and folds it into `energy_ha`; `calc_forces(frame)`
adds \(\mathbf F^{\mathrm{MBD}}\) to the electronic forces on the Γ and the
multi-k path; `cpu::gpw::GPWEvaluator` binds the configured method into a
driver and, with `set_compute_stress(true)`, returns the analytic fixed-\(P\)
cell stress with \(E_{\mathrm{disp}}\) rebuilt at every strained cell. A method holds one
dispersion model. The sections cover the isolated and
periodic energies, the Hirshfeld-scaled energy, Γ and multi-k ionic forces,
and Γ and multi-k cell stress.

Record of the comparison with the reference program: [`regressions/gpw/mbd/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/mbd).

## Common setup

### Method

**MBD@rsSCS** (Ambrosetti et al. 2014; libMBD, Hermann et al. 2023):

1. **Range-separated self-consistent screening** of dynamical polarizabilities
   on a frequency grid (Fermi × Gaussian-damped dipole tensor, \(\beta\)
   damping). In the periodic path the SCS sums over lattice images without
   Ewald.
2. **Long-range MBD Hamiltonian** diagonalization → zero-point energy
   difference relative to the non-interacting atomic oscillators. The
   periodic path uses the Ewald dipole tensor and averages over a shifted
   k-mesh (libMBD `get_kpts`, shift \(\tfrac12\)):

\[
E_{\mathrm{MBD}} = \frac{1}{2N_k}\sum_{\mathbf{k}}\sum_{p}
  \sqrt{\lambda_p(\mathbf{k})}
  - \frac{3}{2}\sum_A\omega_A
\]

(schematic zero-point form, as in libMBD / pymbd `mbd_energy`).

**PBE defaults:**

| Parameter | Value | Unit / note |
| --------- | ----: | ----------- |
| \(\beta\) | 0.83 | range separation |
| Fermi \(a\) | 6 | damping steepness |
| \(V/V_{\mathrm{free}}\) | 1 | free-atom (unless `MBD::hirshfeld`) |
| Frequency grid | \(n=15\), \(L=0.6\) | libMBD `freq_grid` |

**Free-atom parameters** (libMBD `ts_vdw_params`, in-tree
`core/dispersion/internal/ts_tables.h`):

| Z | \(\alpha_0\) [Bohr³] | \(C_6\) [Ha·Bohr⁶] | \(R_{\mathrm{vdW}}\) [Bohr] |
| - | -------------------: | -----------------: | --------------------------: |
| H | 4.5 | 6.5 | 3.1 |
| O | 5.4 | 15.6 | 3.19 |

Characteristic frequencies \(\omega = \tfrac{4}{3} C_6 / \alpha_0^2\). After
rsSCS, \(C_6^{\mathrm{rsscs}} = \tfrac{3}{\pi}\sum_u w(u)\,\alpha(u)^2\) and
\(R_{\mathrm{vdW}}\) is rescaled by \((\alpha(0)/\alpha_0)^{1/3}\).

**Boundary-condition switch.**

| `MBD::k_mesh` | Dispersion BC |
| ------------ | ------------- |
| not set (default) | Isolated MBD@rsSCS on the nuclear coordinates, even when the GPW SCF is periodic |
| set | Periodic Ewald + MBD k-mesh; requires a periodic cell |

The k points of the SCF and `MBD::k_mesh` (MBD Ewald
lattice-sum mesh) are independent.

**Ionic forces.** \(\mathbf{F}_A^{\mathrm{MBD}} = -\partial
E_{\mathrm{disp}}/\partial \mathbf{R}_A\) [Ha/Bohr] is a high-order central
finite difference of the same energy kernel (step \(h = 10^{-4}\)
Bohr), not a closed-form gradient. `GpwDft::calc_forces` adds it to the electronic force:

\[
\mathbf{F}_A
  = \mathbf{F}_A^{\mathrm{HF+Pulay+grid/core}}
  + \mathbf{F}_A^{\mathrm{MBD}}.
\]

With free-atom volumes MBD does not change the SCF density. The
derivative of the Hirshfeld volumes \(\partial V/\partial R\) is not implemented, so
forces and stress with `hirshfeld` on throw.

**Cell stress.** The Hellmann–Feynman fixed-\(P\) path: one SCF, then a
central FD of the non-self-consistent Lagrangian under diagonal strain at
fixed fractional coordinates (`set_stress_strain`), with
\(E_{\mathrm{disp}}^{\mathrm{MBD}}\) **rebuilt at every strained cell**
(same `mbd_rsscs_pbe` call); \(\sigma_{aa} =
-\Omega^{-1}\,\partial E_L/\partial\varepsilon_{aa}\) (CP2K `STRESS_TENSOR`
sign, Ha/Bohr³ internally; Frame `kStress` reports σ·Ω in eV).

### System

Every section except the multi-k force wiring cell uses the ice-relevant
H-bonded water dimer of [`gpw-ts-ice`](gpw-tkatchenko-scheffler.md#gpw-ts-ice)
/ [`gpw-pbe-d3bj-ice`](gpw-d3.md#gpw-pbe-d3bj-ice) (not bulk ice Ih):

| Atom | \(x\) [Å] | \(y\) [Å] | \(z\) [Å] |
| ---- | ----: | ----: | ----: |
| O0 | 0.000000 | 0.000000 | 0.000000 |
| H0 | 0.758602 | 0.000000 | 0.504284 |
| H1 | 0.758602 | 0.000000 | −0.504284 |
| O1 | 3.000000 | 0.000000 | 0.000000 |
| H2 | 3.758602 | 0.000000 | 0.504284 |
| H3 | 3.758602 | 0.000000 | −0.504284 |

Cell ABC **12.0 12.0 12.0 Å**, PERIODIC XYZ; Å→Bohr `units::kAngstromInBohr`.
Basis / PP `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q6` (O) / `GTH-PBE-q1` (H); PBE; RKS,
16 valence e⁻ → `n_occ = 8`. For free-atom MBD, \(E_{\mathrm{disp}}\) and
\(\mathbf F^{\mathrm{MBD}}\) are basis-independent; the short SCF only
materializes `e_disp` on a real `GpwResult`:

```cpp
frame.box = cpu::Box::cubic(12.0);   // Å; kinds = {O, H}
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};
gpw.set_max_iter(8);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::MBD{});
gpw.build(frame);
const auto& res = gpw.calc_energy(frame);   // res.e_disp [Ha]
```

Driver path (the same configured method bound as a component):

```cpp
ATV::cpu::gpw::GpwDft dft{kinds, 300.0, ATV::cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_dispersion(ATV::gpw::MBD{});
ATV::cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);
// bind on Evaluate / MD / Minimize; eval.last_result().e_disp [Hartree];
// Frame kAtom_f* [eV/Å] include F_MBD; public energy stays eV on kEnergy
```

### Oracle

Stock **CP2K 2026.1** `PAIR_POTENTIAL TYPE` is only
`DFTD2|DFTD3|DFTD3(BJ)|DFTD4` — MBD exists in CP2K only through an externally
linked libMBD. The reference values therefore come from the libMBD family:

- **Isolated:** **libMBD** Fortran `cmbd_mbd_scs_energy` (git
  `88069c6`), geometry converted with the ATV Å→Bohr factor.
- **Periodic / strained cells:** the pure-Python **pymbd** `mbd_energy` of the
  same libMBD revision.
- **Forces / stress:** finite differences of the energy, with a different step
  than the kernel uses, and `gpw_stress_fd`, which converges the SCF again at
  every strained cell.

Build with `-DATV_BUILD_GPW=ON`; ctest runs none of these programs. MBD needs an
eigensolve of a \(3N\times 3N\) matrix per MBD k point, and the forces \(6N\)
energies; for small molecules the SCF dominates the time.

### Shared limitations

- **Water dimer, not bulk ice Ih**; no phonons.
- **Free-atom volumes** except in [`gpw-mbd-hirshfeld`](#gpw-mbd-hirshfeld);
  do not mix free-atom and Hirshfeld values.
- One dispersion model per method: `set_dispersion` replaces the previous one.
- An MBD k-mesh needs a periodic cell: `build()` refuses it together with
  `set_nonperiodic(true)`.

### References

- A. Ambrosetti, A. M. Reilly, R. A. DiStasio Jr., A. Tkatchenko,
  *J. Chem. Phys.* **140**, 18A508 (2014) — MBD@rsSCS
- A. Tkatchenko, R. A. DiStasio Jr., R. Car, M. Scheffler, *Phys. Rev. Lett.*
  **108**, 236402 (2012) — MBD
- J. Hermann, M. Stöhr, S. Góger, S. Chaudhuri, B. Aradi, R. J. Maurer,
  A. Tkatchenko, *J. Chem. Phys.* **159**, 174802 (2023) — libMBD
- A. Tkatchenko, M. Scheffler, *Phys. Rev. Lett.* **102**, 073005 (2009) —
  Hirshfeld / TS volume scaling
- Narrative: [`docs/tutorial/ch09-gpw.md`](../ch09-gpw.md); roadmap
  [`docs/roadmap/dft.md`](../../roadmap/dft.md) §8 Dispersion, §10 Periodic KS;
  siblings [gpw-pbe-d3bj-ice](gpw-d3.md#gpw-pbe-d3bj-ice),
  [gpw-d4-water](gpw-d4.md#gpw-d4-water)

## gpw-mbd-ice — isolated free-atom energy {#gpw-mbd-ice}

Free-atom MBD@rsSCS (\(\beta=0.83\), \(a=6\)), isolated on the water-dimer
nuclei while the SCF cell is periodic (code under [Common setup](#common-setup)).

| Quantity | Atomiverse | libMBD | Tol | Notes |
| -------- | ---------------: | ---------------: | --- | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | −1.4928804171407961×10⁻³ | −1.4928804171407961×10⁻³ | \(1\times 10^{-8}\) Ha | |
| pure-Python `pymbd` (same Å→Bohr factor) | — | −1.4928804171425725×10⁻³ | — | differs by \(\sim 2\times 10^{-15}\) Ha |
| pure-Python (0.529177249 Å per Bohr) | — | −1.4928806007885598×10⁻³ | — | effect of the conversion factor |

## gpw-mbd-periodic — periodic Ewald + k-mesh energy {#gpw-mbd-periodic}

Same free-atom MBD on the water dimer with `MBD{.k_mesh = {2, 2, 2}}` (libMBD
shift-½): periodic Ewald dipole tensors and k-mesh ZPE averaging.

```cpp
gpw.set_dispersion(ATV::gpw::MBD{.k_mesh = std::array{2, 2, 2}});  // periodic
```

| Quantity | Atomiverse | pymbd | Tol | Notes |
| -------- | ---------------: | --------------: | --- | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | −1.4965720704989138×10⁻³ | −1.4965720704989138×10⁻³ | \(1\times 10^{-8}\) Ha | k=2×2×2 |
| \(E_{\mathrm{disp}}\) isolated [Ha] | — | −1.4928804171407961×10⁻³ | — | [`gpw-mbd-ice`](#gpw-mbd-ice) |

**k-mesh convergence (pymbd):**

| k-mesh | \(E_{\mathrm{disp}}\) [Ha] |
| ------ | -------------------------: |
| \(1\times 1\times 1\) | −1.4474832766229184×10⁻³ |
| \(2\times 2\times 2\) | **−1.4965720704989138×10⁻³** |
| \(3\times 3\times 3\) | −1.5008181948612531×10⁻³ |

At 12 Å the image coupling is weak — the 2×2×2 vs isolated difference is only
\(\sim 3.7\times 10^{-6}\) Ha.

## gpw-mbd-hirshfeld — Γ Hirshfeld-scaled energy {#gpw-mbd-hirshfeld}

Hirshfeld volume ratios from the final Γ-RKS PBE density scale the free-atom
parameters (\(\alpha_A \propto v_A\), \(C_6^{A}\propto v_A^2\),
\(R_{\mathrm{vdW}}^{A}\propto v_A^{1/3}\)) before isolated MBD@rsSCS. The
Hirshfeld kernel and its exponential free-atom model are described on
[GPW Hirshfeld-scaled MBD](gpw-hirshfeld.md#common-setup); the model constants
are

| Z | \(N_{\mathrm{val}}\) | \(\alpha\) [Bohr⁻¹] |
| - | -------------------: | ------------------: |
| H | 1 | 2.0 |
| O | 6 | 2.2 |

```cpp
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};   // v_A and e_disp depend on these settings
gpw.set_max_iter(16);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::MBD{.hirshfeld = true});  // volumes of the converged density
// res.volume_ratios: 6 entries in (0.3, 1.5)
```

Settings: CUTOFF 200 Ry, max_iter 16, tol 1e-6, mix 0.4.

| Quantity | Atomiverse | Reference | Notes |
| -------- | ---------: | --------: | ----- |
| \(E_{\mathrm{disp}}\) Hirshfeld-MBD [Ha] | −1.1478184×10⁻³ | — | depends on cutoff, basis and tol |
| \(E_{\mathrm{disp}}\) free-atom MBD [Ha] | −1.4928804171407961×10⁻³ | libMBD Fortran, same value | |
| Volume ratios \(v_A\) (O, H, H, O, H, H) | `0.7400, 0.6528, 0.6528, 0.7151, 0.5783, 0.5783` | — | range (0.3, 1.5) |

Hirshfeld scaling makes \(E_{\mathrm{disp}}\) ~23% less attractive than
free-atom here, as expected for the compressed volumes of a molecule.

## gpw-mbd-forces — Γ ionic forces (free-atom) {#gpw-mbd-forces}

Checks the isolated free-atom kernel against the libMBD energy and a central
finite difference (\(h = 10^{-5}\) Bohr), as in
[`gpw-ts-forces`](gpw-tkatchenko-scheffler.md#gpw-ts-forces) /
[`gpw-d4-forces`](gpw-d4.md#gpw-d4-forces). A call of `gpw.calc_forces(frame)` on
the method of [Common setup](#common-setup) adds these forces.

| Quantity | Value | Tol | Notes |
| -------- | ---------: | --- | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | **−1.4928804171407961×10⁻³** | \(1\times 10^{-8}\) Ha | libMBD free-atom isolated |
| \(E_{\mathrm{disp}}\) via `GpwDft` [Ha] | same | \(1\times 10^{-8}\) Ha | `res.e_disp` after short SCF (`max_iter=8`) |
| max\|F − F_fd\| [Ha/Bohr] | — | \(1\times 10^{-6}\) | \(h=10^{-5}\) Bohr |
| \(\|\sum_A \mathbf{F}_A\|\) [Ha/Bohr] | — | \(1\times 10^{-8}\) | Isolated free molecule |

The \(10^{-6}\) Ha/Bohr tolerance covers the truncation error of the two finite
differences (\(10^{-4}\) and \(10^{-5}\) Bohr). With `MBD::k_mesh` set, the same call
gives the forces of the periodic sum. Frame forces are in eV/Å
(`units::kEvPerAngstromInHartreePerBohr` converts).

## gpw-mbd-stress — Γ analytic cell stress with periodic MBD {#gpw-mbd-stress}

Periodic MBD (`MBD{.k_mesh = {2, 2, 2}}`) folded into the Γ analytic fixed-\(P\)
stress through `GPWEvaluator` on `cpu::Evaluate`:

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(120);
dft.set_convergence(1e-6);
dft.set_mixing(0.4);
dft.set_dispersion(ATV::gpw::MBD{.k_mesh = std::array{2, 2, 2}});
cpu::gpw::GPWEvaluator eval(std::move(dft));
eval.set_compute_stress(true);
eval.method().set_stress_strain(2e-3);
cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(eval);
driver.build();
driver.run(frame);   // eval.last_stress_ha_bohr3(), eval.last_result().e_disp
```

\(E_{\mathrm{disp}}\) is compared with pymbd ([`gpw-mbd-periodic`](#gpw-mbd-periodic))
and \(\sigma\) with `gpw_stress_fd`. CP2K has no MBD@rsSCS stress.

### Measured

| Quantity | Tol | Measured |
| ---- | --- | -------- |
| \(E_{\mathrm{disp}}\) vs pymbd | 1e−8 Ha | **1.85e−10** |
| \(\sigma_{\mathrm{diag}}\) analytic vs multi-SCF FD | 2e−5 Ha/Bohr³ | **7.39e−07** |
| MBD part \(\lvert\sigma(\mathrm{mbd})-\sigma(\mathrm{plain})\rvert\) | > 1e−10 | **1.72e−07** |
| Off-diagonals (orthorhombic) | exactly 0 | **0** |
| Wall | — | **23.3 s** |

Per axis: \(\sigma_{xx} = -2.185\times10^{-5}\), \(\sigma_{yy} = 2.007\times10^{-5}\),
\(\sigma_{zz} = 5.823\times10^{-5}\) Ha/Bohr³. The finite differences take
23.2 s on this small cell; the advantage of the analytic stress grows with the
number of atoms.

## gpw-mbd-kpoint-forces — multi-k analytic forces + MBD {#gpw-mbd-kpoint-forces}

Monkhorst–Pack multi-k GPW ionic forces with free-atom MBD: the multi-k SCF supplies \(P_k\), \(W_k\); the
k-summed Hellmann–Feynman / Pulay assembly is that of
[gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces); \(F_{\mathrm{MBD}}\) is
added with the same boundary conditions as at Γ. Because free-atom MBD
does not change the density, after one shared SCF

\[
\mathbf{F}^{k+\mathrm{MBD}} - \mathbf{F}^{k,\mathrm{plain}}
  \approx \mathbf{F}_{\mathrm{MBD}}^{\mathrm{geom}}
\]

holds. The MBD part alone is checked in [`gpw-mbd-forces`](#gpw-mbd-forces).

Compressed H₂ of [gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces): H (5.5,
6.0, 6.0) and H (6.5, 6.0, 6.0) Bohr in a **12 × 12 × 12 Bohr** periodic cube,
`DZV-GTH-PADE` + `GTH-PADE-q1`, PADE, 100 Ry, RKS `n_occ = 1`, electronic
**k = 1×1×2**, free-atom MBD (no `MBD::k_mesh`).

```cpp
GpwDft cfg{{Kind{molrs::Element::H,
                 GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                 GthPotential(molrs::Element::H, "GTH-PADE-q1")}}, 100.0, cpu::xc::XCType::PADE};
cfg.set_convergence(1e-8);
cfg.set_max_iter(60);
cfg.set_eps_default(1e-8);
cfg.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});  // electronic multi-k
cfg.set_dispersion(ATV::gpw::MBD{});  // compare with a run without it
cfg.build(frame);
const auto& scf = cfg.calc_forces(frame);   // kAtom_f* [eV/Å] = F_k-HF/Pulay + F_MBD(geom)
```

| Quantity | Tol | Notes |
| -------- | --- | ----- |
| max\|F^{k+MBD} − F^{k,plain} − F_MBD^geom\| | \(1\times 10^{-8}\) Ha/Bohr | |
| \|F_MBD,0x^geom\| | > 1×10⁻⁸ Ha/Bohr | the MBD part is not zero |

## gpw-mbd-kpoint-stress — multi-k analytic cell stress + periodic MBD {#gpw-mbd-kpoint-stress}

The k-summed fixed-\(P_k\) Lagrangian with periodic MBD
rebuilt at every strained cell: one multi-k SCF (`MonkhorstPack` mesh {1,1,2},
time-reversal folded), central FD of the non-self-consistent
\(E_L[\{P_k\},\{W_k\};\varepsilon]\) under orthorhombic diagonal strain, MBD on
its own 2×2×2 Ewald mesh.

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| MBD k-mesh | 2×2×2 | — |
| Electronic k-mesh | 1×1×2 | Monkhorst–Pack |
| Strain step \(h\) | 2×10⁻³ | dimensionless |
| XC / cutoff | PBE, 120 Ry | — |
| SCF | max_iter 120, tol 1e-6, mix 0.4 | — |

```cpp
cpu::gpw::GpwDft dft{{O, H}, 120.0, cpu::xc::XCType::PBE};
dft.set_max_iter(120);
dft.set_convergence(1e-6);
dft.set_mixing(0.4);
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});  // MP 1×1×2, TR-folded
dft.set_dispersion(ATV::gpw::MBD{.k_mesh = std::array{2, 2, 2}});
cpu::gpw::GPWEvaluator eval(std::move(dft));
eval.set_compute_stress(true);
eval.method().set_stress_strain(2e-3);
// mounted on cpu::Evaluate as in gpw-mbd-stress; Frame kStress [eV] (σ·Ω)
```

Free-atom MBD does not perturb the density, so per diagonal axis

\[
\sigma_{aa}(\mathrm{mbd}) - \sigma_{aa}(\mathrm{plain})
  = -\frac{\Delta E_{\mathrm{disp}}}{2h\,\Omega},
\]

with the right-hand side from pymbd at each strained cell; the total
stress is checked against multi-SCF strain-FD (`gpw_stress_fd`, full re-SCF at
each strained cell on the same 1×1×2 mesh).

### pymbd energies (strain h = 2×10⁻³, fixed fractional coords)

```
E_disp unstrained            = -1.4965720704989138e-03 Ha
E_disp x +h              = -1.4925684743305467e-03 Ha
E_disp x -h              = -1.5005781658326001e-03 Ha
sigma_MBD_xx (FD, pymbd)    = -1.7171785426e-07 Ha/Bohr3
E_disp y +h              = -1.4965139646472281e-03 Ha
E_disp y -h              = -1.4966306893944292e-03 Ha
sigma_MBD_yy (FD, pymbd)    = -2.5024338482e-09 Ha/Bohr3
E_disp z +h              = -1.4957889518587564e-03 Ha
E_disp z -h              = -1.4973531298823062e-03 Ha
sigma_MBD_zz (FD, pymbd)    = -3.3534037337e-08 Ha/Bohr3
```

The unstrained value is that of [`gpw-mbd-periodic`](#gpw-mbd-periodic).

### Measured results

| # | Quantity | Reference | Tol | Measured |
| ---- | -------- | ------ | --- | -------- |
| A | \(E_{\mathrm{disp}}\) multi-k vs Γ | pymbd | 1×10⁻⁸ Ha | **1.07×10⁻¹¹** |
| B | \(E_{\mathrm{disp}}\) at 6 strained cells | pymbd | 1×10⁻⁸ Ha | **1.78×10⁻¹⁵** |
| C | \(\sigma_{\mathrm{diag}}\) analytic vs multi-SCF strain-FD | `gpw_stress_fd` | 2×10⁻⁵ Ha/Bohr³ | **1.36×10⁻⁹** |
| D | \(\sigma(\mathrm{mbd})-\sigma(\mathrm{plain})\) vs pymbd FD term | pymbd | 2×10⁻⁹ Ha/Bohr³ | **4.00×10⁻¹²** |
| E | off-diagonals (orthorhombic) | exact | 0 | **0** |

Measured diagonal stress (mbd, analytic, 120 Ry):
\(\sigma_{xx} = -3.622\times10^{-5}\), \(\sigma_{yy} = -8.570\times10^{-5}\),
\(\sigma_{zz} = -3.117\times10^{-6}\) Ha/Bohr³; MBD shifts per axis
(−1.7171×10⁻⁷, −2.500×10⁻⁹, −3.353×10⁻⁸ Ha/Bohr³) match the pymbd FD terms.

Matching tables and geometry track pymbd to femto-Hartree on the strained
cells. Analytic vs multi-SCF FD carries SCF re-convergence noise, hence the Γ
MBD-stress tier 2×10⁻⁵ Ha/Bohr³ (measured four orders better). Row D is
bounded by the round-off of the pymbd energies \(\le 2\cdot10^{-8}/(2h\Omega) \approx 4\times10^{-10}\)
plus SCF noise.

Wall: **13.6** s analytic, 22.0 s for the finite differences (11 SCF iterations,
one irreducible k point).

Only the diagonal stress components of an orthorhombic cell are computed; the
shear entries are zero.
