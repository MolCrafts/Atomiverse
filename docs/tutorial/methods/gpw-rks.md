# GPW closed-shell Kohn–Sham DFT

Gaussian-and-plane-waves (GPW, CP2K Quickstep class) closed-shell Kohn–Sham
DFT. The density matrix lives in contracted Gaussians (MOLOPT tables), the
Hartree / XC / local short-range GTH pseudopotential terms are evaluated on a
uniform real-space grid set by a density cutoff, and cores are removed by
analytic GTH pseudopotentials. The concrete method is
`cpu::gpw::GpwDft{kinds, cutoff_ry, xc}`; every other
parameter has a checked setter (`set_convergence`, `set_mixing`, `set_k_points`,
`set_grid`, `set_smearing`, …) and a getter. It runs directly through `build(frame)` / `calc_energy(frame)` (energy on
`GpwResult`, plus `kEnergy` [eV] on the Frame), `calc_forces(frame)` and
`calc_stress(frame)`, or bound by `cpu::gpw::GPWEvaluator` into `cpu::Evaluate` /
`cpu::single_point` (constructor argument `compute_forces`, `set_compute_stress`;
atomic-unit results `last_energy_hartree()`, `last_stress_ha_bohr3()`).

The sections below cover, on the CPU backend: Γ-point energy, analytic forces
and cell stress on isolated water under Martyna–Tuckerman (MT) electrostatics;
Monkhorst–Pack multi-k energy, forces and analytic stress on diamond Si; the
k-point × `REL_CUTOFF` multigrid product; MPI k-point round-robin; metallic
smearing; and the pure-GGA functionals BLYP, PBEsol, revPBE and RPBE.

Record of the comparison with the reference program: [`regressions/gpw/rks/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/rks).

## Common setup

### Periodic electron count

For a [charged cell](../ch09-gpw.md#charged-periodic-cells), `set_charge(Q)`
sets \(N = \sum_i Z_i^{\mathrm{val}} - Q\). The restricted method requires
positive even \(N\) and fills \(N/2\) spatial orbitals. With electron density
positive and the Gaussian cores negative, the Poisson source integrates to
\(-Q\). Setting \(V_{G=0}=0\) projects out the mean, equivalent to adding
\(Q/\Omega\) to this source. The electronic XC density is unchanged.
The energy contains no isolated-defect correction.

### GPW SCF cycle

Density matrix \(P\) in a small contracted Gaussian basis \(\{\chi_\mu\}\).
Each SCF cycle:

1. Collocate \(\rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\,\chi_\mu(\mathbf{r})\chi_\nu(\mathbf{r})\)
   onto a uniform real-space grid set by the plane-wave cutoff \(E_{\mathrm{cut}}\).
2. FFT → reciprocal space; solve Poisson for the Hartree potential; evaluate
   \(v_{\mathrm{xc}}[\rho]\) on the grid — \(\mathcal{O}(N\log N)\).
3. Integrate grid potentials back against the Gaussians to form
   \(V_{\mu\nu}^{\mathrm{Hxc}}\); add kinetic + GTH local/nonlocal PP in the
   AO basis; diagonalize (or [OT](gpw-orbital-transformation.md)); rebuild \(P\) by direct
   \(P\)-mixing or DIIS until the residual is \(\le\) `tol`.

`set_local_pp_on_grid(true)` (the default) collocates the local
short-range GTH PP; energy and analytic gradient both read it.

### Kinds, tables and units

A `cpu::gpw::Kind{Element, GaussianBasis(Element, name), GthPotential(Element, name)}`
pairs a basis and a pseudopotential through lookup constructors. Basis/PP
tables are static in-tree headers (`cpu/gpw/basis_data/`, `gpw_tables.h`,
transcribed from CP2K `BASIS_MOLOPT` / `GTH_POTENTIALS`); an unsupported
element or name **throws** (no silent fallback). The XC choice is independent
of the PP name: every functional on this page uses the GTH-PBE rows.

Frame forces are eV/Å and Frame stress `kStress` is eV (Voigt virial σ·Ω);
the CP2K values are in Ha, Ha/Bohr and Ha/Bohr³ (`units::kEvPerAngstromInHartreePerBohr`,
`units::kHartreePerBohrInEvPerAngstrom`, `units::kHartreePerBohr3InEvPerAngstrom3`,
`kHartreeInEv`, `kBohrInAngstrom`).

### Moving atoms on the same grid in Python

Build once for a fixed cell, composition and density cutoff. Each call reads
the current coordinates from the Frame in Å. Moving one H atom by a lattice
vector leaves the periodic energy unchanged. A shorter displacement changes
the bond length, and restoring the coordinate recovers the original forces.

```python
import molpy
import numpy as np
from atomiverse.gpw import GpwDft, Kind

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
for axis, values in zip("xyz", ([2.8, 3.5], [2.7, 3.0], [2.3, 2.6])):
    atoms.insert(axis, np.array(values))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(6.0)

method = GpwDft([Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")], 80, "PBEsol")
method.build(frame)
initial = method.calc_forces(frame)
for x in (2.8 - 6.0, 2.7, 2.8):
    frame["atoms"]["x"][0] = x
    forces = method.calc_forces(frame)
    stress = method.calc_stress(frame)
    print(x, frame.meta["energy"], forces, stress[:3])
np.testing.assert_allclose(forces, initial, atol=1e-10, rtol=0)
```

The printed energy is in eV, forces in eV/Å and compression-positive
diagonal stresses in eV/Å³. `calc_stress(frame)` requires fixed-occupation Γ RKS.
The three shear entries are zero placeholders. The Frame stores the
extensive virial, so divide `frame.meta["stress"]` by the cell volume
to compare with the returned stress.

### Isolated electrostatics (MT)

A finite cubic cell with ordinary periodic Poisson couples a molecule to its
images. Martyna–Tuckerman replaces the reciprocal-space Coulomb kernel so that
the electrostatic potential matches the free-space solution for a charge
density localized inside the cell. `GpwDft` exposes this as
`set_nonperiodic(true)` (CP2K `PERIODIC NONE` / `PSOLVER MT`).

### Water system (water sections)

CP2K getting-started `h2o.inp` geometry, cubic 10 Å cell, MT.

| Atom | \(x\) [Å] | \(y\) [Å] | \(z\) [Å] |
| ---- | ----: | ----: | ----: |
| O | 5.0000 | 5.0000 | 5.0000 |
| H1 | 5.7586 | 5.0000 | 5.5043 |
| H2 | 4.2414 | 5.0000 | 5.5043 |

| Knob | Value |
| ---- | ----- |
| Basis | DZVP-MOLOPT-GTH (O, H) |
| PP | GTH-PBE-q6 (O), GTH-PBE-q1 (H) → 8 valence e⁻, \(n_{\mathrm{occ}} = 4\) |
| Density cutoff | 400 Ry (CP2K: REL_CUTOFF 60 Ry, NGRIDS 4) |
| SCF | direct \(P\)-mixing \(\alpha = 0.3\), `max_iter = 200`, `tol = 1e-7` (EPS_SCF) |
| Spin / BC | closed-shell RKS, Γ only; MT |

```cpp
cpu::Frame frame(3);
const int z[3] = {8, 1, 1};
const double x[3]  = {5.0000, 5.7586, 4.2414};
const double y[3]  = {5.0000, 5.0000, 5.0000};
const double zc[3] = {5.0000, 5.5043, 5.5043};
for (int i = 0; i < 3; ++i) {
    frame.span(kAtom_atomic_number)[i] = z[i];
    frame.span(kAtom_x)[i] = x[i];
    frame.span(kAtom_y)[i] = y[i];
    frame.span(kAtom_z)[i] = zc[i];
}
frame.box = cpu::Box::cubic(10.0);

const cpu::gpw::Kind O{
    molrs::Element::O,
    cpu::gpw::GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-GTH"),
    cpu::gpw::GthPotential(molrs::Element::O, "GTH-PBE-q6")};
const cpu::gpw::Kind H{
    molrs::Element::H,
    cpu::gpw::GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-GTH"),
    cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};

cpu::gpw::GpwDft dft{{O, H}, 400.0, cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);
```

### Diamond Si BCT cell (k-point sections)

| Item | Value |
| ---- | ----- |
| Lattice | \(a = 5.43\) Å (10.26120 Bohr); orthorhombic cell \((a/\sqrt{2},\,a/\sqrt{2},\,a)\) |
| Atoms (fractional) | \((0,0,0)\), \((\tfrac12,\tfrac12,\tfrac12)\), \((\tfrac12,0,\tfrac14)\), \((0,\tfrac12,\tfrac34)\) |
| Basis / PP | DZVP-MOLOPT-GTH / GTH-PBE-q4 → 16 valence e⁻, `n_occ = 8` |
| XC | PBE |

```cpp
const double a = 5.43, at = a / std::sqrt(2.0);   // Å
const double frac[4][3] = {
    {0.0, 0.0, 0.0}, {0.5, 0.5, 0.5}, {0.5, 0.0, 0.25}, {0.0, 0.5, 0.75}};
cpu::Frame frame(4);
for (int i = 0; i < 4; ++i) {
    frame.span(kAtom_atomic_number)[i] = 14;
    frame.span(kAtom_x)[i] = frac[i][0] * at;
    frame.span(kAtom_y)[i] = frac[i][1] * at;
    frame.span(kAtom_z)[i] = frac[i][2] * a;
}
frame.box = cpu::Box::orthorhombic(at, at, a);
const cpu::gpw::Kind si{molrs::Element::Si,
    cpu::gpw::GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
    cpu::gpw::GthPotential(molrs::Element::Si, "GTH-PBE-q4")};
```

**Monkhorst–Pack sampling** (CP2K `&KPOINTS SCHEME MONKHORST-PACK`):
\(\kappa_d = (2r - N_d - 1)/(2 N_d)\), \(r = 1,\ldots,N_d\), so even \(N_d\) is a
Γ-avoiding shifted mesh. `MonkhorstPack::time_reversal` (default on) folds
\(\pm\mathbf{k}\) pairs and doubles the retained weight; explicit fractional
points come from a `KPointList` with relative weights. Matrices
are complex and Bloch-phased (phased lattice sums, Kleinman–Bylander nonlocal,
per-k DIIS); \(E = \sum_{\mathbf{k}} w_{\mathbf{k}} E_{\mathbf{k}}\). With k points
`build()` rejects `set_nonperiodic(true)` and a level shift.

With explicit k points and fixed occupations, DIIS starts from atomic
valence populations when no density is supplied. The first radial
contractions fill in order of angular momentum, with equal populations
across each shell's magnetic sublevels. The initial diagonal density
divides each population by its Bloch overlap \(S_{\mu\mu}(\mathbf{k})\)
and scales the sum to the requested electron count in each spin channel.
This gives \(\mathrm{Tr}(PS)=N\) at every k point, including charged cells.
If the basis lacks shell labels or room for the neutral populations, or
the overlap loses rank, the initial orbitals come from the core Hamiltonian.

### Cell stress convention

Orthorhombic diagonal strain \(\varepsilon_{aa} = \pm h\) at fixed fractional
coordinates (scale \(L_a\) and Cartesian \(r_a\) by \(1\pm h\)); CP2K
`STRESS_TENSOR` sign

\[
\sigma_{aa}
= -\Omega^{-1}\frac{\partial E}{\partial\varepsilon_{aa}}
\approx -\Omega^{-1}\frac{E(+h_a)-E(-h_a)}{2h},
\qquad a\in\{x,y,z\},
\]

with \(E\) in Hartree and \(\Omega\) in Bohr³; positive \(\sigma_{xx}\) when
expanding the box lowers the energy. Voigt order
\((\sigma_{xx},\sigma_{yy},\sigma_{zz},\sigma_{xy},\sigma_{xz},\sigma_{yz})\);
default \(h = 2\times 10^{-3}\) (`set_stress_strain`, axis mask
`set_stress_axes`). Off-diagonal shear is **exactly 0** (orthorhombic only).

- **Analytic, fixed-\(P\) + Pulay.** `GpwDft::calc_stress` and
  `GPWEvaluator::set_compute_stress(true)`: one
  SCF, then central FD of the non-self-consistent Lagrangian at fixed density
  matrix — see [gpw-analytic-stress](#gpw-analytic-stress).
- **Finite differences of converged energies.** Free function `gpw_stress_fd(frame, method, h)`
  [eV/Å³] (or `set_compute_stress(true, /*finite_difference=*/true)`): **6 strained SCF** (2 per diagonal)
  **+ 1** unperturbed SCF.

CP2K prints stress in **bar**: \(1\,\mathrm{Ha/Bohr}^3 = 2.94210107994716\times 10^{8}\,\mathrm{bar}\)
(CP2K internal table; `2.94210107994716e8`).

### Pure-GGA functionals

`XCType::{PADE, PBE, PBEsol, BLYP, RevPBE, RPBE, OptB88VdW}`. All GGAs route through the
shared pointwise engine also used by all-electron RKS,
`evaluate_xc(XCType::…, ρ, σ, …)` (`xc_functional.h`, `is_gga`), and on the
GPW grid through `xc_grid_gga(…, XCType::…)` (`src/cpu/gpw/internal/xc_grid_gga.cpp`,
`xc_grid_gga.h`): closed-shell assembly builds spectral \(\nabla\rho\) and the
divergence of the \(v_\sigma\) flux exactly as for `XCType::PBE`; the `XCType`
selects the kernel. Unit tests compare the kernels with libxc.

The BLYP / PBEsol / revPBE / RPBE sections give Atomiverse energies next to PBE
on the same geometry, basis, PP and cutoff; no CP2K values are recorded for them.

## Oracle

The reference is **CP2K 2026.1** Quickstep GPW (`cp2k.psmp`), which ctest does not
run. Timings use one rank and the same number of cores,
\(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\). Unit tests are under `tests/cpu/gpw/`;
`regressions/` checks forces and stress of periodic H₂ against finite
differences.

## Shared limitations

- **Closed-shell RKS only** — open-shell GPW is [gpw-uks](gpw-uks.md#gpw-uks-o2-gamma);
  hybrids, meta-GGA and GAPW are not covered.
- MT water agrees with CP2K to \(4\times10^{-6}\) Ha and \(2.5\times10^{-5}\)
  Ha/Bohr; the MT screening and grid details differ from CP2K.
- Stress is orthorhombic-diagonal only; off-diagonal Voigt components are
  zero.

## References

- J. VandeVondele, M. Krack, F. Mohamed, M. Parrinello, T. Chassaing,
  J. Hutter, *Comput. Phys. Commun.* **167**, 103 (2005) — CP2K Quickstep;
  GPW forces/stress; MOLOPT / DZVP-MOLOPT-GTH table family.
- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997);
  *Theor. Chem. Acc.* **103**, 124 (1999) — GPW / Quickstep.
- S. Goedecker, M. Teter, J. Hutter, *Phys. Rev. B* **54**, 1703 (1996) — GTH / PADE.
- M. Krack, *Theor. Chem. Acc.* **114**, 145 (2005) — GTH tables.
- J. VandeVondele, J. Hutter, *J. Chem. Phys.* **127**, 114105 (2007) — MOLOPT.
- G. J. Martyna, M. E. Tuckerman, *J. Chem. Phys.* **110**, 2810 (1999) — MT Poisson.
- H. J. Monkhorst, J. D. Pack, *Phys. Rev. B* **13**, 5188 (1976) — MP k sampling.
- O. H. Nielsen, R. M. Martin, *Phys. Rev. B* **32**, 3780 (1985) — stress.
- J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE form.
- CP2K manual: FORCE_EVAL / QS stress tensor section (`STRESS_TENSOR NUMERICAL` /
  `ANALYTICAL`); `&MGRID` CUTOFF / REL_CUTOFF / NGRIDS; `&KPOINTS SCHEME MONKHORST-PACK`.
- Narrative: [Ch. 9 GPW](../ch09-gpw.md); example `examples/cpp/10_gpw.cpp`;
  roadmap [dft.md](../../roadmap/dft.md).

## gpw-forces-water — Γ analytic forces — H₂O / PBE (MT) {#gpw-forces-water}

Analytic nuclear forces on isolated water, compared with CP2K Quickstep
`ENERGY_FORCE`. `GpwDft` (water setup above) bound by
`GPWEvaluator(std::move(dft), /*compute_forces=*/true)` in `cpu::Evaluate`;
forces land in `frame.span(kAtom_f*)` [eV/Å] after one SCF + gradient.

### Method

\[
\mathbf{F}_A = -\frac{\partial E}{\partial \mathbf{R}_A}
= \mathbf{F}_A^{\mathrm{HF}} + \mathbf{F}_A^{\mathrm{Pulay}} + \mathbf{F}_A^{\mathrm{grid/core}},
\]

Hellmann–Feynman collects the explicit \(\mathbf{R}_A\)-dependence of the
Hamiltonian (local PP, nonlocal projectors, nuclear–electron terms); Pulay is
the energy-weighted density matrix contracted with \(\partial S/\partial R_A\);
grid/core terms cover the collocated short-range local PP.

Energy and gradient use the same `local_pp_on_grid` setting.

```cpp
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);
cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(eval);
driver.build();
driver.run(frame);
// kEnergy [eV]; eval.last_energy_hartree() [Ha]
// kAtom_fx/y/z [eV/Å] → Ha/Bohr via units::kEvPerAngstromInHartreePerBohr
```

### Validation

`RUN_TYPE ENERGY_FORCE` ([`h2o_forces_mt.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/h2o_forces_mt.inp)), Cartesian forces
[Ha/Bohr].

| Quantity | CP2K | Tol | Notes |
| -------- | ---: | --- | ----- |
| \(E_{\mathrm{tot}}\) [Ha] | **−17.21233715058673** | \(1\times 10^{-3}\) Ha | |
| \(F_{\mathrm{O}}\) [Ha/Bohr] | \((-6.62274644\times 10^{-8},\,-1.03414433\times 10^{-6},\,-8.96660013\times 10^{-2})\) | max component \(1\times 10^{-3}\) | |
| \(F_{\mathrm{H1}}\) [Ha/Bohr] | \((+5.16349669\times 10^{-2},\,-2.88080683\times 10^{-9},\,+4.49073908\times 10^{-2})\) | same | |
| \(F_{\mathrm{H2}}\) [Ha/Bohr] | \((-5.16349704\times 10^{-2},\,-2.33864544\times 10^{-10},\,+4.49073720\times 10^{-2})\) | same | |
| \(\|\sum_A\mathbf{F}_A\|\) [Ha/Bohr] | CP2K print residual \(\sim 1.5\times 10^{-4}\) | \(\le 5\times 10^{-4}\) | grid residual, not zero |

| Measured | Value |
| ------ | ----: |
| max\|F_atv − F_cp2k\| | **2.5×10⁻⁵** Ha/Bohr |
| \|∑F\| | **1.8×10⁻⁴** Ha/Bohr |
| \|ΔE\| | **4.2×10⁻⁶** Ha |
| SCF iterations | **9** |

The component tolerance \(1\times 10^{-3}\) Ha/Bohr is set by grid /
multigrid / mixing residuals, not chemical accuracy; the physical \(|F|\) on
O\(_z\) is \(\sim 0.09\) Ha/Bohr.

### Performance

Single rank, 4 OMP threads, `OMP_PROC_BIND=close`.

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | -----------------------: | ----: |
| H₂O GPW ENERGY_FORCE | **11.2** | **39.9** | **3.56** |

### Limitations

- Isolated MT water only. For phonons see
  [fd-phonon-supercell](response-phonons.md#fd-phonon-supercell).

## gpw-stress-water — Γ cell stress vs CP2K NUMERICAL — H₂O / PBE (MT) {#gpw-stress-water}

Cell stress on isolated water against CP2K `STRESS_TENSOR NUMERICAL`.
`GPWEvaluator(std::move(dft), /*compute_forces=*/false)` with
`set_compute_stress(true)` and `eval.method().set_stress_strain(2e-3)`; stress on
the Frame as `kStress` [eV] and in `last_stress_ha_bohr3()` [Ha/Bohr³]. The code
below takes the analytic fixed-\(P\) path;
`set_compute_stress(true, /*finite_difference=*/true)` takes the finite differences.

**Why NUMERICAL, not ANALYTICAL.** On this nonperiodic MT water, CP2K
`STRESS_TENSOR ANALYTICAL` reports diagonals of order \(-3\times 10^{5}\) bar
while `NUMERICAL` reports order \(+10^{3}\) bar. Atomiverse matches
**NUMERICAL** in magnitude and sign after the convention above. CP2K prints
`STRESS| Numerical stress tensor [bar]` with xx ~ +6.46e3, zz ~ +3.74e3,
yy ~ +3.89.

```cpp
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);
eval.set_compute_stress(true);
eval.method().set_stress_strain(2e-3);
// … cpu::Evaluate as in gpw-forces-water …
// kStress [eV] Voigt virial σ·Ω; eval.last_stress_ha_bohr3() [Ha/Bohr³]
```

### Validation

`RUN_TYPE ENERGY_FORCE` + `STRESS_TENSOR NUMERICAL`
([`h2o_stress_mt_num.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/h2o_stress_mt_num.inp)).

| Quantity | CP2K | Tol | Notes |
| -------- | -------: | --- | ----- |
| \(E_{\mathrm{tot}}\) [Ha] | **−17.212337150586624** | \(1\times 10^{-3}\) Ha | |
| \(\sigma_{xx}\) [Ha/Bohr³] | **2.195224914616×10⁻⁵** | max diag \(5\times 10^{-6}\) | From \(+6.45857359202\times 10^{3}\) bar |
| \(\sigma_{yy}\) [Ha/Bohr³] | **1.321554147453×10⁻⁸** | same | From \(+3.88814588443\) bar |
| \(\sigma_{zz}\) [Ha/Bohr³] | **1.270036962196×10⁻⁵** | same | From \(+3.73657711805\times 10^{3}\) bar |
| \(\sigma_{xy},\sigma_{xz},\sigma_{yz}\) | \(\sim 10^{-14}\)–\(10^{-15}\) | \(10^{-8}\) | ATV exactly 0 |

| Measured | Value |
| ------ | ----: |
| max\|\(\sigma_{\mathrm{diag,atv}}-\sigma_{\mathrm{cp2k}}\)\| | **9.4×10⁻⁹** Ha/Bohr³ |
| \|ΔE\| | **4.2×10⁻⁶** Ha |
| SCF iterations | **9** |

### Performance

Single rank, 4 OMP threads, `OMP_PROC_BIND=close`. The ATV times are for the
finite differences (7 SCFs).

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | Caveat |
| ---- | ------------------------: | -----------------------: | ----: | ------ |
| H₂O GPW ENERGY_FORCE baseline | **10.15** | **48.2** | **4.75** | one CP2K SCF |
| H₂O GPW full NUMERICAL stress | **~87** | **48.2** | **~0.55** | finite differences on both sides |

### Limitations

- Isolated MT water; periodic solid stress is
  [gpw-kpoint-stress](#gpw-kpoint-stress) /
  [pw-analytic-stress-si](pw-rks.md#pw-analytic-stress-si); variable-cell is
  [gpw-variable-cell-molopt](gpw-variable-cell.md#gpw-variable-cell-molopt).

## gpw-analytic-stress — Γ analytic fixed-P stress — H₂O / PBE (MT) {#gpw-analytic-stress}

**Hellmann–Feynman fixed-\(P\) cell stress** for closed-shell Γ-point GPW:
one SCF, then central FD of the non-self-consistent Lagrangian

\[
E_L[P,W;\varepsilon]
  = \mathrm{Tr}(P\,T) + \mathrm{Tr}(P\,V_{\mathrm{pp}})
  + E_{\mathrm{es}}[\rho_P] + E_{\mathrm{xc}}[\rho_P] + E_{\mathrm{disp}}
  - \mathrm{Tr}(W\,S)
\]

under orthorhombic diagonal strain at fixed fractional coordinates. The
\(-\mathrm{Tr}(W\,S)\) term is the Pulay contribution
(\(W = \sum_i 2\varepsilon_i c_i c_i^\top\)). Scope: closed-shell Γ RKS,
the same local PP as the SCF, an optional dispersion energy, and an axes mask
(`set_stress_axes`). There is no shear or triclinic stress. See
[gpw-kpoint-stress](#gpw-kpoint-stress) for k points and
[gpw-uks-stress](gpw-uks.md#gpw-uks-stress) for open shells.

```cpp
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);
eval.set_compute_stress(true);  // analytic (default)
eval.method().set_stress_strain(2e-3);
// … cpu::Evaluate …
const auto& s = eval.last_stress_ha_bohr3();   // Ha/Bohr³ Voigt

// Finite differences with the same settings
const auto sfd = cpu::gpw::gpw_stress_fd(frame, eval.method(), /*h=*/2e-3);  // eV/Å³
```

### Validation

| Quantity | Value | Tol |
| ---- | ----- | --- |
| \(E_{\mathrm{tot}}\) of CP2K | −17.212337150586624 Ha | \(1\times 10^{-3}\) Ha |
| max\|\(\sigma_{\mathrm{an}}-\sigma_{\mathrm{fd}}\)\| diag | **3.1×10⁻¹⁰** Ha/Bohr³ | **1×10⁻⁵** Ha/Bohr³ |
| Off-diagonal analytic | 0 | \(1\times 10^{-8}\) Ha/Bohr³ |
| Frame `kStress` | = σ·Ω in eV | unit-conversion check |

[gpw-stress-water](#gpw-stress-water) compares the same stress with CP2K.

## gpw-water-pbe-mt — Γ-RKS energy — H₂O / PBE (MT) {#gpw-water-pbe-mt}

Total energy of isolated water (water setup above) through
`GPWEvaluator(std::move(dft))` and `cpu::single_point(frame, eval)`.

```cpp
cpu::gpw::GPWEvaluator eval(std::move(dft));
cpu::single_point(frame, eval);
const double e_ha = eval.last_energy_hartree();   // [Hartree]
const bool ok = eval.last_result().converged;
```

### Validation

Reference: CP2K Quickstep getting-started `h2o.inp` family (same geometry,
DZVP-MOLOPT-GTH + GTH-PBE, CUTOFF 400, PERIODIC NONE / PSOLVER MT, PBE).
`examples/cpp/10_gpw.cpp` and [Ch. 9](../ch09-gpw.md) run the same molecule.

| Term (CP2K) | Ha |
| ---- | ---: |
| self energy | −44.34715500 |
| core Hamiltonian | +13.07138998 |
| Hartree | +18.34339895 |
| XC | −4.27997143 |
| **total** | **−17.21233714458516** |

| Quantity | Atomiverse | CP2K | Tol |
| -------- | ---------: | ---: | --- |
| \(E_{\mathrm{tot}}\) | **−17.2123413135 Ha** | **−17.21233714458516 Ha** | **\(1\times 10^{-3}\) Ha** |
| \(\lvert\Delta E\rvert\) | 4.2×10⁻⁶ Ha | — | < 1 mHa |

## gpw-kpoint-stress — analytic stress at k-points — diamond Si / PBE {#gpw-kpoint-stress}

Hellmann–Feynman fixed-\(P_k\) analytic cell stress on the Si BCT cell with
MP sampling. `GpwDft::calc_stress(frame)` [eV/Å³] (also writes `kStress` /
`kEnergy`) is the analytic stress; `gpw_stress_fd` checks it. The
driver-facing equivalent is `GPWEvaluator::set_compute_stress(true)` in
`cpu::Evaluate`; this section calls the method directly.

### Method

After one converged SCF, store \(C_{\mathrm{occ},k}\) and \(\varepsilon_{ik}\)
→ rebuild \(P_k\) and \(W_k = \sum_i 2\varepsilon_{ik}\,c_{ik}c_{ik}^\dagger\)
per k. Under \(\varepsilon_{aa}=\pm h\) rebuild \(S_k\), \(T_k\),
\(V_{\mathrm{nl}}^k\), grid, Poisson and XC, and evaluate (without
re-converging the SCF)

\[
E_L[\{P_k\},\{W_k\};\varepsilon]
  = \sum_k w_k\Bigl(
      \mathrm{Tr}(P_k T_k)
    + \mathrm{Tr}(P_k V_{\mathrm{pp}}^k)
    - \mathrm{Tr}(W_k S_k)
    \Bigr)
    + E_{\mathrm{es}}[\rho_P]
    + E_{\mathrm{xc}}[\rho_P]
    + E_{\mathrm{disp}},
\]

then apply the stress convention above with \(E_L\).

| Knob | Value |
| ---- | ----- |
| Density cutoff | 100 Ry |
| k mesh | MP \(1\times1\times2\) (\(\kappa_z = \pm 1/4\)); time reversal → 1 irreducible k |
| SCF | DIIS, `tol` \(1\times 10^{-8}\) Ha, `eps_default` \(1\times 10^{-7}\), `max_iter` 60 |
| Strain step | \(h = 2\times 10^{-3}\) |

```cpp
auto make_cfg = [&] {
    cpu::gpw::GpwDft m{{si}, 100.0, cpu::xc::XCType::PBE};
    m.set_max_iter(60);
    m.set_convergence(1e-8);
    m.set_eps_default(1e-7);
    m.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});
    return m;
};
cpu::gpw::GpwDft energy = make_cfg();
energy.build(frame);
const auto& er = energy.calc_energy(frame);            // er.energy_ha [Ha], er.C_occ_k

cpu::gpw::GpwDft sm = make_cfg();
sm.set_stress_strain(2e-3);
cpu::Frame sframe = frame;                     // stress writes kStress / kEnergy
sm.build(sframe);
auto san = sm.calc_stress(sframe);                  // analytic [eV/Å³]
auto sfd = cpu::gpw::gpw_stress_fd(frame, make_cfg(), 2e-3);  // finite differences [eV/Å³]
// compare in Ha/Bohr³: divide by units::kHartreePerBohr3InEvPerAngstrom3
```

### Validation

| Quantity | Measured | Tol |
| -------- | -------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−15.3483030055** | \(1\times 10^{-3}\) Ha |
| \(\sigma_{xx}=\sigma_{yy}\) analytic [Ha/Bohr³] | **8.83163553×10⁻⁴** | \(1\times 10^{-4}\) |
| \(\sigma_{zz}\) analytic [Ha/Bohr³] | **2.60975666×10⁻⁴** | \(1\times 10^{-4}\) |
| max\|\(\sigma_{\mathrm{an}}-\sigma_{\mathrm{fd}}\)\| diag | **7.2×10⁻⁸** | \(1\times 10^{-4}\) |
| Off-diagonal | 0 | \(1\times 10^{-8}\) |
| SCF iterations | **6** | — |

CP2K values for a multigrid variant are in the
[`gpw-kpoint-stress` record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-kpoint-stress).

### Performance

\(T_{\mathrm{ATV}}\) ≈ **171** s (OMP=8, Release) for the analytic stress and the
finite differences; the analytic stress alone is one SCF + fixed-\(P_k\) samples.

### Limitations

- 100 Ry, \(1\times1\times2\) is not converged for bulk Si stress.

## gpw-multigrid-kpoints — multi-k with REL_CUTOFF multigrid — diamond Si / PBE {#gpw-multigrid-kpoints}

Closed-shell PBE with MP sampling **and** CP2K-style `CUTOFF` / `REL_CUTOFF`
multigrid product collocation (`GpwDft::set_k_points`,
`set_grid`, `set_eps_default`). The Si BCT cell with MP 2×2×2
TR-folded, CUTOFF 150 Ry, NGRIDS 4 and REL_CUTOFF 60 Ry is compared with CP2K.
Γ multigrid is [gpw-uks-multigrid](gpw-uks.md#gpw-uks-multigrid).

### Method

**Multigrid (`&MGRID`).** The finest of the `ngrids` geometrically spaced
levels uses `CUTOFF`. A primitive-pair product goes to the coarsest level
whose cutoff meets `REL_CUTOFF` times the sum of the two exponents, or to the
finest level if the required cutoff exceeds it. Per-level
densities are **prolonged spectrally (FFT)** to the fine grid; Hartree + XC
run there; the fine potential is **restricted** (exact adjoint) back to each
level — so the KS matrix stays the gradient of the collocated energy.

**Bloch sampling over the same product list.** Each product's periodic
ket-image shift **t** becomes a phase index:

- density weight per product from the real-space stack
  \(D(t) = \sum_k w_k \,\mathrm{Re}\!\left[P^k e^{-2\pi i\,\kappa\cdot t}\right]\)
  (Γ limit: \(D(t) = P\));
- integrated potential lands in real per-cell stacks \(V_t\), phase-summed
  per k into the Hermitian KS matrix \(V^k = \sum_t e^{+2\pi i\,\kappa\cdot t}\, V_t\).

`time_reversal = true` folds 8 k to 4 k with doubled weights; full mesh and
folded mesh agree machine-exactly (\(\lvert\Delta\rvert\) ≤ 3e-14 Ha).

**Product screening is mass-aware.** Screening whole products at
`eps_default` as a *value* threshold discards integrated mass up to
\((\pi/p)^{3/2}\approx 70\times\) that value per product, and a periodic cell
holds thousands of image pairs at threshold: on this system a raw value
screen integrates the density to 15.910 of 16 e⁻ (~0.09 e⁻ lost) and leaves
the SCF 4.1e-2 Ha off single grid. The internal margin
`kProductMassMargin = 1e-4` (`internal/multigrid.cpp`, Γ and k paths alike)
prevents this.

```cpp
cpu::gpw::GpwDft m{{si}, 150.0, cpu::xc::XCType::PBE};   // CP2K CUTOFF
m.set_grid(4, 60.0);  // NGRIDS
m.set_max_iter(60);
m.set_convergence(1e-8);
m.set_eps_default(1e-7);
m.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});  // 4 k, w = ¼
m.build(frame);
const auto& r = m.calc_energy(frame);   // r.energy_ha, r.converged, r.k_frac / r.k_weights / r.eps_k
```

### Validation

| Quantity | CP2K | Atomiverse | Tol | Notes |
| -------- | ---: | ---------: | --- | ----- |
| \(E_{\mathrm{tot}}\) [Ha], NGRIDS 4 | **−15.802416412503845** | −15.8024623094 | **1e-3 Ha** | \(\lvert\Delta E\rvert\) = 4.6×10⁻⁵ Ha |
| \(E_{\mathrm{tot}}\) [Ha], NGRIDS 1 | −15.802416412655166 | −15.8023941156 | 1e-3 Ha | |

SCF: DIIS depth 6, tol 1e-8 Ha, `EPS_DEFAULT 1e-7` on both sides; CP2K
converges in 13 steps
(`ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]     -15.802416412503845`).

Identities of the k path:

| Identity | Measured |
| --- | --- |
| Γ-limit: explicit k = (0,0,0) mg k-path vs Γ mg product path (95 Ry) | 2.0e-14 Ha |
| Time reversal: full 8k vs TR-folded 4k (95 / 60 / 40 Ry mg) | ≤ 2.8e-14 Ha |

Unit tests in `internal/test_multigrid.cpp` (`Multigrid.*Cells*`) check the same
identities for the density and the matrices.

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | Caveat |
| ---- | ------------------------: | -----------------------: | ----: | ------ |
| Si BCT4 PBE, MP 2×2×2 TR, 150 Ry, NGRIDS 4 | **23.6** | **38.6** | **1.6** | CP2K: 1 rank × OMP 4 ([`si_kpoints_mg.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-multigrid-kpoints/si_kpoints_mg.inp)); ATV: Release, OMP 8 |

## mpi-gpw-scaling-4rank — MPI k-point round-robin — Si / 4 ranks {#mpi-gpw-scaling-4rank}

MPI k-point round-robin for the multi-k RKS SCF, matching the plane-wave
pattern in `cpu::pw`:

\[
i_k \in \{\,r,\; r+P,\; r+2P,\; \ldots\,\},
\quad r = \mathrm{rank},\; P = n_{\mathrm{procs}}.
\]

Each rank collocates only its local Bloch density contribution, builds and
diagonalizes \(H_{k}\) for those points, and accumulates weighted kinetic /
nonlocal traces, followed by `MPI_Allreduce(SUM)` on \(\rho(\mathbf{r})\)
(full real-space grid), on \(E_{\mathrm{kin}}\), \(E_{\mathrm{nl}}\) and on the
Pulay \(B_{ij}\) block inside k-DIIS, and `MPI_Allreduce(MAX)` on the DIIS
residual norm — every rank obtains the **same** total energy and SCF
trajectory. With MPI not initialized or `nprocs == 1` the distributed branches
are inactive and the path is bit-identical to the serial k-path. Setup of
\(S_k\), \(T_k\), \(V_{\mathrm{nl}}^k\) and the pre-summed complex
basis-on-grid stays **replicated**; the real-space grid and FFT are not
distributed. Requires `-DATV_USE_MPI=ON`.

```cpp
cpu::gpw::GpwDft m{{si}, 80.0, cpu::xc::XCType::PBE};
m.set_max_iter(40);
m.set_convergence(1e-7);
m.set_eps_default(1e-6);
m.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});
m.build(frame);
const auto& r = m.calc_energy(frame);
// r.energy_ha identical on every rank; r.n_kpts == 4; sum of r.n_kpts_local == n_kpts
```

### Validation

The check is an identity: 1 and 4 ranks must give the same energy,
\(|E_1 - E_4| \le 10^{-8}\) Ha, and the same `n_kpts`.

## gpw-blyp-water — Γ-RKS BLYP — H₂O (MT) {#gpw-blyp-water}


Water setup above with `XCType::BLYP`, run directly as
`dft.build(frame); dft.calc_energy(frame)` (`GpwResult::energy_ha` [Ha]). BLYP (Becke,
*Phys. Rev. A* **38**, 3098 (1988) + Lee–Yang–Parr, *Phys. Rev. B* **37**, 785
(1988)) is the pure GGA

\[
E_{\mathrm{xc}}^{\mathrm{BLYP}}[\rho] = E_{\mathrm{x}}^{\mathrm{B88}}[\rho] + E_{\mathrm{c}}^{\mathrm{LYP}}[\rho],
\]

libxc `GGA_X_B88` + `GGA_C_LYP`, CP2K `XC_FUNCTIONAL BLYP`; on the grid
`xc_grid_blyp = xc_grid_gga(…, XCType::BLYP)`. This is the GPW BLYP path,
distinct from all-electron [blyp-water-sto3g](scf-rks.md#blyp-water-sto3g).

### Validation

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{BLYP}}\) | **−17.1982199606 Ha** (9 iterations) |
| \(E_{\mathrm{PBE}}\) ([gpw-water-pbe-mt](#gpw-water-pbe-mt)) | −17.2123413135 Ha |

UKS + BLYP is [gpw-uks-blyp](gpw-uks.md#gpw-uks-blyp).

## gpw-kpoint-forces — analytic forces at k-points — H₂ / PADE (MP 1×1×2) {#gpw-kpoint-forces}


Periodic multi-k RKS with **analytic ionic forces** on a compressed H₂ bond:
`GpwDft` with a k mesh, then `calc_forces(frame)` (SCF + one gradient pass,
`kAtom_f*` [eV/Å]). One SCF on the complex Bloch path builds \(S_k\), \(T_k\),
nonlocal PP and grid \(\chi^k\) (`kpoints.h`); the gradient assembles
Hellmann–Feynman + Pulay terms k-summed with weights,
\(\mathbf{F}_A = \sum_{\mathbf{k}} w_{\mathbf{k}} \mathbf{F}_A(\mathbf{k})\), with
\(P_k\) and \(W_k\) rebuilt from `GpwResult::C_occ_k` (`internal/gpw_forces.h`).
AO-centre derivatives use the Gaussian raising/lowering identity;
operator-centre derivatives follow translational invariance. At SCF
stationarity this is \(-\nabla_{\mathbf{R}}E\) of the same multi-k functional
(shown by central FD).

| Knob | Value |
| ---- | ----- |
| Positions [Bohr] | H1 \((5.5, 6.0, 6.0)\), H2 \((6.5, 6.0, 6.0)\) (1.0 Bohr compressed bond along \(x\)) |
| Cell | cubic 12 Bohr, periodic |
| XC / basis / PP | PADE LDA / DZV-GTH-PADE (in-tree) / GTH-PADE-q1 |
| Cutoff | 100 Ry, single grid |
| k mesh | MP \(1\times 1\times 2\), TR on → one \(\kappa_z = \pm 1/4\) class, weight 1 |
| SCF | `tol` \(1\times 10^{-8}\), `max_iter` 60, `n_occ = 1`, `eps_default = 1e-8` |

```cpp
cpu::gpw::GpwDft m{{cpu::gpw::Kind{molrs::Element::H,
    cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
    cpu::gpw::GthPotential(molrs::Element::H, "GTH-PADE-q1")}}, 100.0, cpu::xc::XCType::PADE};
m.set_convergence(1e-8);
m.set_max_iter(60);
m.set_eps_default(1e-8);
m.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});
frame.box = cpu::Box::cubic(12.0 * units::kBohrInAngstrom);   // positions in Bohr × kBohrInAngstrom
m.build(frame);
m.calc_forces(frame);   // kAtom_f* [eV/Å]; / units::kHartreePerBohrInEvPerAngstrom → Ha/Bohr
```

### Validation

The analytic forces are compared with finite differences of the k-path energy.
CP2K has no DZV-GTH-PADE basis, so there is no CP2K value.

| Check | Result | Notes |
| ----- | -----: | ----- |
| max\|F_analytic − F_fd\| | **\(5.98\times 10^{-6}\)** Ha/Bohr | Off-symmetry geometry; \(h=10^{-3}\) Bohr; 120 Ry; OMP=8 |
| Explicit-Γ vs real Γ forces | **\(1.1\times 10^{-10}\)** Ha/Bohr | Complex path at \(\kappa=0\) against the real one |
| \|∑F\| | \(\sim 3\times 10^{-14}\) Ha/Bohr | Exact Newton-3 |

| Quantity | Atomiverse | Tol |
| -------- | ---------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−1.056746877409** (8 iterations) | \(1\times 10^{-5}\) Ha |
| \(F_{0x}\) / \(F_{1x}\) [Ha/Bohr] | **−0.2412737187** / **+0.2412737187** | \(1\times 10^{-5}\) |
| \(F_y, F_z\) | \(\sim 0\) | \(\le 10^{-6}\) |
| \|∑F\| [Ha/Bohr] | \(\sim 10^{-14}\) | \(\le 10^{-6}\) |

k-UKS energy is [gpw-kpoints-uks](gpw-uks.md#gpw-kpoints-uks);
Γ UKS forces are [gpw-uks-forces](gpw-uks.md#gpw-uks-forces).

## gpw-metallic-smearing — Fermi–Dirac smearing — BCC Na / multi-k {#gpw-metallic-smearing}


Fractional band occupations with a chemical potential \(\mu\) shared over all
k. `GpwDft::set_smearing` takes the kind (`Smearing::fermi_dirac` /
`methfessel_paxton`), the width [Ry] and the Methfessel–Paxton order;
results `GpwResult::{energy_ha, e_fermi, n_elec_occ, e_entropy}`. Occupations
reuse the plane-wave fill (`electronic/smearing.h`: Fermi
bisection + FD / MP kernels). `calc_forces` and
`calc_stress` accept smearing. Plane waves:
[pw-smearing-al](pw-smearing.md#pw-smearing-al).

### Method

Spinless \(f(x)\in[0,1]\), \(x = (\varepsilon-\mu)/\sigma\), doubled to band
occupation \(f_b\in[0,2]\); \(\sigma\) = `degauss` converted to Hartree.
Fermi–Dirac \(f = 1/(1+e^{x})\); Methfessel–Paxton series of order `mp_order`.
Fermi bisection fixes

\[
n_{\mathrm{elec}} = \sum_{k,b} w_k\, f_b(\varepsilon_{kb},\mu,\sigma) = Z_{\mathrm{val}}\cdot N_{\mathrm{atoms}}
\]

(\(Z_{\mathrm{val}}=9\) per Na → \(N_e = 18\)). The SCF total is the Mermin
free energy

\[
F = E_{\mathrm{KS}} - TS,\qquad
E_{\mathrm{entropy}} = -TS = -\sigma\sum_{k,b} w_k\, s_{kb},
\]

with FD entropy \(s = -2[f\ln f+(1-f)\ln(1-f)]\) in band form; `energy_ha` [Ha]
is \(F\), `e_entropy` the \(-TS\) piece, `e_fermi` \(\mu\) [Ha], `n_elec_occ`
\(\sum w f\). GPW fills the full AO spectrum, so there is no number of empty
bands to choose. `Smearing::none` keeps integer fillings. Smearing
uses Bloch orbitals at any sampling, for closed and open shells, but not together
with `set_orbital_transformation`. `set_smearing` throws for a width that is not positive, an order below 1 and
Gaussian smearing, which GPW does not have. Plane waves:
[pw-uks-fe-smearing](pw-smearing.md#pw-uks-fe-smearing).

References: N. D. Mermin, *Phys. Rev.* **137**, A1441 (1965); M. Methfessel,
A. T. Paxton, *Phys. Rev. B* **40**, 3616 (1989).

```cpp
const double a = 4.225;   // BCC Na conventional cubic [Å]; Na at (0,0,0), (½,½,½)
cpu::gpw::GpwDft m{{cpu::gpw::Kind{molrs::Element::Na,
    cpu::gpw::GaussianBasis(molrs::Element::Na, "DZVP-MOLOPT-SR-GTH"),
    cpu::gpw::GthPotential(molrs::Element::Na, "GTH-PBE-q9")}}, 150.0, cpu::xc::XCType::PADE};
m.set_max_iter(80);
m.set_convergence(1e-6);
m.set_eps_default(1e-7);
m.set_mixing(0.4);
m.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});
m.set_smearing(ATV::electronic::Smearing::fermi_dirac, 0.02);  // Ry (≈ CP2K ELECTRONIC_TEMPERATURE 3157.75 K)
m.build(frame);
const auto& r = m.calc_energy(frame);   // r.energy_ha = F [Ha], r.e_fermi, r.n_elec_occ, r.e_entropy
```

### Validation

PADE, 150 Ry single grid, MP \(2\times2\times2\) TR, DIIS 6,
`tol = 1e-6` Ha, `eps_default = 1e-7`, mixing 0.4.

| Quantity | Atomiverse | Tol | Notes |
| -------- | ---------: | --- | ----- |
| Free energy \(F\) | **−92.1263307373 Ha** | **\(10^{-4}\) Ha** | |
| \(N_{\mathrm{occ}}=\sum w f\) | **18.0** | \(10^{-5}\) | valence count |
| \(E_F\) | **0.055826 Ha** | — | |
| \(-\sigma S\) | **−2.26×10⁻⁴ Ha** | — | |
| SCF iterations | 7 | — | |

CP2K 2026.1 (`cp2k.psmp`, source 85b8a9b49c) gives, for the same crystal
([`na_bcc_fermi_dirac_energy.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-metallic-stress/na_bcc_fermi_dirac_energy.inp): GPW, PADE,
`GTH-PBE-q9` + `DZVP-MOLOPT-SR-GTH`, `&SMEAR METHOD FERMI_DIRAC`,
\(T_e = 3157.75\) K, MP \(2\times2\times2\), CUTOFF / REL_CUTOFF 150 / 40 Ry,
NGRIDS 4, Broyden): \(E_{\mathrm{tot}}\) **−92.76593904 Ha** (8 SCF steps),
Fermi energy **0.054489 Ha**. The energies are not
comparable: the grid, multigrid and `EPS_DEFAULT` differences give a ~0.6 Ha gap.

Wall: CP2K **89.51** s, ATV **0.999** s (`OMP_NUM_THREADS=4`, single rank), with
different grids.

### Weighted metallic forces in Python

For displaced FCC aluminium use the short-range basis listed under Al in
CP2K BASIS_MOLOPT. A positive Fermi–Dirac width is twice the thermal energy
in Hartree because the argument is in Ry. The four explicit points below
share one chemical potential. The weights are normalized by the solver.

```python
import molpy
import numpy as np
from atomiverse.gpw import GpwDft, Kind, KPointList

bohr = 0.529177210903
xyz = np.array([[0.10, 0.06, -0.04], [0, 3.825, 3.825], [3.825, 0, 3.825], [3.825, 3.825, 0]])
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(7.65 * bohr)
atoms = molpy.Block()
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column * bohr)
atoms.insert("atomic_number", np.full(4, 13, dtype=np.uint32))
frame["atoms"] = atoms
method = GpwDft([Kind(13, "DZVP-MOLOPT-SR-GTH", "GTH-PBE-q3")], 300, "PBE")
points = [(0.25, 0, 0), (-0.25, 0, 0), (0, 0.25, 0.25), (0, -0.25, -0.25)]
method.set_k_points(KPointList(points, weights=[1, 1, 2, 2]))
method.set_smearing("fermi_dirac", width_ry=2 * 3.166811563e-6 * 3000)
method.set_eps_default(1e-13)
method.set_convergence(tol=1e-10, residual=1e-8)
method.set_mixing(0.3)
method.set_local_pp_on_grid(False)
method.build(frame)
forces = method.calc_forces(frame)
result = method.last_result
print(result.energy_ha, result.iterations, forces)
print(np.dot(result.k_weights, np.sum(result.f_k, axis=1)))  # 12 electrons
```

Read `last_result` immediately after `calc_forces` to inspect the same SCF.
The snapshot holds the free energy in Hartree, including −TS. The electronic
Frame stores that energy in eV and its fx, fy and fz columns match the
returned array in eV/Å. Multiply by `bohr / 27.211386245988` to compare
with CP2K forces in Hartree/Bohr. At fixed electron count the occupation
derivatives cancel against the entropy derivative. Do not add an entropy
force.

## gpw-pbesol-si — Γ-RKS PBEsol — Si₂ {#gpw-pbesol-si}


PBEsol (Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008)) is PBE with
solid-state parameters; PW92 LDA correlation is unchanged and PBEsol ≡ PBE at
\(\sigma = |\nabla\rho|^2 = 0\). libxc / CP2K `GGA_{X,C}_PBE_SOL` /
`XC_FUNCTIONAL PBEsol`; `XCType::PBEsol`.

| Piece | PBE | PBEsol |
| ----- | --: | -----: |
| Exchange \(\mu\) | \(0.21951\) | \(10/81\) |
| Exchange \(\kappa\) | \(0.804\) | \(0.804\) |
| Correlation \(\beta\) | \(0.066725\) | \(0.046\) |

### Si₂ fragment (shared with gpw-revpbe-si)

| Item | Value |
| ---- | ----- |
| System | Si₂ diamond fragment in a periodic cubic \(a = 5.43\) Å cell |
| Positions [Å] | \((0,0,0)\), \((a/4,a/4,a/4) = (1.3575,1.3575,1.3575)\) |
| Basis / PP | DZVP-MOLOPT-GTH / GTH-PBE-q4 (zion 4) → 8 e⁻, `n_occ = 4` |
| Cutoff | **200 Ry** |
| SCF | mixing 0.3, level shift 0.3 Ha (small gap), `max_iter` 200, `tol` 1e-6 |

Bulk Si is in the k-point sections.

```cpp
constexpr double a = 5.43;
cpu::Frame frame(2);
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 14;
    frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = i * a / 4.0;
}
frame.box = cpu::Box::cubic(a);
cpu::gpw::GpwDft m{{si}, 200.0, cpu::xc::XCType::PBEsol};
m.set_max_iter(200);
m.set_convergence(1e-6);
m.set_mixing(0.3);
m.set_level_shift(0.3);  // Ha
m.build(frame);
const auto& r = m.calc_energy(frame);   // or GPWEvaluator + cpu::single_point
```

### Validation

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{PBEsol}}\) | **−7.5620428426 Ha** (59 iterations) |
| \(E_{\mathrm{PBE}}\) | −7.5965977000 Ha |

Plane-wave PBE on Si: [pw-pbe-gga-si](pw-rks.md#pw-pbe-gga-si).

## gpw-revpbe-si — Γ-RKS revPBE — Si₂ {#gpw-revpbe-si}


revPBE (Zhang & Yang, *Phys. Rev. Lett.* **80**, 890 (1998)) revises PBE
exchange to \(\kappa = 1.245\), keeping \(\mu = 0.21951\), \(\beta = 0.066725\)
and PW92 correlation; the larger \(\kappa\) softens the exchange enhancement at
finite \(\sigma\), and revPBE ≡ PBE at \(\sigma = 0\). libxc / CP2K
`GGA_X_PBE_R` + `GGA_C_PBE` / `XC_FUNCTIONAL revPBE`; `XCType::RevPBE` →
`xc_grid_revpbe` → `xc_grid_gga(…, XCType::RevPBE)` (pointwise
\(\kappa=1.245\) in `src/cpu/xc/xc_functional.cpp`). System, settings and code
are the [gpw-pbesol-si](#gpw-pbesol-si) Si₂ fragment with
`XCType::RevPBE`. Not RPBE — see [gpw-rpbe-water](#gpw-rpbe-water).

### Validation

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{revPBE}}\) | **−7.6151074689 Ha** (57 iterations) |
| \(E_{\mathrm{PBE}}\) | −7.5965977000 Ha |

## gpw-rpbe-water — Γ-RKS RPBE — H₂O (MT) {#gpw-rpbe-water}


RPBE (Hammer, Hansen, Nørskov, *Phys. Rev. B* **59**, 7413 (1999)) keeps PBE's
\(\kappa = 0.804\) and \(\mu \approx 0.21951\) but uses an exponential
exchange enhancement,

\[
F_x^{\mathrm{RPBE}}(s) = 1 + \kappa\bigl(1 - e^{-\mu s^2/\kappa}\bigr),
\qquad s = \frac{|\nabla\rho|}{2\,k_{\mathrm{F}}\,\rho},
\]

with pure PBE correlation (libxc `GGA_X_RPBE` + `GGA_C_PBE`; CP2K
`XC_FUNCTIONAL RPBE`; `xc_grid_rpbe` → `xc_grid_gga(…, XCType::RPBE)`). It is
**not** revPBE (κ-revision of the rational PBE form, `XCType::RevPBE`,
[gpw-revpbe-si](#gpw-revpbe-si)); do not cross-cite energies. Water setup
above with `XCType::RPBE`, through `GPWEvaluator` + `cpu::single_point`; the
geometry, basis, PP, cutoff and MT match [gpw-water-pbe-mt](#gpw-water-pbe-mt)
and [gpw-blyp-water](#gpw-blyp-water), so only the functional changes.

### Validation

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{RPBE}}\) | **−17.2430368202 Ha** (9 iterations) |
| \(E_{\mathrm{PBE}}\) ([gpw-water-pbe-mt](#gpw-water-pbe-mt)) | −17.2123413135 Ha |

## Periodic energy, forces and diagonal stress in Python

With `ATV_BUILD_GPW=ON`, use one `Kind` per atomic number. This example uses
the periodic H₂ cell. The cell has zero origin
and is periodic along all three axes. The electronic unit style uses Å for
positions, eV for Frame energy and eV/Å for forces.

```python
import molpy
import numpy as np
from atomiverse.gpw import GpwDft, Kind

bohr = 0.529177210903
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix((np.diag([12, 11, 10]) * bohr).tolist()))
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("x", np.array([5.45, 6.55]) * bohr)
atoms.insert("y", np.array([5.15, 5.65]) * bohr)
atoms.insert("z", np.array([4.4, 4.8]) * bohr)
frame["atoms"] = atoms

h = Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
method = GpwDft([h], cutoff_ry=80, xc="PBEsol")
method.set_convergence(1e-10)
method.set_eps_default(1e-10)
method.build(frame)
forces = method.calc_forces(frame)
print(method.last_result.energy_ha, method.last_result.iterations)
print(frame.meta["energy"], forces)
sigma = method.calc_stress(frame)
print(sigma[:3])  # xx, yy, zz in eV/Å³
np.testing.assert_allclose(frame.meta["stress"], sigma * frame.box.volume())
```

For energy alone, call `result = method.calc_energy(frame)` after `build`. Check
`result.converged` before using `result.energy_ha` (Ha). Existing forces are
preserved. For both quantities, `calc_forces` runs one SCF, writes energy and
`fx`, `fy`, `fz` in Frame units and returns an independent N × 3 array in
eV/Å. Unconverged forces raise `RuntimeError` without publishing results.

For concurrent calculations, give each worker its own `GpwDft` and Frame.
Each calling thread reuses its integration buffers across SCF iterations.

After the example above, move one H by −0.4 Bohr on the same grid and
request forces directly. The earlier force array remains independent.

```python
frame["atoms"]["x"][0] = 5.05 * bohr
moved = method.calc_forces(frame)
print(method.last_result.energy_ha, moved)  # about −1.137567 Ha
```

Reuse the method at new positions. Call `build` again if the ordered atomic
numbers change. Use a periodic orthorhombic cell and a single density grid.
Energy and forces also support spin populations (`set_spin`),
k-point sampling (`set_k_points`) and smearing (`set_smearing`).

For `calc_stress`, use a closed shell with an even electron count, fixed occupations and
the default Γ mesh, without explicit k points. The method runs one SCF
and evaluates opposite strains along each cell axis at fixed density matrix.
Compression is positive. The independent float64 array has shape `(6,)`
in order xx, yy, zz, xy, xz, yz. The three shear entries are zero
placeholders. Use only the first three values for physical comparisons.
The returned stress is always in eV/Å³. Each successful call writes the
energy to `frame.meta["energy"]` and the extensive virial (stress times
volume) to `frame.meta["stress"]`, preserving forces. Both metadata values
use the Frame's energy units (eV for `electronic`, kcal/mol for `real`).
If the SCF fails to converge, `calc_stress` raises `RuntimeError` and leaves
the Frame unchanged.
