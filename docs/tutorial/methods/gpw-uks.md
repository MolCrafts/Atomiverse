# GPW unrestricted Kohn–Sham (UKS)

Collinear spin-polarized (unrestricted) Kohn–Sham in the
Gaussian-and-plane-waves (GPW, Quickstep-family) method. Two spin densities
\(\rho_\alpha\), \(\rho_\beta\) are built from separate density matrices.
Hartree acts on the total \(\rho=\rho_\alpha+\rho_\beta\) and XC on the spin
densities, and separate \(H_\alpha\), \(H_\beta\) are diagonalized with
dual-spin DIIS. The CPU method is `cpu::gpw::GpwDft`. Occupations are
the integers of `set_spin(n_alpha, n_beta)`. Without that call the method is
closed-shell and pairs all electrons. For a
[charged periodic cell](../ch09-gpw.md#charged-periodic-cells), specify
`set_charge(Q)` as well, even for an explicit mesh. Both spin counts must
be nonnegative and sum to \(\sum_i Z_i^{\mathrm{val}}-Q>0\). For example,
H₂⁺ takes `set_charge(1)` and `set_spin(1, 0)`. The compensating background
enters only the periodic electrostatics.

The Γ-point O₂ sections move a `GpwDft` into `cpu::gpw::GPWEvaluator` and run
it either through `cpu::single_point(frame, eval)` (energy) or through a
`cpu::Evaluate` driver (constructor argument `compute_forces` for forces;
`eval.set_compute_stress(true)` for stress). The
multi-k, GGA-stress and smearing sections call `GpwDft::build(frame)` and then
`calc_energy(frame)`, `calc_forces(frame)` or `calc_stress(frame)` directly, with
`gpw_stress_fd` as the finite difference of converged energies. Frame energy is eV
(`kEnergy`), Frame forces are eV/Å, Frame `kStress` is the Voigt virial σ·Ω
[eV], and `GpwDft::calc_stress` / `gpw_stress_fd` return σ in eV/Å³. The tables
use Ha, Ha/Bohr and Ha/Bohr³ (`last_energy_hartree()`,
`last_stress_ha_bohr3()`, `GpwResult::energy_ha`).

The sections cover: the Γ-point triplet O₂ energy and ⟨S²⟩ for PADE, PBE,
BLYP, revPBE and RPBE; PADE with CP2K-style multigrid collocation; Γ-point
UKS analytic forces and cell stress (PBE); multi-k UKS energy, analytic
forces and analytic stress (PADE and the RevPBE/RPBE/BLYP spin GGAs) on
high-spin H₂; and multi-k UKS with Fermi–Dirac smearing on BCC Na. For the single-grid Γ calculation, `cuda::gpw::GpwDft`
uses the same compact basis support for both spins, including when
`n_beta = 0` and `n_alpha > 0`. Set occupations before `build(frame)`.
The compact integration uses four-orbital groups and chunks of 512 active
points. The number of chunks times the number of upper-triangle group
pairs must fit a signed 32-bit index.

The linked record also holds the BCC Na UKS free-energy stress and the Γ O₂ UKS
comparison of `cuda::gpw::GpwDft` with the CPU.

Record of the comparison with the reference program: [`regressions/gpw/uks/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/uks).

Build with `-DATV_BUILD_GPW=ON`.
Related: closed-shell GPW on [gpw-rks](gpw-rks.md#gpw-forces-water);
narrative [Ch. 9 GPW](../ch09-gpw.md); roadmap
[`docs/roadmap/dft.md`](../../roadmap/dft.md).

## Python spin populations

For a neutral Γ-point calculation with fixed occupations, count the valence
electrons contributed by each GTH potential. Here three H atoms each
contribute one electron. A doublet with positive spin projection has two
alpha electrons and one beta electron.

```python
import molpy
import numpy as np
from atomiverse import gpw

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.ortho([6.35012653104, 5.82094932012, 5.2917721092])
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(3, dtype=np.uint32))
atoms.insert("mass", np.full(3, 1.008))
xyz = np.array([[1.2, 1.1, 1.0], [2.1, 1.6, 1.3], [1.6, 2.25, 1.8]])
for axis, values in zip("xyz", xyz.T):
    atoms.insert(axis, values.copy())
frame["atoms"] = atoms

h = gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
method = gpw.GpwDft([h], 80, "PBE")
method.set_spin(n_alpha=2, n_beta=1)
method.set_convergence(1e-10)
method.set_eps_default(1e-10)
method.build(frame)
forces = method.calc_forces(frame)
result = method.last_result
assert result.converged
assert abs(sum(result.mulliken_spin) - 1) < 1e-8
print(result.energy_ha, forces)
```

Lengths are in Å. The result energy is in Ha, the Frame energy in eV and
forces in eV/Å. For energy alone, use `result = method.calc_energy(frame)`.
Each result retains its own per-atom alpha minus beta Mulliken populations
in electrons. Swapping the counts reverses the signed spin. One spin
channel may be empty. Without `set_spin` the method is restricted, which
requires a positive even electron count and gives an empty spin list.

On the CPU, `build(frame)` and each solve require
\(n_\alpha + n_\beta = \sum_i Z_i^{\mathrm{val}} - Q\) for UKS.
This applies at Γ, on every k-point mesh and for explicit k-point lists,
including calculations with smearing. After changing the cell charge
\(Q\), update the spin counts with `set_spin` before solving again.

## Common setup

### GPW

The wavefunction uses a contracted Gaussian AO basis. The density is
collocated on a uniform real-space grid, Hartree is solved by FFT Poisson,
XC is evaluated on the grid, and the potential is integrated back into the
AO KS matrix. Analytic **GTH** pseudopotentials remove the core electrons,
and the plane-wave cutoff in Rydberg sets the grid resolution.

### Isolated electrostatics

`set_nonperiodic(true)` selects the **Martyna–Tuckerman** Poisson solver, as
CP2K `PERIODIC NONE` / `PSOLVER MT`. The molecule must be
**centered** in the cell. Nonperiodic MT grids cover \([0,L)\), so atoms near
an edge truncate Gaussian tails and break the energy, forces and stress.

### Spin metric

After convergence, \(\langle S^2\rangle\) (`last_s2()`) is the Löwdin
expectation value for a single unrestricted determinant. It is not
spin-projected. The ideal high-spin value for \(S=1\) is \(S(S+1)=2\).
Neither ROKS nor spin projection is provided; the tables compare
\(\langle S^2\rangle\) with CP2K's single-determinant value.

### O₂ triplet system (Γ-point sections)

All Γ-point O₂ sections use the same geometry and spin bookkeeping. O with
GTH-PBE-q6 has 6 valence e⁻, giving 12 valence e⁻ in total. Multiplicity 3
gives \(N_\alpha=7\), \(N_\beta=5\), not the all-electron \(9/7\).

| Item | Value |
| ---- | ----- |
| Molecule | O₂, bond along *z*, **centered** |
| \(R(\mathrm{O–O})\) | **1.2075 Å** |
| Coordinates (Å) | O (6, 6, 5.39625), O (6, 6, 6.60375) |
| Cell | **12 × 12 × 12 Å**, `PERIODIC NONE` |
| Poisson | Martyna–Tuckerman (`PSOLVER MT` / `set_nonperiodic(true)`) |
| Basis / PP | DZVP-MOLOPT-GTH / GTH-PBE-q6 |
| Cutoff | 400 Ry. ATV uses a single density grid unless `set_grid` is called; CP2K uses `NGRIDS 4` / `REL_CUTOFF 60` |
| Spin | UKS / LSD, multiplicity 3 → **\(N_\alpha=7\), \(N_\beta=5\)** |
| SCF | ATV: DIIS-style mix 0.4, `max_iter=200`, `tol=1e-7`. CP2K: diagonalization + Broyden α=0.4 |

```cpp
using namespace ATV;

// O₂, R = 1.2075 Å, centered in a 12 Å cubic cell (MT requires centering)
cpu::Frame frame(2);
constexpr double L = 12.0;
constexpr double R = 1.2075;
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 8;
    frame.span(kAtom_mass)[i] = 15.999;
    frame.span(kAtom_x)[i] = 0.5 * L;
    frame.span(kAtom_y)[i] = 0.5 * L;
}
frame.span(kAtom_z)[0] = 0.5 * L - 0.5 * R;
frame.span(kAtom_z)[1] = 0.5 * L + 0.5 * R;
frame.box = cpu::Box::cubic(L);

cpu::gpw::Kind O{molrs::Element::O,
                 cpu::gpw::GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-GTH"),
                 cpu::gpw::GthPotential(molrs::Element::O, "GTH-PBE-q6")};

cpu::gpw::GpwDft dft{{O}, 400.0, cpu::xc::XCType::PADE};  // XC varies per section
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.4);
dft.set_nonperiodic(true);
dft.set_spin(7, 5);  // multiplicity 3, 12 valence e⁻

cpu::gpw::GPWEvaluator eval(std::move(dft));
cpu::single_point(frame, eval);

const double e_ha = eval.last_energy_hartree();       // [Ha]
const double e_ev = frame.meta.get(kEnergy);          // [eV]
const double s2 = eval.last_s2();                     // Löwdin ⟨S²⟩
const cpu::gpw::GpwResult& r = eval.last_result();    // converged, iters, …
```

The 1e-3 Ha tolerance of the O₂ energies covers the grid difference (ATV single
density grid, CP2K multigrid `NGRIDS 4` / `REL_CUTOFF 60`).

### High-spin H₂ system (multi-k forces and stress)

| Item | Value |
| ---- | ----- |
| System | High-spin H₂ (\(M=3\)), compressed H–H = 1.0 Bohr along \(x\) |
| Positions [Bohr] | H1 (5.5, 6.0, 6.0), H2 (6.5, 6.0, 6.0) |
| Cell | Cubic **12 Bohr**, `PERIODIC XYZ` (not MT) |
| Basis / PP | **DZV-GTH-PADE** (in-tree table) / GTH-PADE-q1 |
| XC | PADE LSD (`XCType::PADE`) unless stated |
| Grid | CUTOFF **100 Ry**, NGRIDS 1 (single density grid) |
| k mesh | MONKHORST-PACK **1×1×2**; time reversal folds it to one irreducible \(\kappa_z=\pm\tfrac14\) class with weight 1 |
| Spin | \(N_\alpha=2\), \(N_\beta=0\). H with GTH-PADE-q1 has 1 valence e⁻, so 2 in total |
| SCF | `tol = 1e-8`, `max_iter = 60` |

```cpp
using namespace ATV;
using namespace ATV::cpu::gpw;

// Geometry in Bohr, converted to Å for the Frame
constexpr double b2a = units::kBohrInAngstrom;
const double L = 12.0;  // Bohr
cpu::Frame frame(2);
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 1;
    frame.span(kAtom_x)[i] = (0.5 * L + (i == 0 ? -0.5 : 0.5)) * b2a;
    frame.span(kAtom_y)[i] = 0.5 * L * b2a;
    frame.span(kAtom_z)[i] = 0.5 * L * b2a;
}
frame.box = cpu::Box::cubic(L * b2a);
const Kind H{molrs::Element::H,
             GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
             GthPotential(molrs::Element::H, "GTH-PADE-q1")};

auto make_uks = [&](cpu::xc::XCType xc) {
    GpwDft m{{H}, 100.0, xc};
    m.set_spin(2, 0);
    m.set_max_iter(60);
    m.set_convergence(1e-8);
    m.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});  // MONKHORST-PACK 1×1×2
    return m;
};
```

CP2K `BASIS_MOLOPT` does not have DZV-GTH-PADE, so there is no same-basis CP2K
value for this system.

### Shared limitations

- There are no hybrids, meta-GGA, GAPW or PAW. All-electron molecular UKS
  belongs to [Gaussian SCF](scf-uks.md).
- Unit tests are under `tests/cpu/gpw/`.

Sources: `gpw.h` (`GpwDft`, `GpwResult`, `gpw_stress_fd`), `src/cpu/gpw/gpw.cpp`, `gpw_evaluator.h`,
`src/cpu/gpw/internal/gpw_stress.cpp`, `gpw_forces.h`, `kpoints.h`,
`multigrid.h`, `xc_grid.h`, `xc_grid_gga.h`.

## Oracle

CP2K **2026.1** Quickstep (`cp2k.psmp`, git:5e54ba2), which ctest does not run.
\(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\) uses the same settings class (CP2K
1 MPI × 4 OMP; ATV Release, OMP=4 unless stated). CP2K NUMERICAL
stress in bar converts with 1 Ha/Bohr³ = 2.94210107994716×10⁸ bar (CP2K
internal table).

## References

- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW
- J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005) — Quickstep, forces
- S. Goedecker, M. Teter, J. Hutter, *Phys. Rev. B* **54**, 1703 (1996) — PADE / GTH
- J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE
- G. J. Martyna, M. E. Tuckerman, *J. Chem. Phys.* **110**, 2810 (1999) — MT Poisson
- P.-O. Löwdin, *Phys. Rev.* **97**, 1509 (1955) — \(\langle S^2\rangle\) of unrestricted determinants
- O. H. Nielsen, R. M. Martin, *Phys. Rev. B* **32**, 3780 (1985) — stress theorem, fixed-\(P\) cell stress
- Y. Zhang, W. Yang, *Phys. Rev. Lett.* **80**, 890 (1998) — revPBE
- B. Hammer, L. B. Hansen, J. K. Nørskov, *Phys. Rev. B* **59**, 7413 (1999) — RPBE
- A. D. Becke, *Phys. Rev. A* **38**, 3098 (1988) — B88 exchange; C. Lee, W. Yang, R. G. Parr, *Phys. Rev. B* **37**, 785 (1988) — LYP correlation
- H. J. Monkhorst, J. D. Pack, *Phys. Rev. B* **13**, 5188 (1976) — MP mesh
- N. D. Mermin, *Phys. Rev.* **137**, A1441 (1965); M. Methfessel, A. T. Paxton, *Phys. Rev. B* **40**, 3616 (1989) — smearing
- CP2K manual: Quickstep `&MGRID` (CUTOFF / REL_CUTOFF / NGRIDS), `STRESS_TENSOR NUMERICAL` / `ANALYTICAL`

## gpw-uks-forces — Γ-point UKS analytic forces, O₂ / PBE {#gpw-uks-forces}

### Method

This section computes analytic nuclear forces on the triplet O₂ system with
spin-resolved **PBE GGA** (`XCType::PBE`). The UKS branch of
`GpwDft::calc_forces` assembles

\[
\mathbf{F}_A = -\frac{\partial E}{\partial \mathbf{R}_A}
=
\mathbf{F}_A^{\mathrm{HF}}
+ \mathbf{F}_A^{\mathrm{Pulay}}
+ \mathbf{F}_A^{\mathrm{grid/core}}.
\]

- **Hellmann–Feynman** collects the explicit \(\mathbf{R}_A\) dependence of
  the Hamiltonian: local PP, nonlocal projectors and nuclear–electron terms.
- **Pulay** contracts the spin-summed energy-weighted density
  \(W = W_\alpha + W_\beta\) with \(\partial S/\partial R_A\).
- **Grid/core** terms use the spin-resolved effective potentials
  \(V_{\mathrm{eff}}^{\alpha/\beta}\) of the SCF functional, including the
  collocated short-range local PP when `local_pp_on_grid` is true (the
  default).

### Code

```cpp
cpu::gpw::GpwDft dft{{O}, 400.0, cpu::xc::XCType::PBE};
// settings as in Common setup (set_spin(7, 5), set_nonperiodic(true), …)
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);

cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(eval);
driver.build();
driver.run(frame);
// Forces: kAtom_fx/y/z [eV/Å] → Ha/Bohr via units::kEvPerAngstromInHartreePerBohr
```

### Validation

The input is [`o2_uks_forces.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-uks-forces/o2_uks_forces.inp)
(`RUN_TYPE ENERGY_FORCE`, `LSD`, `MULTIPLICITY 3`, `EPS_SCF 1e-7`).

| Quantity | CP2K | Tol | Notes |
| -------- | ---: | --- | ----- |
| \(E_{\mathrm{tot}}\) [Ha] | **−31.928797634435675** | **1e-3 Ha** | ENERGY\| FORCE_EVAL (QS) line |
| \(F_z\) O1 [Ha/Bohr] | **−3.50081576×10⁻²** | **5e-3** max component | single density grid vs CP2K multigrid |
| \(F_z\) O2 [Ha/Bohr] | **+3.50081358×10⁻²** | same | equal-and-opposite bond force |
| \(F_x,F_y\) | ~1e-12 (numerical) | same | bond along *z* |
| \(\|\sum_A\mathbf{F}_A\|\) [Ha/Bohr] | CP2K residual \(\sim 2\times 10^{-8}\) | **5e-4** | translational residual |

CP2K output:

```text
  Total energy:                                               -31.92879767674141
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.928797634435675
 FORCES|      1  2.02069184E-12  2.05677955E-12 -3.50081576E-02   3.50081576E-02
 FORCES|      2  2.43439049E-12  2.40869221E-12  3.50081358E-02   3.50081358E-02
 FORCES| Total atomic force                                       2.17692380E-08
```

Measured: \(E_{\mathrm{tot}}\) **−31.9287878858** Ha, \(F_z\) of O1 **−3.49615103×10⁻²** Ha/Bohr,
max\|F_atv − F_cp2k\| **4.7×10⁻⁵** Ha/Bohr. The force difference comes from the
single density grid against CP2K's multigrid.

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| O₂ UKS-PBE, Γ, ENERGY_FORCE | **77.3** | **195** | **2.52** |

### Limitations

- Γ only. No ROKS and no spin-projected forces. For multi-k UKS forces see
  [gpw-kpoint-uks-forces](#gpw-kpoint-uks-forces), and for multi-k RKS
  forces [gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces).

## gpw-uks-stress — Γ-point UKS analytic cell stress, O₂ / PBE {#gpw-uks-stress}

### Method

This section computes Hellmann–Feynman fixed-\(P\) cell stress on the triplet
O₂ system with PBE. After one converged UKS SCF at the unstrained cell:

1. Keep \(P_\alpha,P_\beta\) and the energy-weighted density matrices
   \(W_\sigma=\sum_i^{n_\sigma}\varepsilon_i^\sigma c_i^\sigma(c_i^\sigma)^\top\).
2. Apply a dimensionless diagonal strain \(h\) at **fixed fractional
   coordinates**, scaling \(L_a\) and Cartesian \(r_a\) by \(1\pm h\).
3. Rebuild \(T\), \(V_{\mathrm{pp}}\), \(S\), the grid, Poisson and spin XC,
   and form the **non-self-consistent** Lagrangian
   \(E_L[P_\alpha,P_\beta;W_\alpha,W_\beta;\varepsilon]\) without re-running
   the SCF.
4. Take the central difference:

\[
\sigma_{aa}
=
-\Omega^{-1}
\frac{\partial E_L}{\partial\varepsilon_{aa}}
\approx
-\Omega^{-1}
\frac{E_L(+h_a)-E_L(-h_a)}{2h},
\qquad a\in\{x,y,z\},
\]

with \(E\) in Hartree, \(\Omega\) in Bohr³ and the CP2K `STRESS_TENSOR` sign.
Voigt order is
\((\sigma_{xx},\sigma_{yy},\sigma_{zz},\sigma_{xy},\sigma_{xz},\sigma_{yz})\).
The default \(h = 2\times 10^{-3}\) is set by `set_stress_strain`. The
\(-\mathrm{Tr}(W\,S)\) piece is the Pulay contribution. Shear components are
**exactly 0** because only orthorhombic cells are supported.

`gpw_stress_fd` checks the result: it converges a full UKS SCF at each strained
geometry (6 SCFs for the three diagonal axes).

### Code

```cpp
auto make_method = [&O]() {
    cpu::gpw::GpwDft m({O}, 400.0, cpu::xc::XCType::PBE);
    m.set_spin(7, 5);
    m.set_max_iter(200);
    m.set_convergence(1e-7);
    m.set_mixing(0.4);
    m.set_nonperiodic(true);
    return m;
};

cpu::gpw::GPWEvaluator eval(make_method());
eval.set_compute_stress(true);  // analytic fixed-P (default)
eval.method().set_stress_strain(2e-3);
// cpu::Evaluate driver as in gpw-uks-forces
const auto& s = eval.last_stress_ha_bohr3();   // Voigt [Ha/Bohr³]
// frame.meta.get(kStress) is the Voigt virial σ·Ω [eV]

cpu::gpw::GpwDft method = make_method();
method.build(frame);
auto sfd = cpu::gpw::gpw_stress_fd(frame, method, /*h=*/2e-3,
                                   /*axes*/ {true, true, true});  // [eV/Å³]
// compare in Ha/Bohr³: divide by units::kHartreePerBohr3InEvPerAngstrom3
```

### Validation

The CP2K energy is that of [gpw-uks-forces](#gpw-uks-forces). A CP2K input for
`STRESS_TENSOR NUMERICAL` is [`o2_uks_stress_num.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-uks-stress/o2_uks_stress_num.inp); no
CP2K stress values are recorded.

| Quantity | Value |
| -------- | ----: |
| \(E_{\mathrm{ATV}}\) [Ha] | **−31.9287878858** (8 iterations) |
| \(E_{\mathrm{CP2K}}\) [Ha] | **−31.928797634435675** |
| \(\sigma_{xx}=\sigma_{yy}\) analytic | \(2.5574\times 10^{-8}\) Ha/Bohr³ |
| \(\sigma_{zz}\) analytic | \(6.7249\times 10^{-6}\) Ha/Bohr³ |
| max\|\(\sigma_{\mathrm{an}}-\sigma_{\mathrm{fd}}\)\| | **1.0×10⁻⁹** Ha/Bohr³ |
| \(\langle S^2\rangle\) | **2.005556** |

### Performance

| Run (OMP=8, Release) | \(T_{\mathrm{ATV}}\) [s] |
| -------------------- | ----------------------: |
| Analytic stress | **140.6** |
| Finite differences | **236.5** |

### Limitations

- Orthorhombic only: shear Voigt components are zero and triclinic
  cells are not supported.
- For multi-k UKS stress
  see [gpw-kpoint-uks-stress](#gpw-kpoint-uks-stress). For closed-shell
  stress see [gpw-analytic-stress](gpw-rks.md#gpw-analytic-stress) and
  [gpw-stress-water](gpw-rks.md#gpw-stress-water).

## gpw-uks-multigrid — Γ-point UKS with multigrid collocation, O₂ / PADE {#gpw-uks-multigrid}

### Method

This section is the same open-shell physics as
[gpw-uks-o2-gamma](#gpw-uks-o2-gamma) (PADE LSD, dual-spin DIIS, Löwdin
\(\langle S^2\rangle\)), but with CP2K-style **multigrid product
collocation** (`set_grid` with more than one level). A single uniform grid forces
every Gaussian onto the finest spacing. Diffuse functions then span huge
bounding boxes (slow) and leave an O(mHa) residual against CP2K multigrid.
The CP2K-style mapping is:

1. Build `ngrids` levels with cutoffs `CUTOFF / PROGRESSION_FACTOR^i`,
   starting at `i = 0`.
2. For each pair of primitive Gaussians, multiply the sum of their exponents
   by `REL_CUTOFF`. Assign the product to the coarsest level whose cutoff
   meets that value, using the finest level if necessary. A finite
   `REL_CUTOFF` of zero or less assigns every product to the coarsest grid.
3. Collocate density contributions per level, with compact support on the
   coarse levels for diffuse Gaussians.
4. **Prolong** the per-level densities to the fine grid and run the
   nonlinear Hartree + XC there.
5. **Restrict** the fine potential back to each level and integrate the KS
   matrix.

Inter-level transfer uses **spectral (FFT) prolong / restrict**
(`prolong_fft` / `restrict_fft`). These are exact adjoints, so the
integrated KS matrix remains the gradient of the collocated energy
(variational SCF). FFT transfer is used even under Martyna–Tuckerman
electrostatics: the density lives on a uniform box grid and is well contained
for centered O₂. A real-space trilinear transfer on `periodic=false` leaves
an O(0.4 Ha) Hartree residual. Collocation applies independently to the two
spin densities. One level bypasses multigrid entirely. The RKS multigrid machinery is shared
(`internal/multigrid.h`).

### Code

```cpp
cpu::gpw::GpwDft dft{{O}, 400.0, cpu::xc::XCType::PADE};
dft.set_grid(4, 60.0);  // CP2K &MGRID NGRIDS, REL_CUTOFF
// other parameters as in Common setup; GPWEvaluator + cpu::single_point
```

### Validation

The input is [`o2_uks_pade_mg.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-uks-multigrid/o2_uks_pade_mg.inp) (`&MGRID NGRIDS 4` / `REL_CUTOFF 60` /
`CUTOFF 400`), with **NGRIDS 4**, **REL_CUTOFF 60** Ry on both sides. Energy
and \(\langle S^2\rangle\) are the same physics as in
gpw-uks-o2-gamma.

| Quantity | CP2K | Atomiverse | Tol |
| -------- | ---: | ---------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−31.76980349931425** | −31.7697966723 | **1e-3 Ha** |
| \(\langle S^2\rangle\) (single det.) | **2.004659** | 2.004659 | **0.15** |

```text
Total energy:                                               -31.76980349931425
Ideal and single determinant S**2 :                    2.000000       2.004659
ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.769803499314250
```

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| O₂ UKS-PADE, Γ, NGRIDS 4 (ATV `set_grid(4, 60.0)`) | **21.3** | **32.8** | **1.54** |

This is slower than the single-grid gpw-uks-o2-gamma run (\(r \approx 0.98\))
because level assignment and prolong/restrict run at every SCF density
build.

### Limitations

- Isolated cells need the spectral transfer; trilinear transfer breaks the
  energy.
- Set the levels and `REL_CUTOFF` of `set_grid` explicitly to match CP2K.

## gpw-uks-o2-gamma — Γ-point UKS, O₂ / PADE {#gpw-uks-o2-gamma}

### Method

This section is the Γ-point UKS energy with spin-resolved **PADE LSD**
(`xc_grid_pade_lsd`, `XCType::PADE`), the Goedecker–Teter–Hutter Padé
parameterization of the LDA for spin-polarized densities (CP2K
`&XC_FUNCTIONAL PADE` + `LSD`). It runs on the single density grid and the
code is the Common setup snippet unchanged. The closed-shell MT example is
[gpw-water-pbe-mt](gpw-rks.md#gpw-water-pbe-mt).

### Validation

Input [`o2_uks_pade.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-uks-o2-gamma/o2_uks_pade.inp). CP2K uses multigrid (`NGRIDS 4`, `REL_CUTOFF 60`)
and ATV a single density grid.

| Quantity | CP2K | Atomiverse | Tol |
| -------- | ---: | ---------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−31.76980349931425** | −31.7697966722 | **1e-3 Ha** |
| \(\langle S^2\rangle\) (single det.) | **2.004659** | 2.004659 | **0.15** |

```text
Total energy:                                               -31.76980349931425
Ideal and single determinant S**2 :                    2.000000       2.004659
ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.769803499314250
```

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| O₂ UKS-PADE, Γ (ATV single grid) | **21.3** | **20.8** | **0.98** |

### Limitations

- Energy and \(\langle S^2\rangle\) only. Forces and stress are in
  [gpw-uks-forces](#gpw-uks-forces) and [gpw-uks-stress](#gpw-uks-stress).
- Γ only. For multi-k see [gpw-kpoints-uks](#gpw-kpoints-uks). The
  plane-wave spin path is separate:
  [pw-spin-polarized-o2](pw-collinear-spin.md#pw-spin-polarized-o2).

## gpw-uks-pbe — Γ-point UKS, O₂ / PBE {#gpw-uks-pbe}

### Method

This section is the Γ-point UKS energy with spin-resolved **PBE GGA** on
\(\rho_\alpha\), \(\rho_\beta\) and their gradients (`xc_grid_pbe_spin`,
CP2K `&XC_FUNCTIONAL PBE` with `LSD`). It is the same GGA family as the
closed-shell `XCType::PBE` RKS section
([gpw-water-pbe-mt](gpw-rks.md#gpw-water-pbe-mt)), on the spin path. The code
is the Common setup snippet with `cpu::xc::XCType::PBE`.

### Validation

Input [`o2_uks_pbe.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-uks-pbe/o2_uks_pbe.inp). CP2K uses `EPS_SCF 1e-6` (ATV `tol=1e-7`).

| Quantity | CP2K | Atomiverse | Tol |
| -------- | ---: | ---------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−31.92879303435954** | −31.9287878858 | **1e-3 Ha** |
| \(\langle S^2\rangle\) (single det.) | **2.005556** | 2.005556 | **0.15** |

```text
  *** SCF run converged in    14 steps ***
  Total energy:                                               -31.92879303435954
  Ideal and single determinant S**2 :                    2.000000       2.005556
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.928793034359536
```

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| O₂ UKS-PBE, Γ (ATV single grid) | **207** | **177** | **0.85** |

### Limitations

- For DFT+U see [gpw-dftu-nio](gpw-dft-plus-u.md#gpw-dftu-nio).
- Do not compare absolute \(E_{\mathrm{tot}}\) across functionals. For plane-wave multi-k spin see
  [pw-uks-kmesh-fe](pw-collinear-spin.md#pw-uks-kmesh-fe) and
  [pw-uks-fe-smearing](pw-smearing.md#pw-uks-fe-smearing).

## gpw-kpoint-uks-forces — Multi-k UKS analytic forces, high-spin H₂ / PADE {#gpw-kpoint-uks-forces}


### Method

This section runs one multi-k UKS SCF followed by one gradient pass, on the
high-spin H₂ system (\(N_\alpha=2\), \(N_\beta=0\)). The gradient pass works
over Bloch-phased \(S_k/T_k/V_\mathrm{nl}\), dual density matrices
\(P_\alpha^k/P_\beta^k\), the energy-weighted \(W_k^\sigma\), and
spin-resolved \(V_\mathrm{eff}^{\alpha/\beta}\) against complex \(\chi^k\).
`set_k_points` with a mesh or an explicit list selects multi-k sampling.
Bloch-phased complex matrices live in `internal/kpoints.h`. At the SCF
stationary point the force splits into
\(\mathbf{F}_A^{\mathrm{HF}} + \mathbf{F}_A^{\mathrm{Pulay}} +
\mathbf{F}_A^{\mathrm{grid/core}}\), k-summed over occupied Bloch states:

- **Hellmann–Feynman** takes the explicit \(\mathbf{R}_A\) dependence of
  \(T + V_\mathrm{pp} + V_\mathrm{grid}\) with dual \(P_k^\sigma\).
- **Pulay** contracts \(W_k = W_k^\alpha + W_k^\beta\) (occupancy-1 spin
  channels) with \(\partial S_k/\partial R_A\).
- **Grid** holds the converged \(V_\mathrm{eff}^{\sigma}\) fixed.

```cpp
GpwDft m = make_uks(cpu::xc::XCType::PADE);   // High-spin H₂ system, Common setup
m.build(frame);
const GpwResult& er = m.calc_forces(frame);  // energy_ha [Ha], C_occ_k / C_occ_k_beta
// kAtom_f* [eV/Å]; ÷ units::kHartreePerBohrInEvPerAngstrom → Ha/Bohr
// fx[0] < 0 < fx[1] (restoring bond); |F[0]+F[1]| ~ machine eps
```

### Validation

| Quantity | Atomiverse | Notes |
| -------- | ---------: | ----- |
| \(E_{\mathrm{tot}}\) [Ha] | **−0.527982419** | 6 SCF iterations, TR-folded mesh |
| \(F_{0,x}\) / \(F_{1,x}\) [Ha/Bohr] | **∓0.5603954112** | restoring; atom 0 at smaller \(x\) |
| \(F_{a,y}\), \(F_{a,z}\) | ~0 | bond along \(x\) |
| \(\lvert\sum_a \mathbf{F}_a\rvert\) | \(1.6\times10^{-14}\) Ha/Bohr | translation residual |
| Closed-shell k-UKS vs k-RKS max\(\lvert\mathrm{d}F\rvert\) | \(8.7\times10^{-6}\) Ha/Bohr | `set_spin(1, 1)` against RKS |

For finite differences see
[gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces): at an off-symmetry geometry
max\(\lvert F_{\mathrm{analytic}} -
F_{\mathrm{fd}}\rvert \approx 6\times 10^{-6}\) Ha/Bohr.

## gpw-kpoint-uks-stress — Multi-k UKS analytic cell stress, high-spin H₂ / PADE {#gpw-kpoint-uks-stress}


### Method

This section applies the fixed-density-matrix strain theorem of
[gpw-uks-stress](#gpw-uks-stress) on the multi-k path. After one multi-k
UKS SCF:

1. Collect the occupied Bloch MOs `C_occ_k` / `C_occ_k_beta` and band
   energies `eps_k` / `eps_k_beta` from `GpwResult`.
2. Rebuild \(P_k^\sigma=\sum_i^{\mathrm{occ}} c_{ik}^\sigma (c_{ik}^\sigma)^\dagger\)
   and \(W_k^\sigma=\sum_i^{\mathrm{occ}} \varepsilon_{ik}^\sigma\,
   c_{ik}^\sigma (c_{ik}^\sigma)^\dagger\), with occupancy 1 per spin.
3. Under \(\pm h\) diagonal strain at fixed fractional coordinates, rebuild
   \(S_k\), \(T_k\), \(V_{\mathrm{nl}}^k\), the grid, Poisson and spin XC,
   and evaluate the non-self-consistent
   \(E_L[\{P_k^\sigma\},\{W_k^\sigma\};\varepsilon]\) without re-converging
   the SCF.
4. Take \(\sigma_{aa} \approx -\Omega^{-1}[E_L(+h_a)-E_L(-h_a)]/(2h)\). The
   \(-\mathrm{Tr}(W S)\) channel supplies the Pulay term (the GPW analogue of
   plane-wave `PW::calc_stress`).

```cpp
GpwDft method = make_uks(cpu::xc::XCType::PADE);   // High-spin H₂ system, Common setup
method.build(frame);
const GpwResult& er = method.calc_energy(frame);  // er.energy_ha [Ha]

const double h = 2e-3;
method.set_stress_strain(h);
const auto san = method.calc_stress(frame);             // analytic, Voigt [eV/Å³]
const auto sfd = gpw_stress_fd(frame, method, h);  // finite differences
// san[3..5] shear (0); compare in Ha/Bohr³
```

`GPWEvaluator` with `set_compute_stress(true)` gives the same numbers.

### Validation

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{tot}}\) [Ha] | **−0.527982419** |
| \(\sigma_{xx}\) analytic [Ha/Bohr³] | **4.29821165×10⁻⁴** |
| \(\sigma_{yy}\) analytic [Ha/Bohr³] | **−8.07874386×10⁻⁵** |
| \(\sigma_{zz}\) analytic [Ha/Bohr³] | **−8.05686553×10⁻⁵** |
| \(\max_a\lvert\sigma_a^{\mathrm{an}}-\sigma_a^{\mathrm{fd}}\rvert\) [Ha/Bohr³] | **1.34×10⁻⁹** |
| Closed-shell k-UKS vs k-RKS \(\max\lvert\mathrm{d}\sigma\rvert\) [Ha/Bohr³] | **5.67×10⁻⁹** |

SCF + analytic stress + finite differences take ~1 s (OMP=8).

### Limitations

- Orthorhombic diagonal only. The analytic path costs one SCF + 6 fixed-\(P\)
  samples, and `gpw_stress_fd` 6 converged SCFs.
- High-spin H₂ is a small test system, not a magnetic solid.
- For multi-k DFT+U stress see
  [gpw-dftu-kpoint-stress](gpw-dft-plus-u.md#gpw-dftu-kpoint-stress).
  Γ-UKS PBE stress is [gpw-uks-stress](#gpw-uks-stress).

## gpw-kpoint-uks-stress-gga — Multi-k UKS analytic cell stress, H₂ / RevPBE·RPBE·BLYP {#gpw-kpoint-uks-stress-gga}


### Method

This section uses the same fixed-\(P_k^\sigma\) strain theorem as
[gpw-kpoint-uks-stress](#gpw-kpoint-uks-stress). The non-self-consistent
Lagrangian rebuilds **spin-GGA XC** (\(\rho^\sigma\),
\(\lvert\nabla\rho^\sigma\rvert\) and the total-density gradient terms of
each functional) under strain. The functionals are **RevPBE**, **RPBE** and
**BLYP**, given as the constructor `xc`, on the High-spin H₂ system.
\(n_\mathrm{kpts}\) on the result may be the TR-folded count.

```cpp
GpwDft energy = make_uks(cpu::xc::XCType::RevPBE);      // RPBE, BLYP likewise
energy.build(frame);
const auto& er = energy.calc_energy(frame);            // er.energy_ha [Ha]

const double h = 2e-3;
GpwDft m = make_uks(cpu::xc::XCType::RevPBE);
m.set_stress_strain(h);
m.build(frame);
const auto san = m.calc_stress(frame);                                    // Voigt eV/Å³
const auto sfd = gpw_stress_fd(frame, make_uks(cpu::xc::XCType::RevPBE), h);  // Voigt eV/Å³
```

### Validation

| Functional | \(E\) [Ha] | max\|\(\sigma_{\mathrm{an}}-\sigma_{\mathrm{fd}}\)\| [Ha/Bohr³] |
| ---------- | --------: | ---------------------------: |
| PBE | −0.566226931 | — |
| **RevPBE** | **−0.573804421** | **1.23×10⁻⁹** |
| **RPBE** | **−0.574637524** | **1.22×10⁻⁹** |
| **BLYP** | **−0.558477140** | **3.28×10⁻¹⁰** |

RevPBE analytic stress: \(\sigma_{xx}\) **4.25778371×10⁻⁴**, \(\sigma_{yy}\)
**−7.94775970×10⁻⁵**, \(\sigma_{zz}\) **−7.92622203×10⁻⁵** Ha/Bohr³.

### Limitations

- For DFT+U stress see
  [gpw-dftu-kpoint-stress](gpw-dft-plus-u.md#gpw-dftu-kpoint-stress).

## gpw-kpoints-uks — Multi-k UKS energy, H₂ {#gpw-kpoints-uks}


### Method

With \(N_d > 1\) on any axis, or an explicit `k_points` list, the solver
takes the **complex Bloch** path:

- Per-\(\mathbf{k}\) dual spin densities \(P_k^\alpha\), \(P_k^\beta\) and
  Hamiltonians \(H_k^\sigma\).
- k-weights from the MP mesh, using the CP2K convention
  \(\kappa_d = (2r - N_d - 1)/(2 N_d)\). Even \(N\) is Γ-avoiding (shifted).
- Optional **time reversal** (`time_reversal = true`) folds
  \(\pm\mathbf{k}\) pairs, which is exact for collinear RKS/UKS without SOC.
  The retained partner gets doubled weight, so an even \(2\times2\times2\)
  mesh goes from 8 to **4** irreducible k.

For fixed fillings the magnetization is \(M = N_\alpha - N_\beta\). Multi-k
does not change fixed integer fillings.

| Item | Value |
| -------------- | ----- |
| System | High-spin H₂, H–H ±0.7 Bohr about the cell centre |
| Cell | \(8\times8\times8\) Bohr, periodic |
| Basis / PP | DZV-GTH-PADE / GTH-PADE-q1 |
| Spin | \(N_\alpha=2\), \(N_\beta=0\) (\(M=2\)) |
| XC | PADE LSD |
| Cutoff | 120 Ry |
| k mesh | MONKHORST-PACK \(2\times2\times2\), TR → 4 k |

```cpp
GpwDft mp{{H}, 120.0, cpu::xc::XCType::PADE};   // H₂ in an 8 Bohr cube
mp.set_spin(2, 0);
mp.set_max_iter(80);
mp.set_convergence(1e-7);
mp.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});  // 8 → 4 irreducible k
mp.build(frame);
const cpu::gpw::GpwResult& r = mp.calc_energy(frame);
// r.energy_ha [Ha], r.converged, r.n_kpts (== 4 under TR), r.eps_k, r.k_frac
```

The explicit Γ point on the k path (for the Γ-limit identity) uses
`KPointList{{{0,0,0}}, {1.0}}`. The matching UKS for a
closed-shell RKS `n_occ` uses `n_alpha = n_beta = n_occ`.

### Validation

| Quantity | Result | Notes |
| ---- | -----: | ----- |
| Γ on the complex path vs the real path | \(\lvert\Delta\rvert \approx 1\times10^{-10}\) Ha | 100 Ry |
| closed-shell multi-k UKS vs multi-k RKS | \(\lvert\Delta\rvert \approx 7\times10^{-11}\) Ha | `set_spin(1, 1)`, High-spin H₂ cell |
| time reversal 8 k vs 4 k | \(\lvert\Delta\rvert \approx 0\) | `n_kpts` 8 vs 4 |
| \(E_{\mathrm{MP}}\) [Ha] | **−0.739390333196** | MP \(2\times2\times2\) TR, 120 Ry |
| \(E_\Gamma\) [Ha] | −0.711414473167 | differs by \(2.80\times10^{-2}\) Ha |

### Limitations

- For smearing see [gpw-uks-smearing](#gpw-uks-smearing).
- The k path requires a periodic cell; `set_nonperiodic(true)` throws at
  `build()`.
- There is no noncollinear spin, SOC or hybrid functional. Plane-wave
  NC-UPF multi-k UKS is
  [pw-uks-kmesh-fe](pw-collinear-spin.md#pw-uks-kmesh-fe).

## gpw-uks-blyp — Γ-point UKS, O₂ / BLYP {#gpw-uks-blyp}


### Method

This section uses spin-resolved **BLYP**: B88 exchange + LYP correlation
(libxc `GGA_X_B88` + `GGA_C_LYP`, CP2K `XC_FUNCTIONAL BLYP`), a pure
semi-local GGA with `hybrid_exchange_fraction(BLYP) = 0`. The spin-GGA grid
energy is

\[
E_{\mathrm{xc}}
=
\sum_g w_g\,(\rho_{\alpha,g}+\rho_{\beta,g})\,\varepsilon_{\mathrm{xc}}
(\rho_\alpha,\rho_\beta,\sigma_{\alpha\alpha},\sigma_{\alpha\beta},\sigma_{\beta\beta}),
\]

with spectral \(\nabla\rho_\sigma\) and potentials

\[
v_\alpha = v_{\rho_\alpha} - \nabla\cdot\bigl(
  2 v_{\sigma_{\alpha\alpha}}\nabla\rho_\alpha
  + v_{\sigma_{\alpha\beta}}\nabla\rho_\beta\bigr)
\]

(and the same for \(\beta\)). The grid entry point is `xc_grid_blyp_spin` →
`xc_grid_gga_spin(..., XCType::BLYP)`. At \(\sigma=0\) the GGA reduces to its
LDA limit. The code is the Common setup snippet with
`cpu::xc::XCType::BLYP`. The closed-shell example is
[gpw-blyp-water](gpw-rks.md#gpw-blyp-water).

### Validation

| Quantity | CP2K | Atomiverse | Tol |
| -------- | ---: | ---------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−31.90397685949710** | −31.9039718467 | **1e-3 Ha** |
| \(\langle S^2\rangle\) (single det.) | **2.006656** | 2.006656 | **0.15** |

```text
*** SCF run converged in    19 steps ***
Total energy:                                               -31.90397685949710
Ideal and single determinant S**2 :                    2.000000       2.006656
ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.903976859497096
```

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| O₂ UKS-BLYP, Γ (ATV single grid, 60 SCF iters) | **31.7** | **78.6** | **2.48** |

The ATV run took **60** iterations, CP2K **19** at `EPS_SCF 1e-6`.

### Limitations

- No hybrid B3LYP or exact exchange on the GPW path.

## gpw-uks-revpbe — Γ-point UKS, O₂ / revPBE {#gpw-uks-revpbe}


### Method

This section uses spin-resolved **revPBE** (`XCType::RevPBE`,
`xc_grid_revpbe_spin`, shared pointwise engine `xc_functional.h`
`XCType::RevPBE`). It keeps the analytic PBE form with a revised exchange
enhancement \(\kappa = 1.245\) (PBE: \(\kappa = 0.804\)) and standard PBE
correlation. At \(\sigma = |\nabla\rho|^2 = 0\) revPBE and PBE share the PW92
LDA base, and at finite gradient they differ (libxc `GGA_X_PBE_R` +
`GGA_C_PBE`). The CP2K 2026.1 input form is nested:

```text
&XC_FUNCTIONAL
  &PBE
    PARAMETRIZATION revPBE
  &END PBE
&END XC_FUNCTIONAL
```

Short `XC_FUNCTIONAL revPBE` is not a valid enumeration in CP2K 2026.1. RPBE is a different exchange form (see
[gpw-uks-rpbe](#gpw-uks-rpbe)): do not interchange `XCType::RevPBE` and
`XCType::RPBE`. The code is the Common setup snippet with
`cpu::xc::XCType::RevPBE`. The closed-shell example is
[gpw-revpbe-si](gpw-rks.md#gpw-revpbe-si).

### Validation

| Quantity | CP2K | Atomiverse | Tol |
| -------- | ---: | ---------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−31.96512377015027** | −31.9651097650 | **1e-3 Ha** |
| \(\langle S^2\rangle\) (single det.) | **2.005611** | 2.005611 | **0.15** |

```text
  *** SCF run converged in    15 steps ***
  Total energy:                                               -31.96512377015027
  Ideal and single determinant S**2 :                    2.000000       2.005611
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.965123770150271
 FUNCTIONAL| revPBE, Yingkai Zhang and Weitao Yang, … {spin polarized}
```

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| O₂ UKS-revPBE, Γ (revPBE SCF only) | **25.8** | **83.1** | **3.22** |

## gpw-uks-rpbe — Γ-point UKS, O₂ / RPBE {#gpw-uks-rpbe}


### Method

This section uses spin-resolved **RPBE** (Hammer–Hansen–Nørskov exchange
with PBE correlation). The exchange enhancement is the exponential form

\[
F_x(s) = 1 + \kappa\bigl(1 - e^{-\mu s^2/\kappa}\bigr)
\]

with the **same** PBE parameters \(\kappa = 0.804\), \(\mu \approx 0.21951\),
plus PBE correlation (PW92 LDA base + PBE gradient correction). This is not
revPBE, which revises \(\kappa\) in the *rational* PBE \(F_x\) (see
[gpw-uks-revpbe](#gpw-uks-revpbe) and
[gpw-revpbe-si](gpw-rks.md#gpw-revpbe-si)). The libxc / CP2K names are
`GGA_X_RPBE` + `GGA_C_PBE`. In CP2K **2026.1** the short tokens
`XC_FUNCTIONAL RPBE` and `PARAMETRIZATION RPBE` are not valid enumerations,
so the CP2K input uses nested `&GGA_X_RPBE` / `&GGA_C_PBE` subsections.

Atomiverse routes RPBE through the shared GGA grid path used for PBE,
PBEsol, revPBE and BLYP (`xc_grid_rpbe_spin`, `cpu::xc::XCType::RPBE`). The
code is the Common setup snippet with `cpu::xc::XCType::RPBE`. The closed-shell
example is [gpw-rpbe-water](gpw-rks.md#gpw-rpbe-water).

### Validation

| Quantity | CP2K | Atomiverse | Tol |
| -------- | ---: | ---------: | --- |
| \(E_{\mathrm{tot}}\) [Ha] | **−31.97338355451434** | −31.9733736562 | **1e-3 Ha** |
| \(\langle S^2\rangle\) (single det.) | **2.005630** | 2.005630 | **0.15** |

```text
  *** SCF run converged in    15 steps ***
  Total energy:                                               -31.97338355451434
  Ideal and single determinant S**2 :                    2.000000       2.005630
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.973383554514335
 FUNCTIONAL| GGA_X_RPBE: … {scale=1.000, spin-polarized}
 FUNCTIONAL| GGA_C_PBE: … {scale=1.000, spin-polarized}
```

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| O₂ UKS-RPBE, Γ (59 SCF iters) | **30.4** | **82.0** | **2.70** |

For \(G_0W_0\) on an RPBE reference see
[ugw-uks-rpbe](gpw-periodic-mp2.md#ugw-uks-rpbe).

## gpw-uks-smearing — Multi-k UKS with Fermi–Dirac smearing, BCC Na {#gpw-uks-smearing}


### Method

Metals need **fractional band occupations** and a shared chemical potential
\(\mu\) that conserves the valence electron count. On `GpwDft` this uses
`set_spin` as the UKS seed, `set_smearing` (Fermi–Dirac or
Methfessel–Paxton) and a multi-k mesh. Spin-orbital occupations \(f_{\sigma kb}\in[0,1]\) reuse
`cpu::pw::internal` with `spin_degen = 1`, and **one shared** \(\mu\) spans
\(\alpha\) and \(\beta\). Under smearing, `n_alpha`/`n_beta` only seed the
occupations, so the magnetization is free. With
\(x = (\varepsilon-\mu)/\sigma\) and \(\sigma =\) `degauss` (converted to
Hartree inside the SCF):

| Kind | \(f(x)\) | Public enum |
| ---- | -------- | ----------- |
| Fixed integer | step fill of `n_alpha`/`n_beta` | `Smearing::none` (default) |
| Fermi–Dirac | \(1/(1+e^{x})\) | `Smearing::fermi_dirac` |
| Methfessel–Paxton order \(N\) | MP series; `order` is the third argument of `set_smearing` | `Smearing::methfessel_paxton` |

The Fermi search fixes

\[
N_{\mathrm{occ}}
  = \sum_{\sigma,k,b} w_k\, f_{\sigma kb}(\varepsilon_{\sigma kb},\mu,\sigma)
  = Z_{\mathrm{val}}\cdot N_{\mathrm{atoms}}
\]

(BCC Na with GTH-PBE-q9: \(N_e = 2\times 9 = 18\)). GPW fills the full AO spectrum, so there is no
number of empty bands to choose. With the FD entropy
\(s = -[f\ln f+(1-f)\ln(1-f)]\) per spin-orbital, the SCF total is the Mermin
free energy

\[
F = E_{\mathrm{KS}} - TS,\qquad
E_{\mathrm{entropy}} = -TS = -\sigma\sum_{\sigma,k,b} w_k\, s_{\sigma kb}.
\]

`GpwResult.energy_ha` [Ha] is \(F\), `e_entropy` is \(-TS\), `e_fermi` is
\(\mu\) [Ha], and `n_elec_occ` is \(N_{\mathrm{occ}}\).

**Identities.** On multi-k H₂ (\(1\times1\times2\), both \(N_e=2\)), UKS
\(n_\alpha=n_\beta=1\) + FD matches RKS \(n_{\mathrm{occ}}=1\) + FD to
\(\lvert\Delta F\rvert \lesssim 10^{-15}\) Ha. BCC Na is non-magnetic: a ferro seed collapses
under smearing to the RKS FD free energy
([gpw-metallic-smearing](gpw-rks.md#gpw-metallic-smearing)) to
\(\sim 4\times 10^{-10}\) Ha.

```cpp
// BCC conventional cubic: 2 Na at (0,0,0) and (½,½,½); a in Å
constexpr double a_ang = 4.225;
cpu::Frame frame(2);
const double frac[2][3] = {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.5}};
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 11;
    frame.span(kAtom_x)[i] = frac[i][0] * a_ang;
    frame.span(kAtom_y)[i] = frac[i][1] * a_ang;
    frame.span(kAtom_z)[i] = frac[i][2] * a_ang;
}
frame.box = cpu::Box::cubic(a_ang);

GpwDft m{{cpu::gpw::Kind{
    molrs::Element::Na,
    cpu::gpw::GaussianBasis(molrs::Element::Na, "DZVP-MOLOPT-SR-GTH"),
    cpu::gpw::GthPotential(molrs::Element::Na, "GTH-PBE-q9")}}, 150.0, cpu::xc::XCType::PADE};
m.set_spin(10, 8);  // ferro seed; M free under smearing
m.set_max_iter(80);
m.set_convergence(1e-6);
m.set_eps_default(1e-7);
m.set_mixing(0.4);
m.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});
m.set_smearing(ATV::electronic::Smearing::fermi_dirac, 0.02);  // Ry

m.build(frame);
const cpu::gpw::GpwResult& r = m.calc_energy(frame);  // frame.meta[kEnergy] = F [eV]
// r.energy_ha [Ha] F; r.e_fermi [Ha]; r.n_elec_occ ≈ 18; r.e_entropy [Ha] (−TS)
```

### Validation

| Quantity | Atomiverse | Notes |
| -------- | ---------: | ----- |
| Free energy \(F\) | **−92.1263307369 Ha** | 16 iterations |
| \(N_{\mathrm{occ}}=\sum_{\sigma k b} w_k f\) | **18.0** | valence count |
| \(E_F\) | **0.055827 Ha** | |
| Entropy term \(-\sigma S\) | **−2.26×10⁻⁴ Ha** | |

CP2K settings for the same crystal: Quickstep **LSD**
+ `&SMEAR METHOD FERMI_DIRAC` + `ADDED_MOS`, PADE,
GTH-PBE-q9 + DZVP-MOLOPT-SR-GTH, \(T_e = 3157.75\) K (\(\approx 0.02\) Ry
\(k_B T\)), MP \(2\times2\times2\), CUTOFF / REL_CUTOFF 150 / 40 Ry, NGRIDS 4,
MULTIPLICITY 3. The energies differ by about 0.6 Ha because ATV's single grid
and `EPS_DEFAULT` differ from CP2K's multigrid.

### Performance

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| Na, Fermi–Dirac: CP2K RKS, ATV UKS (16 iterations), OMP=4 | **89.51** | **≈ 1.56** | **≈ 0.017** |

The two runs use different grids.

### Limitations

- For a magnetic metal see plane-wave bulk Fe
  ([pw-uks-fe-smearing](pw-smearing.md#pw-uks-fe-smearing)). For closed-shell
  plane-wave smearing see [pw-smearing-al](pw-smearing.md#pw-smearing-al).
- OT + smearing throws at `build()`: only diagonalization SCF is supported.
- Fermi–Dirac and Methfessel–Paxton only; no cold, Marzari–Vanderbilt or
  Gaussian smearing.
