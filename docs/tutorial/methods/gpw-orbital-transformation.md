# GPW orbital transformation (OT)

Orbital Transformation (OT) is a diagonalization-free SCF minimizer for GPW
Kohn–Sham DFT: occupied MO coefficients are optimized on the Stiefel-type
manifold \(C^\dagger S C = I\) instead of a dense generalized eigensolve +
Pulay DIIS every outer step. The only switch is
`cpu::gpw::GpwDft::set_orbital_transformation` (default off). It
combines with open-shell fillings (`set_spin`), Bloch sampling
(`set_k_points`) and Dudarev `set_plus_u`. It does **not** combine with
`set_smearing`: `build()` refuses the pair, see
[Smearing](#smearing). The Γ sections bind the configured method through
`cpu::gpw::GPWEvaluator(std::move(dft), …)` and run `cpu::single_point(frame,
eval)`; the multi-k sections call the method directly (`build(frame)` →
`calc_energy(frame)`). Energy on the Frame is **eV** (`kEnergy`); the Hartree total,
\(\langle S^2\rangle\) and the DFT+U energy are on the result
(`last_energy_hartree()`, `last_s2()`, `GpwResult::{energy_ha, e_dftu, s2, n_kpts}`).

Three Γ-point sections compare with CP2K 2026.1 OT and with ATV diagonalization
on the same grids: `ot-minimizer-water` (closed-shell RKS), `ot-uks-o2`
(collinear UKS) and `ot-dftu` (UKS + DFT+U). The multi-k sections compare OT with
ATV diagonalization. Build with `-DATV_BUILD_GPW=ON` (needs FFTW3).

| Variant | Spin | k | DFT+U |
| ------- | ---- | - | ----- |
| [ot-minimizer-water](#ot-minimizer-water) | RKS | Γ | — |
| [ot-uks-o2](#ot-uks-o2) | UKS | Γ | — |
| [ot-dftu](#ot-dftu) | UKS | Γ | ✓ |
| [ot-kpoints](#ot-kpoints) | RKS | multi-k | — |
| [ot-uks-kpoints](#ot-uks-kpoints) | UKS | multi-k | — |
| [ot-dftu-kpoints](#ot-dftu-kpoints) | RKS | multi-k | ✓ |
| [ot-uks-dftu](#ot-uks-dftu) | UKS | multi-k | ✓ |

Record of the comparison with the reference program: [`regressions/gpw/orbital-transformation/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/orbital-transformation).

## Common method

**GPW (Quickstep family).** Wavefunction in a contracted Gaussian AO basis;
density collocation on a uniform real-space grid set by the plane-wave cutoff
\(E_{\mathrm{cut}}\) [Ry]; Hartree via FFT Poisson; XC on the grid; potential
integrated back into the AO basis; core electrons removed by analytic GTH
pseudopotentials.

**OT parameterization** (VandeVondele & Hutter 2003; Kühne et al. 2020 §VII C).
For reference occupied coefficients \(C_0\) with \(C_0^\dagger S C_0 = I\) and
an \(S\)-tangent step \(x\) (\(C_0^\dagger S x = 0\)):

\[
C(x) = C_0\,\cos U + x\,U^{-1}\sin U,\qquad
U = (x^\dagger S x)^{1/2},
\]

which preserves \(C(x)^\dagger S C(x) = I\) for any such \(x\). Closed-shell
RKS uses occupation 2, so the band-energy gradient consistent with
\(P = 2\,C C^\dagger\) is

\[
g = (I - S C_0 C_0^\dagger)\,(4 H C_0);
\]

open-shell UKS uses occupation **1** per spin channel
(\(P_\sigma = C_\sigma C_\sigma^\dagger\)) with the gradient formed per spin
manifold (`internal/ot.h`).

**Minimization.** Preconditioned Polak–Ribière+ conjugate gradients on the
total energy, jointly over all spins and k points: \(H\) is the derivative of
the energy, with the +U term included, so the projected gradient is exact at
every step and its largest element decides convergence (1×10⁻⁵ Ha). One line
search per step (`OtLineSearch`): the band energy of the fixed Hamiltonian
gives the first trial, corrected by the ratio of the true to the band minimum in
the last search, and a parabola through the slope and the total energy of the
trial refines it. The preconditioners are dense and internal:
FULL_SINGLE_INVERSE-style at Γ and \(M = H + a S\) at
k points. Two details:

- Γ RKS starts with a fixed-step DIIS over the preconditioned gradients and
  ends with Pulay mixing of \(H\).
- The gradient also vanishes in a state that leaves a lower orbital of another
  symmetry empty. At convergence with two spins or k points the occupied bands
  are compared with the lowest ones of the final Hamiltonian; if they differ,
  the minimization goes on from the lowest ones. It finds a local minimum: a
  +U functional can have several.

**Smearing.**{#smearing} OT varies orbitals that are filled or empty. With
fractional occupations the active orbitals span the whole basis, where the
projected gradient is zero for any density, and only the occupations are left to
change. That is an unmixed fixed-point iteration and not a minimization, so
`build()` throws for `set_smearing` together with
`set_orbital_transformation(true)`. Diagonalize for a metal or a small gap
([gpw-metallic-smearing](gpw-rks.md#gpw-metallic-smearing),
[gpw-uks-smearing](gpw-uks.md#gpw-uks-smearing)).

**Diagonalization.** OT off (default): generalized diagonalization of
\((H_k^\sigma,S_k)\) + density mixing (`set_mixing`, ignored with OT). For a
gapped ground state both paths
reach the same self-consistent fixed point on identical grids.

**k sampling.** A `KPointList` in fractional reciprocal coordinates (CP2K
`&KPOINTS SCHEME GENERAL` / `UNIT B_VECTOR`) with relative weights, normalized
to unit sum, or a `MonkhorstPack` mesh {N_x,N_y,N_z} with the CP2K convention
\(\kappa_d = (2r - N_d - 1)/(2 N_d)\) (even \(N\) is Γ-avoiding) and optional
time-reversal folding (`time_reversal = true`, default; collinear, no SOC),
which doubles retained partners' weights. The mesh {1,1,1}
keeps the real Γ path; every other sampling uses complex Bloch \(H_k,S_k,C_k\). Multi-k sampling
needs a periodic cell: `build()` throws for `set_nonperiodic(true)`.

**Isolated electrostatics** (Γ sections). `set_nonperiodic(true)` selects
Martyna–Tuckerman Poisson (`PERIODIC NONE` / `PSOLVER MT`). The molecule must
sit **centered** in the cell: nonperiodic MT grids cover \([0,L)\), and atoms
near an edge truncate Gaussian tails and destroy the energy.

**DFT+U.** `set_plus_u` adds the Dudarev functional of
[gpw-dft-plus-u](gpw-dft-plus-u.md#gpw-dftu-nio) (symmetrized Mulliken
occupation, BZ-averaged on multi-k, \(U-J\) in eV); on the OT path \(V_U\) is
folded into the effective \(H\) that drives the manifold gradient — the same
\(E_U\) formula as the DIIS path. The +U energy has a meaning only for shells with fillings between
0 and 1. Where the basis functions of the shell overlap those of the neighbors
strongly (Si 3p in a double-zeta basis, for example), the Mulliken fillings can
leave that range, and the lowest energy of the functional is then a state
without physical meaning (fillings from −2.9 to 3.9 for Si with
\(U-J=4\) eV). OT finds that state, because it minimizes; diagonalization stays
near the start or does not converge. A warning names it.

## Common systems

**H₂ toy** (all multi-k H₂ variants): periodic cubic **8 × 8 × 8 Bohr** cell, H at
\((L/2 \pm 0.7,\, L/2,\, L/2)\) = (3.3, 4.0, 4.0) and (4.7, 4.0, 4.0) Bohr
(Frame in Å via `units::kBohrInAngstrom`), DZV-GTH-PADE / GTH-PADE-q1, PADE,
**100 Ry** single density grid. +U variants: H
\(L=0\), \(U-J=4.0\) eV; the fillings of this shell leave the range 0 to 1, so the
+U energies test the algorithm only.

```cpp
constexpr double b2a = units::kBohrInAngstrom;  // Frame is Å
const double L = 8.0 * b2a;                     // 8 Bohr
cpu::Frame frame(2);
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 1;
    frame.span(kAtom_x)[i] = 0.5 * L + (i == 0 ? -0.7 : 0.7) * b2a;
    frame.span(kAtom_y)[i] = 0.5 * L;
    frame.span(kAtom_z)[i] = 0.5 * L;
}
frame.box = cpu::Box::cubic(L);
const cpu::gpw::Kind H{molrs::Element::H,
                       cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                       cpu::gpw::GthPotential(molrs::Element::H, "GTH-PADE-q1")};
```

## Oracle

The reference is **CP2K 2026.1** (`cp2k.psmp`), which ctest does not run; inputs are under
[`tools/cp2k_oracle/inputs`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs). The Γ sections use CP2K `&OT` with
`MINIMIZER DIIS`, `PRECONDITIONER FULL_SINGLE_INVERSE` and `OUTER_SCF`. CP2K
2026.1 aborts OT with k-points (`OT not possible with kpoint calculations`,
`qs_scf_initialization.F`), and its OT keeps fixed integer occupations. The
multi-k sections therefore check OT against ATV diagonalization, complex
\(k=\Gamma\) against real Γ, and that U changes the energy.
Timings are compared with OT alone on both sides; see
[gpw-perf-baseline.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/gpw-perf-baseline.md)
for host and timers.

## Shared limitations

- Dense \(O(n_b^3)\) preconditioner inverse: no sparse / linear-scaling OT. The
  small-system timings do not forecast it.
- The plane-wave backend has no OT switch.
- No ROKS or spin projection, no noncollinear spin or SOC. The Liechtenstein full
  \(U,J\) tensor and GAPW / PAW projectors are not available.
- The Γ energies agree with CP2K multigrid (`NGRIDS 4` / `REL_CUTOFF 40`) to a
  few milli-Ha, because ATV uses a single density grid here. The H₂ toys test
  the algorithm, not chemistry.

## References

- J. VandeVondele, J. Hutter, *J. Chem. Phys.* **118**, 4365 (2003),
  doi:10.1063/1.1543154 — original OT
- T. D. Kühne et al., *J. Chem. Phys.* **152**, 194103 (2020) §VII C,
  doi:10.1063/5.0007045 — CP2K / formulation followed in-tree
- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW
- S. Goedecker, M. Teter, J. Hutter, *Phys. Rev. B* **54**, 1703 (1996) — PADE / GTH
- G. J. Martyna, M. E. Tuckerman, *J. Chem. Phys.* **110**, 2810 (1999) — MT Poisson
- P.-O. Löwdin, *Phys. Rev.* **97**, 1509 (1955) — \(\langle S^2\rangle\) of unrestricted determinants
- S. L. Dudarev et al., *Phys. Rev. B* **57**, 1505 (1998) — simplified \(U\);
  V. I. Anisimov, J. Zaanen, O. K. Andersen, *Phys. Rev. B* **44**, 943 (1991) — DFT+U
- Related: DIIS UKS [gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma); DIIS +U
  [gpw-dftu-nio](gpw-dft-plus-u.md#gpw-dftu-nio); multi-k UKS
  [gpw-kpoints-uks](gpw-uks.md#gpw-kpoints-uks); narrative
  [Ch. 9 GPW](../ch09-gpw.md); roadmap [`docs/roadmap/dft.md`](../../roadmap/dft.md)

## ot-minimizer-water — Γ RKS OT, isolated H₂O / PBE {#ot-minimizer-water}

OT total energy for the CP2K getting-started isolated water (PBE /
DZVP-MOLOPT-GTH / GTH-PBE / Martyna–Tuckerman) against CP2K OT,
plus OT against ATV diagonalization on the same grids.

```cpp
// CP2K getting-started h2o [Å], 10 Å cubic cell (MT Poisson)
const int z[3] = {8, 1, 1};
const double x[3]  = {5.0000, 5.7586, 4.2414};
const double y[3]  = {5.0000, 5.0000, 5.0000};
const double zc[3] = {5.0000, 5.5043, 5.5043};
// ... fill kAtom_atomic_number / kAtom_x/y/z; frame.box = cpu::Box::cubic(10.0);

cpu::gpw::GpwDft dft{{O, H}, 250.0, cpu::xc::XCType::PBE};  // DZVP-MOLOPT-GTH, GTH-PBE-q6/q1
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);
dft.set_orbital_transformation(true);

cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);
cpu::single_point(frame, eval);
const double e_ha = eval.last_energy_hartree();   // [Hartree]
const bool ok = eval.last_result().converged;
```

`examples/cpp/10_gpw.cpp` runs water at `400` Ry. The unit tests
(`tests/cpu/gpw/test_gpw.cpp`) compare OT with diagonalization for triplet O₂
with and without +U.

### Validation (vs CP2K)

Setup: isolated H₂O, closed shell; O (5, 5, 5), H (5.7586, 5, 5.5043),
H (4.2414, 5, 5.5043) Å; 10 Å cubic `PERIODIC NONE`, MT; DZVP-MOLOPT-GTH,
GTH-PBE-q6 (O) / GTH-PBE-q1 (H); PBE; **250 Ry**; `max_iter=200`, `tol=1e-7`.
CP2K 2026.1, 1 MPI rank ([`ot-minimizer-water-ot.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/ot-minimizer-water-ot.inp)).

| Quantity | Atomiverse | CP2K 2026.1 | Tol | Notes |
| -------- | ---------: | ----------: | --- | ----- |
| \(E_{\mathrm{tot}}\) OT [Ha] | −17.2118320442 | **−17.212848291913666** | **1.5×10⁻³ Ha** | |
| \(E_{\mathrm{tot}}\) diagonalization (ATV) [Ha] | −17.2118320442 | — | — | same grids as OT |
| \(\lvert E_{\mathrm{OT}}-E_{\mathrm{CP2K}}\rvert\) | \(1.02\times10^{-3}\) | — | ≤ 1.5×10⁻³ | |
| \(\lvert E_{\mathrm{OT}}-E_{\mathrm{DIIS}}\rvert\) (ATV) | \(<10^{-10}\) | — | ≤ 1×10⁻⁴ | |

The milli-Ha tolerance at 250 Ry absorbs residual grid / multigrid defaults
(NGRIDS / REL_CUTOFF / collocation) that differ from CP2K. At 400 Ry
CP2K OT gives −17.212337205347978 (DIAG −17.212337010579070).

### Performance

Cutoff 250 Ry, PBE, MT, single rank, `OMP_NUM_THREADS=4`.

| Run | CP2K OT [s] | ATV OT [s] | \(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\) |
| --- | ----------: | ---------: | --: |
| Total | 2.496 | 2.99 | 1.20 |

The SCF alone takes ATV ~1.57 s.

## ot-uks-o2 — Γ UKS OT, triplet O₂ / PADE {#ot-uks-o2}

OT on Γ-point collinear UKS GPW: separate α/β occupied manifolds
(\(C_\sigma^\dagger S C_\sigma = I\)), spin-resolved PADE LSD, MT isolation.
The section compares the triplet O₂ OT total energy and Löwdin \(\langle S^2\rangle\) (single
unrestricted determinant, not spin-projected; ideal \(S(S+1)=2\)) with CP2K
OT at **250 Ry**, and OT with ATV diagonalization. Valence bookkeeping: O
GTH-PBE-q6 → 12 valence e⁻, multiplicity 3 ⇒ \(N_\alpha=7\), \(N_\beta=5\) (not
all-electron \(9/7\)). The same molecule with diagonalization at 400 Ry is
[gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma).

```cpp
// O₂, R = 1.2075 Å, centered in a cubic L = 12.0 Å cell (MT requires centering);
// kAtom_mass 15.999
cpu::gpw::GpwDft dft{{O}, 250.0, cpu::xc::XCType::PADE};  // DZVP-MOLOPT-GTH / GTH-PBE-q6
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.4);
dft.set_nonperiodic(true);
dft.set_orbital_transformation(true);
dft.set_spin(7, 5);  // multiplicity 3, 12 valence e⁻
cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);

cpu::single_point(frame, eval);
const double e_ha = eval.last_energy_hartree();       // [Ha]
const double s2 = eval.last_s2();                     // Löwdin ⟨S²⟩
```

### Validation (vs CP2K)

CP2K **2026.1** (`cp2k.psmp`, git:5e54ba2),
[`o2_uks_ot_pade.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/ot-uks-o2/o2_uks_ot_pade.inp). Geometry: O (6, 6, 5.39625), O (6, 6, 6.60375) Å, bond
along *z*, **12 × 12 × 12 Å** `PERIODIC NONE`, MT; DZVP-MOLOPT-GTH /
GTH-PBE-q6; PADE LSD; **250 Ry**.

| Quantity | CP2K | Atomiverse | Tol | Notes |
| -------- | ---: | ---------: | --- | ----- |
| \(E_{\mathrm{tot}}\) OT [Ha] | **−31.770029989852723** | −31.7690551868 | **2.5×10⁻³ Ha** | single grid vs CP2K multigrid |
| \(\langle S^2\rangle\) (single det.) | **2.004666** | 2.004663 | **0.15** | UKS contamination |
| \(\lvert E_{\mathrm{OT}}-E_{\mathrm{DIIS}}\rvert\) (ATV) | — | \(1\times10^{-10}\) Ha | **1×10⁻⁴ Ha** | same grid |
| Frame energy consistency | — | \(E_{\mathrm{eV}}/k_{\mathrm{Ha\to eV}} \equiv E_{\mathrm{Ha}}\) | \(10^{-9}\) Ha | `kEnergy` vs `last_energy_hartree()` |

```text
  *** SCF run converged in    30 steps ***
  Total energy:                                               -31.77002998985272
  Ideal and single determinant S**2 :                    2.000000       2.004666
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -31.770029989852723
```

With diagonalization at **400 Ry** CP2K gives −31.7698035 Ha.

### Performance

Cutoff 250 Ry, PADE LSD, MT, single rank, `OMP_NUM_THREADS=4`,
`OMP_PROC_BIND=close`.

| Run | Wall [s] |
| --- | -------: |
| CP2K OT (1 MPI × 4 OMP, 30 iterations) | **8.68** |
| ATV diagonalization | **~11** |

## ot-dftu — Γ UKS OT + DFT+U, NiO molecule {#ot-dftu}

OT combined with Dudarev DFT+U on Γ-point UKS GPW — the path for a correlated
open-shell system that needs both a diagonalization-free minimizer and a
Hubbard \(U_{\mathrm{eff}}\). OT on with non-empty `plus_u` on UKS runs
OT with \(V_U\) in the effective \(H\); OT+U and diagonalization+U converge to the same fixed
point within **1×10⁻³ Ha** on identical single-grid settings. Same chemistry as
[gpw-dftu-nio](gpw-dft-plus-u.md#gpw-dftu-nio), with OT on both sides (CP2K
needs `&OT` to converge this molecule).

```cpp
// NiO molecule, R = 1.668 Å along z, centered in a 10 Å cubic cell (MT);
// kAtom_mass 58.693 / 15.999
constexpr double L = 10.0;
cpu::gpw::GpwDft dft{{Ni, O}, 250.0, cpu::xc::XCType::PADE};
dft.set_max_iter(300);
dft.set_convergence(1e-5);
dft.set_mixing(0.35);  // diagonalization only; ignored with OT
dft.set_nonperiodic(true);
dft.set_orbital_transformation(true);
dft.set_spin(13, 11);  // multiplicity 3, 24 valence e⁻
dft.set_plus_u({{molrs::Element::Ni, /*l=*/2, /*u_minus_j_ev=*/6.0}});
cpu::gpw::GPWEvaluator eval(std::move(dft));

cpu::single_point(frame, eval);
const cpu::gpw::GpwResult& r = eval.last_result();
const double e_u = r.e_dftu;                             // [Ha]
const double m_Ni = r.mulliken_spin.empty() ? 0.0 : r.mulliken_spin[0];
```

### Validation (vs CP2K)

| Item | Value |
| ---- | ----- |
| System | NiO **molecule**, charge 0, UKS multiplicity 3 |
| Bond | \(R(\mathrm{Ni–O})=\) **1.668 Å** along *z*, **centered** |
| Coordinates (Å) | Ni (5, 5, 4.166), O (5, 5, 5.834) |
| Cell | **10 × 10 × 10 Å**, `PERIODIC NONE`, MT |
| Basis | Ni `SZV-GTH-PADE-q18`, O `SZV-GTH-PADE` |
| PP | Ni `GTH-PADE-q18` (18e), O `GTH-PADE-q6` (6e) → **24** valence e⁻ |
| XC | PADE (LDA LSD) |
| DFT+U | Ni \(L=2\), \(U-J=6.0\) eV, `PLUS_U_METHOD MULLIKEN` |
| Cutoff | **250 Ry** (ATV single density grid; CP2K `NGRIDS 4` / `REL_CUTOFF 40`) |
| Spin | \(N_\alpha=13\), \(N_\beta=11\) |
| SCF | CP2K: OT `FULL_SINGLE_INVERSE` + OUTER_SCF ([`nio_mol_pade_u_ot.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/ot-dftu/nio_mol_pade_u_ot.inp), OMP=8); ATV: OT on, `tol=1e-5`, `max_iter=300` |

| Quantity | CP2K | Atomiverse | Tol | Notes |
| -------- | -------: | ---------: | ---------------- | ----- |
| \(E_{\mathrm{tot}}\) [Ha] | **−184.92466076474310** | −184.94816 | **5×10⁻² Ha** | single-grid vs multigrid+OT |
| \(\lvert\Delta E\rvert\) vs CP2K | — | **2.35×10⁻²** Ha | ≤ 5×10⁻² | |
| \(\lvert E_{\mathrm{OT+U}}-E_{\mathrm{DIIS+U}}\rvert\) (ATV) | — | **1.2×10⁻⁶** Ha | **1×10⁻³ Ha** | |
| DFT+U energy [Ha] | **0.05230865222344** | 0.08147 | \(>10^{-4}\) | `r.e_dftu`; the [projectors](gpw-dft-plus-u.md) differ |
| \(\langle S^2\rangle\) (single det.) | **2.019198** | 2.0142 | **0.25** | ideal \(S(S+1)=2\) |
| Mulliken \(m_{\mathrm{Ni}}\) [e] | **1.177632** | 1.117 | **0.5** and \(m_{\mathrm{Ni}}>0.3\) | spin localization |
| Frame energy consistency | — | \(E_{\mathrm{eV}}/k_{\mathrm{Ha\to eV}}\equiv E_{\mathrm{Ha}}\) | \(10^{-9}\) Ha | |
| SCF | converged | `r.converged` | — | 77 OT iterations (ATV) |

```text
  DFT+U energy:                                                 0.05230865222344
  Ideal and single determinant S**2 :                    2.000000       2.019198
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]           -184.924660764743095
```

### Performance

Cutoff 250 Ry, PADE+U, MT, single rank, `OMP_NUM_THREADS=8`.

| Run | Wall [s] |
| --- | -------: |
| CP2K OT+U, multigrid | **13.65** |
| ATV diagonalization+U, single grid | **3.03** |

### Limitations

- Molecule, not solid AFM rocksalt NiO; SZV-only minimal basis — the shared
  limitations of [gpw-dftu-nio](gpw-dft-plus-u.md#gpw-dftu-nio) apply.
- Γ only. Multi-k OT+U is [ot-dftu-kpoints](#ot-dftu-kpoints) /
  [ot-uks-dftu](#ot-uks-dftu).

## ot-dftu-kpoints — Multi-k RKS OT + DFT+U, H₂ toy {#ot-dftu-kpoints}


Complex multi-k OT with Dudarev DFT+U: the joint minimization of the total
energy with \(E_U\) included (**Common method**).

```cpp
// H2 toy (Common systems)
GpwDft m{{H}, 100.0, cpu::xc::XCType::PADE};
m.set_max_iter(200);
m.set_convergence(1e-7);
m.set_mixing(0.35);
m.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});  // TR-fold → 4 k
m.set_orbital_transformation(true);
m.set_plus_u({{molrs::Element::H, /*l=*/0, /*u_minus_j_ev=*/4.0}});
m.build(frame);
const GpwResult& r = m.calc_energy(frame);    // r.energy_ha, r.e_dftu [Ha], r.n_kpts, r.iterations

// A1 / A2: explicit single k instead of the mesh, {{0, 0, 0}} for Γ
m.set_k_points(ATV::electronic::KPointList{{{0.25, 0.0, 0.0}}, {1.0}});
```

### Validation

Closed-shell RKS (\(n_{\mathrm{occ}}=1\)); k: A1 explicit Γ, A2 explicit
\(\kappa=(1/4,0,0)\), A3 MP \(2\times2\times2\) + time reversal → **4** k.

| # | Quantity | OT | Diagonalization | Tol |
| - | -------- | -: | --------------: | --- |
| A1 | \(E\) with U, Γ on the k path | −1.4640902990 Ha | −1.4640901758 Ha | \(10^{-4}\) Ha |
| A1 | \(e_{\mathrm{dftu}}\) | −0.428108 Ha | −0.428106 Ha | \(10^{-3}\) Ha |
| A2 | \(E\) with U, \(\kappa=\frac14\) | −1.4593842475 Ha | −1.4593841083 Ha | \(10^{-4}\) Ha |
| A3 | \(E(U=0)\), MP\(2^3\) | −1.1816108358 Ha | −1.1816108358 Ha | \(10^{-4}\) Ha |
| A3 | \(E(U=4)\), MP\(2^3\) | −1.4554800573 Ha | −1.4554799317 Ha | \(10^{-4}\) Ha |
| A3 | \(e_{\mathrm{dftu}}\) | −0.431251 Ha | −0.431250 Ha | \(10^{-3}\) Ha |
| A3 | \(n_{\mathrm{kpts}}\) | 4 | 4 | exact |

OT needs 8–11 iterations with U, diagonalization 43–50.

### Limitations

- Toy H \(L=0\) U on DZV PADE, not a correlated solid.
- Multi-k UKS OT+U is [ot-uks-dftu](#ot-uks-dftu).

## ot-kpoints — Multi-k RKS OT, compact H₂ {#ot-kpoints}


Closed-shell multi-k OT on complex Bloch \(C_k\) (\(C_k^\dagger S_k C_k = I\)
per \(k\), Hermitian \(H_k,S_k\), k-summed density, joint CG). The
energy is compared with multi-k diagonalization on identical grids. With U or
UKS see the sibling variants.

```cpp
// H2 toy (Common systems); explicit single k = (1/4, 0, 0)
GpwDft ot{{H}, 100.0, cpu::xc::XCType::PADE};
ot.set_max_iter(200);
ot.set_convergence(1e-8);
ot.set_eps_default(1e-7);
ot.set_orbital_transformation(true);
ot.set_k_points(ATV::electronic::KPointList{{{0.25, 0.0, 0.0}}, {1.0}});
ot.build(frame);
const auto& ro = ot.calc_energy(frame);       // ro.energy_ha [Ha]; ro.n_kpts; ro.k_frac

// Monkhorst–Pack 2×1×1 with time reversal (A3)
GpwDft mp{{H}, 100.0, cpu::xc::XCType::PADE};
mp.set_max_iter(200);
mp.set_convergence(1e-8);
mp.set_orbital_transformation(true);
mp.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
```

### Validation

| Quantity [Ha] | OT | Diagonalization | Tol |
| ------------- | -: | --------------: | --- |
| \(E_{\mathrm{tot}}\), \(\kappa=1/4\) | **−1.1871790823** | −1.1871790823 | 1×10⁻⁴ |
| \(E_{\mathrm{tot}}\), real Γ | −1.1917680758 | −1.1917680758 | 1×10⁻⁴ |
| \(E_{\mathrm{tot}}\), Γ on the k path | −1.1917680758 | −1.1917680758 | 1×10⁻⁶ vs real Γ |
| \(E_{\mathrm{tot}}\), MP \(2\times1\times1\) | −1.1871793988 | −1.1871793989 | 1×10⁻⁴ |

SCF `max_iter=200`; `tol=1e-8` and `set_eps_default(1e-7)` for the single k
points, `tol=1e-7` and the default `eps_default` for the mesh.

## ot-uks-dftu — Multi-k UKS OT + DFT+U, high-spin H₂ {#ot-uks-dftu}


Multi-k collinear UKS OT with Dudarev DFT+U: the dual-spin loop of
[ot-uks-kpoints](#ot-uks-kpoints) with \(E_U\) in the energy. High-spin H₂ (\(N_\alpha=2\), \(N_\beta=0\),
two valence e⁻ on GTH-q1 H).

```cpp
// H2 toy (Common systems): MP 2×1×1, time reversal, OT + U
GpwDft m{{H}, 100.0, cpu::xc::XCType::PADE};
m.set_spin(2, 0);
m.set_max_iter(200);
m.set_convergence(1e-7);
m.set_mixing(0.35);
m.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
m.set_orbital_transformation(true);
m.set_plus_u({{molrs::Element::H, /*l=*/0, /*u_minus_j_ev=*/4.0}});
m.build(frame);
const GpwResult& r = m.calc_energy(frame);   // r.energy_ha, r.e_dftu [Ha], r.s2, r.n_kpts
// A2: the explicit point (0.25, 0, 0)
```

### Validation

k: A1 explicit Γ (complex path at the Γ limit), A2 \(\kappa = (¼, 0, 0)\),
A3 MP **2×1×1** with time reversal. ATV: `tol=1e-7`, `max_iter=200`.

| # | Quantity | OT | Diagonalization | Tol |
| - | -------- | -: | --------------: | --- |
| A1 | \(E\) with U, Γ on the k path | −1.0223138753 Ha | −1.0223138043 Ha | 1×10⁻⁴ Ha |
| A1 | \(e_{\mathrm{dftu}}\) | −0.420624 Ha | −0.420617 Ha | 1×10⁻³ Ha |
| A2 | \(E\) with U, κ=¼ | −1.0497763606 Ha | −1.0497762172 Ha | 1×10⁻⁴ Ha |
| A2 | \(\langle S^2\rangle\) | 2.0000 | 2.0000 | 1×10⁻⁶ |
| A3 | \(E(U=0)\), MP 2×1×1 | −0.7898437516 Ha | −0.7898437516 Ha | 1×10⁻⁴ Ha |
| A3 | \(E(U=4)\), MP 2×1×1 | −1.0497763606 Ha | −1.0497762172 Ha | 1×10⁻⁴ Ha |
| A3 | \(e_{\mathrm{dftu}}\) | −0.417749 Ha | −0.417747 Ha | 1×10⁻³ Ha |

OT needs 12–13 iterations with U. Diagonalization needs 48–102.

## ot-uks-kpoints — Multi-k UKS OT, high-spin H₂ {#ot-uks-kpoints}


Multi-k collinear UKS OT on the complex Bloch path with dual spin manifolds
(occupation 1 per spin; joint PR+ CG over spin × k on the total
energy), between multi-k RKS OT ([ot-kpoints](#ot-kpoints)) and Γ UKS OT
([ot-uks-o2](#ot-uks-o2)). The checks are OT against diagonalization and real Γ
against Γ on the k path.

```cpp
// H2 toy (Common systems); multi-k collinear UKS OT at κ = (1/4, 0, 0)
cpu::gpw::GpwDft ot{{H}, 100.0, cpu::xc::XCType::PADE};
ot.set_spin(2, 0);  // high-spin H₂: Nα=2, Nβ=0
ot.set_max_iter(200);
ot.set_convergence(1e-8);
ot.set_eps_default(1e-7);
ot.set_orbital_transformation(true);
ot.set_k_points(ATV::electronic::KPointList{{{0.25, 0.0, 0.0}}, {1.0}});
ot.build(frame);
const auto& res = ot.calc_energy(frame);      // res.energy_ha [Ha]; res.s2; res.n_kpts; res.k_frac
// A3: folded 2×1×1 mesh; A1: explicit Γ vs real Γ
```

### Validation

SCF `max_iter=200`, `tol=1e-8`, `set_eps_default(1e-7)`.

| Quantity [Ha] | OT | Diagonalization | Tol |
| ------------- | -: | --------------: | --- |
| \(E\), κ=¼ | **−0.7898435981** | −0.7898435981 | 1×10⁻⁴ |
| \(E\), real Γ | −0.7516521572 | −0.7516521573 | 1×10⁻⁴ |
| \(E\), Γ on the k path | −0.7516521572 | −0.7516521572 | 1×10⁻⁶ vs real Γ |

CP2K diagonalization does not converge reliably for this system (the outer SCF
energy oscillates), so no CP2K value is given. Multi-k UKS forces and
stress are [gpw-kpoint-uks-forces](gpw-uks.md#gpw-kpoint-uks-forces) /
[gpw-kpoint-uks-stress](gpw-uks.md#gpw-kpoint-uks-stress).
