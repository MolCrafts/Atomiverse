# GPW Dudarev DFT+U

Dudarev DFT+U on collinear unrestricted
GPW corrects self-interaction on partially filled correlated shells by adding an
effective Hubbard \(U_{\mathrm{eff}}=U-J\) energy and potential. It is set
on the concrete method: `cpu::gpw::GpwDft::set_plus_u` takes one
`PlusU{element, l, u_minus_j_ev}` per shell (\(U-J\) in **eV**,
converted to Hartree inside), next to the integer spin fillings of `set_spin`
and, for Bloch sampling, `set_k_points`. The method runs directly
(`build(frame)` → `calc_energy(frame)` / `calc_forces(frame)` / `calc_stress(frame)`;
`gpw_stress_fd` gives the stress by finite differences of converged energies), or is bound into an outer
`cpu::Evaluate` / `cpu::single_point` through `cpu::gpw::GPWEvaluator`
(constructor argument `compute_forces`, `set_compute_stress`). Total energy on the Frame is **eV** (`kEnergy`); Hartree
totals, the DFT+U contribution `GpwResult::e_dftu`, \(\langle S^2\rangle\) and
Mulliken spins are on the result objects.

The sections cover the Γ-point energy (`gpw-dftu-nio`), Γ analytic cell stress
(`gpw-dftu-stress`), multi-k analytic forces and stress
(`gpw-dftu-kpoint-forces`, `gpw-dftu-kpoint-stress`) and the multi-k SCF energy
([gpw-dftu-kpoints](#gpw-dftu-kpoints)). All use the CPU method and PADE LSD.
Build with `-DATV_BUILD_GPW=ON` (needs FFTW3).

Record of the comparison with the reference program: [`regressions/gpw/dft-plus-u/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/dft-plus-u).

## Common method

**GPW (Quickstep family).** Wavefunction in contracted Gaussians; density /
Hartree / XC on a uniform real-space grid set by the plane-wave cutoff [Ry];
GTH pseudopotentials.

**UKS / PADE LSD.** Separate \(P^\alpha\), \(P^\beta\) (per \(\mathbf k\) on the
multi-k path); spin-resolved Padé LDA; integer fillings `n_alpha` / `n_beta`
(`set_spin`). The sections here use fixed integer fillings.
`set_smearing` can be combined with DFT+U under diagonalization, not with
`set_orbital_transformation`. Monkhorst–Pack meshes follow the CP2K convention
\(\kappa_d=(2r-N_d-1)/(2N_d)\) (even \(N\) is Γ-avoiding); optional
time-reversal folding of \(\pm\mathbf k\) (collinear, no SOC) doubles the
weights of retained partners; a `KPointList` gives
explicit points and relative weights instead.

**Gross Mulliken occupation, energy, potential.** Per element and angular momentum
\(L\), the occupation on the AO subspace of atom \(A\) with \(\ell=L\) is the
symmetrized Mulliken projection, BZ-averaged with weights \(w_k\) on the multi-k
path (Γ: a single term with \(w=1\)):

\[
n^{A\sigma}_{mm'} = \sum_k w_k\,\tfrac12\Big[
      (P_k^\sigma S_k)_{mm'} + (S_k P_k^\sigma)_{mm'}
    \Big]_{\text{Herm}}.
\]

The occupations are averaged over the BZ before the nonlinear Dudarev form —
partial per-rank occupations must not enter \(E_U\) under MPI k round-robin.
Energy (sum over atoms and spin; \(U\) in Hartree) and the potential added to
**every** spin Fock matrix \(H_k^\sigma\) on that subspace:

\[
E_U = \sum_{A\sigma}\frac{U_{\mathrm{eff}}}{2}\Big[\mathrm{Tr}\,n^{A\sigma}
  - \mathrm{Tr}(n^{A\sigma} n^{A\sigma})\Big],
\qquad
V^{A\sigma}_{mm'} = U_{\mathrm{eff}}\Big(\tfrac12\delta_{mm'} - n^{A\sigma}_{mm'}\Big).
\]

The SCF scatters the exact derivative
\(\partial E_U/\partial P = \tfrac12(\hat V S + S\hat V)\) for this
gross occupation. CP2K `MULLIKEN_CHARGES` agrees for a single s contraction
per atom. A multi-function shell here retains off-diagonal occupations.
Empty `plus_u` leaves the plain UKS/RKS path unchanged. On
multi-function shells \(E_U\) can be negative (occupation-matrix eigenvalues
outside \([0,1]\)); a final state with a filling outside \([-0.5,1.5]\) gives a
warning, because the +U energy has no meaning there.

**Optional AFM seed.** The third argument of `set_spin`, `atom_guess` (one value
per atom), biases only the **initial** UKS density. An antiferromagnetic solid
uses opposite signs on the two metal sites.

**Projector.** CP2K `PLUS_U_METHOD MULLIKEN`
projects on the on-site **net** AO block \(q_{ab} = P_{ab}S_{ab}\)
(elementwise; geometry-independent, so no occupation force term), while ATV
by default projects on the symmetrized **gross** product \(\tfrac12(PS+SP)\) restricted
to the block (geometry-dependent). Both energies and force contributions can differ by model (quantified in
[gpw-dftu-kpoint-forces](#gpw-dftu-kpoint-forces)).
`PlusUProjector::NetMulliken`, the fourth member of `PlusU`, selects the net
block. It works for Γ-point UKS without smearing and without
`set_orbital_transformation`, and has no stress.

## Frozen bands with DFT+U

`Bands.compute` first runs the method's SCF. For UKS with either projector,
the default Γ mesh and fixed occupations preserve the initial atomic
moments and level shift used by `calc_energy`. An explicit k-point list,
even one containing only Γ, uses a Bloch solve without atomic spin
seeding or level shifting. Each path point uses the same SCF occupations.
For `GrossMulliken` the spin potential \(\hat V^\sigma\)
is fixed, while the overlap changes with the path point \(q\).

\[
\Delta H^\sigma(q) =
\tfrac12\left(\hat V^\sigma S(q)+S(q)\hat V^\sigma\right).
\]

For `NetMulliken` leave the SCF mesh at its default Γ. The entire on-site
correction \(U_{\rm eff}(\delta_{ab}/2-q_{ba}^\sigma) S_{ab}\) is fixed,
including the on-site overlap. The path can leave Γ. Neither projector
changes the SCF energy or refills the Hubbard shells along the path.
For fixed occupations use one valence maximum across all points and both
spins when comparing energies. The indirect gap can span different spins.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(6.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
atoms.insert("x", np.array([2.63, 3.37]))
for axis in "yz":
    atoms.insert(axis, np.full(2, 3.0))
frame["atoms"] = atoms

shell = atv.gpw.GaussianBasisSet(
    1,
    0,
    [1],
    [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
    [[-0.0238943732], [-0.1397943259], [-0.2530970874], [-0.6955307423]],
)
h = atv.gpw.Kind(1, atv.gpw.GaussianBasis(1, "SZV-GTH-PADE", [shell]), "GTH-PBE-q1")
method = atv.gpw.GpwDft([h], 150, "PBE")
method.set_grid(1)
method.set_local_pp_on_grid(False)
method.set_spin(1, 1)
method.set_plus_u([atv.gpw.PlusU(1, 0, 1.0, atv.gpw.PlusUProjector.NetMulliken)])
method.build(frame)
bands = atv.gpw.Bands()
bands.set_n_bands(2)
bands.set_path([(i / 22, 0, 0) for i in range(12)])
path = bands.compute(method, frame)
assert path.scf_converged
print(path.gap_ha, np.asarray(path.eigenvalues_beta_ha) - path.e_vbm_ha)
```

## Stress and forces

**Analytic stress (all stress sections).** After one SCF, rebuild
\(P_k^\sigma\) and
\(W_k^\sigma=\sum_i^{n_\sigma}\varepsilon_i^\sigma c_i^\sigma(c_i^\sigma)^\dagger\)
(band energies include \(V_U\)); apply orthorhombic diagonal strain \(\pm h\) at
**fixed fractional** coordinates and take the central difference of the
**non-self-consistent** Lagrangian \(E_L[\{P_k^\sigma\},\{W_k^\sigma\};\varepsilon]\),
with \(E_U\) evaluated at fixed spin density and strained overlaps
(Hellmann–Feynman fixed-\(P\) + Pulay + \(E_U\)). Sign as CP2K `STRESS_TENSOR`:

\[
\sigma_{aa}
=
-\Omega^{-1}
\frac{\partial E_L}{\partial\varepsilon_{aa}}
\approx -\Omega^{-1}\frac{E_L(+h_a)-E_L(-h_a)}{2h},
\qquad a\in\{x,y,z\},
\]

Voigt order \((\sigma_{xx},\sigma_{yy},\sigma_{zz},\sigma_{xy},\sigma_{xz},\sigma_{yz})\),
default strain step \(h = 2\times 10^{-3}\) (`set_stress_strain`), shear components
exactly 0 (orthorhombic only). `GpwDft::calc_stress` returns eV/Å³ and writes Frame
`kStress` = σΩ [eV]; the tables below use Ha/Bohr³ (`last_stress_ha_bohr3()`, or
divide by `units::kHartreePerBohr3InEvPerAngstrom3`).
`gpw_stress_fd` converges the SCF again at each \(\pm h\) strained cell. Fixed-\(P\)+Pulay stress lives in
`src/cpu/gpw/internal/gpw_stress.cpp`.

## Common systems

**NiO molecule** (`gpw-dftu-nio`, `gpw-dftu-stress`): a molecule, not solid
AFM rocksalt.

| Item | Value |
| ---- | ----- |
| System | NiO **molecule**, charge 0, UKS multiplicity 3 |
| Bond | \(R(\mathrm{Ni–O})=\) **1.668 Å** along *z*, **centered** |
| Coordinates (Å) | Ni (5, 5, 4.166), O (5, 5, 5.834) |
| Cell | **10 × 10 × 10 Å**, `PERIODIC NONE` |
| Poisson | Martyna–Tuckerman (`PSOLVER MT` / `set_nonperiodic(true)`) |
| Basis | Ni `SZV-GTH-PADE-q18`, O `SZV-GTH-PADE` |
| PP | Ni `GTH-PADE-q18` (18e), O `GTH-PADE-q6` (6e) → **24** valence e⁻ |
| XC | PADE (LDA LSD) |
| DFT+U | Ni \(L=2\), \(U-J=6.0\) eV, `PLUS_U_METHOD MULLIKEN` |
| Cutoff | **250 Ry** (ATV single density grid; CP2K `NGRIDS 4` / `REL_CUTOFF 40`) |
| Spin | \(N_\alpha=13\), \(N_\beta=11\) |
| SCF | CP2K: OT `FULL_SINGLE_INVERSE` + OUTER_SCF (diagonalization + Broyden does not converge); ATV: DIIS-style mix 0.35, `tol=1e-5`, `max_iter=300` |

CP2K 2026.1 energy (revision 85b8a9b49c, [`nio_mol_pade_u.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-nio/nio_mol_pade_u.inp), OMP=8):

```text
  DFT+U energy:                                                 0.05230865222345
  Total energy:                                              -184.92466076474312
  Ideal and single determinant S**2 :                    2.000000       2.019198
       1     Ni       1         9.343192     8.165560     0.491248     1.177632
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]           -184.924660764743123
```

The geometry must be **centered** for MT: off-centre molecules destroy energy
parity. Rocksalt AFM NiO (2 f.u.) does **not** converge under SZV / Γ-only in
CP2K (diagonalization + Broyden, or a restart without U) within 200–300 steps
([`nio_afm_pade_u.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-nio/nio_afm_pade_u.inp),
[`nio_afm_pade_nou.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-nio/nio_afm_pade_nou.inp)).

**High-spin H₂ toy** (`gpw-dftu-kpoint-forces`, `gpw-dftu-kpoint-stress`):
H₂ (M = 3, \(N_\alpha=2\), \(N_\beta=0\)), compressed 1.0 Bohr bond along *x*
(H1 \((5.5, 6.0, 6.0)\), H2 \((6.5, 6.0, 6.0)\) Bohr), cubic **12 Bohr**
periodic cell, DZV-GTH-PADE / GTH-PADE-q1, PADE LSD, H \(L=0\), **100 Ry**,
local GTH on the grid, MONKHORST-PACK **1×1×2** with time reversal
(→ `nk=1`), SCF mix 0.35, `max_iter=120`.

## Oracle

The reference is **CP2K 2026.1** Quickstep (`cp2k.psmp`, OMP=8); ctest does not
run it. CP2K runs multigrid + OT while ATV runs a single density grid with DIIS
mixing, so absolute energies agree to **5×10⁻² Ha**. Where CP2K gives no usable
absolute number (the H₂ toys: unphysical Mulliken charges; multi-k NiO: no SCF
convergence) the checks are analytic against finite-difference derivatives and
the Γ limit (complex \(k=\Gamma\) equals real Γ).

## Shared limitations

- **Molecules and toys, not solid chemistry.** Rocksalt AFM NiO needs
  k-points and a larger basis; SZV is a minimal PADE GTH basis.
- The sections use PADE LSD. The spin GGAs of `GpwDft` accept DFT+U as well.
- A closed shell at Γ refuses DFT+U: use `set_spin` or `set_k_points`.
  `set_k_points` refuses `set_nonperiodic(true)`.
- The Liechtenstein full \(U,J\) tensor, orbital-dependent U ramping and GAPW /
  PAW projectors are not available.
- Stress: orthorhombic diagonals only (no shear / triclinic).

## References

- V. I. Anisimov, J. Zaanen, O. K. Andersen, *Phys. Rev. B* **44**, 943 (1991) — DFT+U
- S. L. Dudarev et al., *Phys. Rev. B* **57**, 1505 (1998) — simplified rotationally invariant \(U\)
- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW
- J. VandeVondele, M. Krack, F. Mohamed, M. Parrinello, T. Chassaing, J. Hutter, *Comput. Phys. Commun.* **167**, 103 (2005) — Quickstep GPW, forces
- S. Goedecker, M. Teter, J. Hutter, *Phys. Rev. B* **54**, 1703 (1996) — PADE / GTH
- G. J. Martyna, M. E. Tuckerman, *J. Chem. Phys.* **110**, 2810 (1999) — MT Poisson
- O. H. Nielsen, R. M. Martin, *Phys. Rev. B* **32**, 3780 (1985) — stress theorem
- CP2K 2026.1 `src/dft_plus_u.F` — S-weighted KS contribution and `matrix_w` correction
- Related: UKS without U [gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma);
  closed-shell analytic stress [gpw-analytic-stress](gpw-rks.md#gpw-analytic-stress);
  strain-FD stress [gpw-stress-water](gpw-rks.md#gpw-stress-water); plain k
  forces [gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces); multi-k UKS
  [gpw-kpoints-uks](gpw-uks.md#gpw-kpoints-uks),
  [gpw-kpoint-uks-stress](gpw-uks.md#gpw-kpoint-uks-stress); narrative GPW
  [Ch. 9](../ch09-gpw.md); roadmap [`docs/roadmap/dft.md`](../../roadmap/dft.md)

## gpw-dftu-nio — Γ-UKS DFT+U energy, NiO molecule {#gpw-dftu-nio}

Γ-point unrestricted GPW with PLUS_U on the Ni \(d\) shell, run through
`GPWEvaluator` + `cpu::single_point`.

```cpp
// frame: NiO, R = 1.668 Å along z, centred in a cubic L = 10.0 Å cell
cpu::gpw::GpwDft dft{{Ni, O}, 250.0, cpu::xc::XCType::PADE};
dft.set_max_iter(300);
dft.set_convergence(1e-5);
dft.set_mixing(0.35);
dft.set_nonperiodic(true);
dft.set_spin(13, 11);  // multiplicity 3, 24 valence e⁻
dft.set_plus_u({{molrs::Element::Ni, /*l=*/2, /*u_minus_j_ev=*/6.0}});
cpu::gpw::GPWEvaluator eval(std::move(dft));

cpu::single_point(frame, eval);          // frame: Ni/O masses 58.693 / 15.999

const double e_ha = eval.last_energy_hartree();          // [Ha]
const double e_ev = frame.meta.get(kEnergy);             // [eV]
const cpu::gpw::GpwResult& r = eval.last_result();
const double e_u = r.e_dftu;                             // [Ha]
const double s2 = eval.last_s2();                        // Löwdin ⟨S²⟩
const double m_Ni = r.mulliken_spin.empty() ? 0.0 : r.mulliken_spin[0];
```

### Validation (vs CP2K)

| Quantity | CP2K | Atomiverse | Tol | Notes |
| -------- | -------: | ---------: | ---------------- | ----- |
| \(E_{\mathrm{tot}}\) [Ha] | **−184.92466076474312** | −184.94816 | **5×10⁻² Ha** | single-grid vs multigrid+OT |
| \(\lvert\Delta E\rvert\) vs CP2K | — | **2.35×10⁻²** Ha | ≤ 5×10⁻² | |
| DFT+U energy [Ha] | **0.05230865222345** | 0.08147 | \(>10^{-4}\) | `r.e_dftu`; the projectors differ |
| \(\langle S^2\rangle\) (single det.) | **2.019198** | 2.0142 | **0.25** | ideal \(S(S+1)=2\) |
| Mulliken \(m_{\mathrm{Ni}}\) [e] | **1.177632** | 1.117 | **0.5** and \(m_{\mathrm{Ni}}>0.3\) | |
| Frame energy consistency | — | \(E_{\mathrm{eV}}/k_{\mathrm{Ha\to eV}}\equiv E_{\mathrm{Ha}}\) | \(10^{-9}\) Ha | |
| SCF | converged | `r.converged` | — | 38 iterations (ATV) |

### Performance

Cutoff 250 Ry, PADE+U, MT, single rank, `OMP_NUM_THREADS=8`.

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | Caveat |
| ---- | ------------------------: | ----------------------: | ----: | ------ |
| NiO mol PADE+U / SZV / MT, Γ | **15.79** | **3.29** | **0.21** | CP2K OT+OUTER_SCF multigrid; ATV Release single density grid |

The ratio is for this SZV molecule; it does not forecast solid NiO, multigrid parity, or OT vs DIIS on identical algorithms.

## gpw-dftu-stress — Γ-UKS DFT+U analytic cell stress, NiO molecule {#gpw-dftu-stress}

Hellmann–Feynman fixed-\(P\) cell stress (see **Common method**) on the same NiO
molecule as [gpw-dftu-nio](#gpw-dftu-nio), driven by `cpu::Evaluate` with
`GPWEvaluator` stress on. The check compares the analytic stress with
finite differences of converged energies (`gpw_stress_fd`) on the same method,
and the energy with CP2K. No CP2K stress values are recorded; the matching input is
[`nio_mol_pade_u_stress_num.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-stress/nio_mol_pade_u_stress_num.inp).

```cpp
// same dft as gpw-dftu-nio (Ni/O SZV, 250 Ry, n_alpha 13 / n_beta 11, plus_u)
cpu::gpw::GPWEvaluator eval(std::move(dft));
eval.set_compute_stress(true);  // analytic, fixed P
eval.method().set_stress_strain(2e-3);

cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(eval);
driver.build();
driver.run(frame);

const double e_u  = eval.last_result().e_dftu;           // [Ha]
const auto& s_ha  = eval.last_stress_ha_bohr3();         // Voigt [Ha/Bohr³]

// Finite differences of converged energies: [eV/Å³]
const auto sfd = cpu::gpw::gpw_stress_fd(
    frame, eval.method(), /*h=*/2e-3, /*axes*/ {true, true, true});
// compare s_ha[a] with sfd[a] / units::kHartreePerBohr3InEvPerAngstrom3, a = xx,yy,zz
```

### Validation

Settings: NiO molecule (**Common systems**), stress step \(h=2\times 10^{-3}\),
`set_compute_stress(true)`.

| Quantity | Value | Tol | Notes |
| -------- | -----------: | --------- | ----- |
| \(E_{\mathrm{CP2K}}\) [Ha] | **−184.92466076474312** | — | [`nio_mol_pade_u.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-nio/nio_mol_pade_u.inp) |
| \|E_ATV − E_CP2K\| | **2.35×10⁻²** Ha | **5×10⁻²** Ha | single-grid vs multigrid+OT |
| e_dftu [Ha] | **0.081467** | > **1×10⁻⁴** | positive U contribution |
| max\|σ_an − σ_fd\| diag | 5.7×10⁻⁸ | **2×10⁻⁴** Ha/Bohr³ | |
| Off-diagonal | **0** | **1×10⁻⁸** | orthorhombic |
| max\|σ_diag\| | \(1.4\times 10^{-6}\) | > **1×10⁻⁸** | nonzero |
| ⟨S²⟩ | **2.0142** | — | ideal \(S(S+1)=2\) |
| Frame `kStress` units | matches Ha/Bohr³ × conversion | **1×10⁻⁹** | eV/Å³ |

ATV analytic stress components:

| Component | Value [Ha/Bohr³] |
| --------- | ---------------: |
| \(\sigma_{xx}\) | \(1.38807922\times 10^{-6}\) |
| \(\sigma_{yy}\) | \(1.38807922\times 10^{-6}\) |
| \(\sigma_{zz}\) | \(8.58821275\times 10^{-7}\) |

Bar → Ha/Bohr³ (CP2K internal table):
\(1\,\mathrm{Ha/Bohr}^3 = 2.94210107994716\times 10^{8}\,\mathrm{bar}\).

### Performance

| Run (OMP=8, Release) | \(T_{\mathrm{ATV}}\) [s] |
| -------------------- | -----------------------: |
| Energy + analytic stress | **12.0** |
| Finite differences (6 SCFs) | **24.7** |

The CP2K energy alone takes **15.79** s ([gpw-dftu-nio](#gpw-dftu-nio)).

## gpw-dftu-kpoint-forces — Multi-k analytic forces with DFT+U, H₂ toy + NiO Γ pin {#gpw-dftu-kpoint-forces}

Analytic ionic forces for multi-k collinear UKS GPW with Dudarev DFT+U. The
occupation depends on geometry through \(S_k\), so DFT+U adds an
**occupation-matrix force term** on top of the Hellmann–Feynman + Pulay
pieces:

\[
\frac{dE_U}{dR} = \sum_\sigma\sum_k w_k\,
  \mathrm{Re\,Tr}\big[M_k^\sigma\,\tfrac{dS_k}{dR}\big],
\qquad
M_k^\sigma = \tfrac12\big(\hat V^\sigma P_k^\sigma
  + P_k^\sigma \hat V^\sigma\big),
\]

folded as \(W_k \leftarrow W_k - M_k\) into the Pulay \(W\!\cdot\!dS_k\)
contraction on both the real Γ and complex multi-k paths
(`subtract_dftu_pulay[_k]` in `internal/dft_plus_u.h`), mirroring CP2K's own
`matrix_w` correction for its geometry-dependent Mulliken-charges +U
(`src/dft_plus_u.F`). The multi-k H₂ toy is checked against finite differences
of the energy, and a periodic Γ NiO d-shell system against a CP2K 2026.1
`ENERGY_FORCE` run.

```cpp
GpwDft m{{Kind{molrs::Element::H,
               GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
               GthPotential(molrs::Element::H, "GTH-PADE-q1")}}, 100.0, cpu::xc::XCType::PADE};
m.set_spin(2, 0);  // high-spin UKS
m.set_convergence(1e-8);
m.set_mixing(0.35);
m.set_max_iter(120);
m.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});  // MP 1×1×2, TR-folded
m.set_plus_u({{molrs::Element::H, /*l=*/0, /*u_minus_j_ev=*/2.0}});

m.build(frame);
m.calc_forces(frame);                                   // kAtom_fx/fy/fz [eV/Å]
```

U−J = 2 eV deliberately: at 4 eV this DZV s-shell toy sits in the
strong-overlap regime (CP2K itself warns "unphysical Mulliken charges") and the
SCF at displaced geometries can land on another solution, so finite differences
mean nothing. Also at 2 eV, check that every displaced SCF converged. The
assembly is in `internal/gpw_forces.h`.

### Validation

**System A — multi-k finite differences.** H₂ toy (**Common systems**), H
L=0 U−J = 2 eV:

| # | Quantity | Measured | Tol |
| ---- | -------- | -------: | --- |
| A1 | E(k-UKS+U 1×1×2, 100 Ry) | −0.611533698544 Ha (e_dftu −0.10209345) | — |
| A2 | max\|F_an − F_fd\| (full-6N central differences of the energy, h=1e-3) | **6.4×10⁻⁶ Ha/Bohr** | 5×10⁻⁵ |
| A3 | \|ΣF\| / Newton-3 on the bond axis | 1.1×10⁻¹⁴ | 1×10⁻⁶ |
| A4 | max\|F(U) − F(U=0)\| (U-term activation) | 5.4×10⁻² Ha/Bohr | ≥ 1×10⁻⁴ |
| A5 | max\|F_kΓ − F_Γ\| (explicit k=Γ against real Γ) | 2.8×10⁻⁸ Ha/Bohr | 5×10⁻⁶ |

Without the occupation-matrix term, A2 reads ~1.6 Ha/Bohr (wrong sign).

**System B — CP2K `ENERGY_FORCE`.** Periodic Γ NiO stretched molecule
(10 Å cubic PBC box, R = 1.8 Å), SZV-GTH-PADE(-q18) / GTH-PADE-q18/q6, PADE
LSD, Nα=13 / Nβ=11, PLUS_U Mulliken Ni d U−J = 6 eV. CP2K output (OT
FULL_SINGLE_INVERSE, multigrid 250 Ry / REL 40 / NGRIDS 4, wall 12.84 s;
[`nio_pbc_gamma_ot_force.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-kpoint-forces/nio_pbc_gamma_ot_force.inp)):

```text
  *** SCF run converged in    14 steps ***
  DFT+U energy:                                                 0.04952309241684
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]           -184.929424563910374
 FORCES|      1  3.17871282E-07 -1.91561775E-06 -8.35837089E-03   8.35837111E-03
 FORCES|      2 -3.55176272E-08  2.19071254E-06 -7.27092413E-03   7.27092447E-03
```

| Check | Value | Tol |
| ----- | ----: | --- |
| \|E_ATV − E_CP2K\| | 1.18×10⁻² Ha | 5×10⁻² (single grid vs multigrid+OT) |
| transverse F ≈ 0 (axial molecule) | ~1×10⁻⁸ Ha/Bohr | 5×10⁻⁴ |
| ΔF_z(Ni−O) vs CP2K | ATV +8.9×10⁻² vs CP2K −1.09×10⁻³ | none: the projectors differ |
| \|F_an − F_fd\| on the d shell at Γ, SCF tol 1e-8, h=2×10⁻³ | **3.7×10⁻⁴ Ha/Bohr** | — |

The multi-k CP2K run ([`nio_pbc_kpoint_force.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-kpoint-forces/nio_pbc_kpoint_force.inp), MP 1×1×2,
diagonalization + Broyden, MAX_SCF up to 600) oscillates and does not converge,
and CP2K has no OT with k-points. The multi-k forces are therefore checked by A2
and A5, with the Γ d-shell run as the external comparison.

### Performance

Release, OMP=8.

| System | \(T_{\mathrm{CP2K}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | Caveat |
| ---- | ------------------------: | ----------------------: | ----: | ------ |
| NiO Γ +U single point + analytic forces (B) | 12.84 | ≈ 13 | **≈ 1.0** | ATV single grid 250 Ry vs CP2K multigrid+OT |

### Limitations

- **Projector model differs from CP2K** on the +U force contribution, so only the
  energies are compared.
- The multi-k check uses the H₂ toy; the d-shell check is Γ only.

## gpw-dftu-kpoint-stress — Multi-k DFT+U analytic cell stress, H₂ toy {#gpw-dftu-kpoint-stress}

Monkhorst–Pack multi-k UKS GPW with Dudarev DFT+U and analytic
fixed-\(\{P_k^\sigma,W_k^\sigma\}\) cell stress (see **Common method**), with
BZ-averaged \(E_U[n^\sigma(\{P_k^\sigma\},\{S_k\})]\) at the strained overlaps.
It joins multi-k DFT+U energy ([gpw-dftu-kpoints](#gpw-dftu-kpoints)), Γ DFT+U
stress ([gpw-dftu-stress](#gpw-dftu-stress)) and multi-k UKS stress
([gpw-kpoint-uks-stress](gpw-uks.md#gpw-kpoint-uks-stress)). The checks are
finite differences and the Γ limit; the CP2K run gives no usable reference on
this toy (unphysical Mulliken charges, no SCF convergence).

```cpp
// H2 toy (Common systems): DZV-GTH-PADE / GTH-PADE-q1, 100 Ry
const Kind H{molrs::Element::H,
             GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
             GthPotential(molrs::Element::H, "GTH-PADE-q1")};
GpwDft m{{H}, 100.0, cpu::xc::XCType::PADE};
m.set_spin(2, 0);
m.set_max_iter(120);
m.set_convergence(1e-7);
m.set_mixing(0.35);
m.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});  // MP 1×1×2 (TR → nk=1)
m.set_plus_u({{molrs::Element::H, /*l=*/0, /*u_minus_j_ev=*/4.0}});

m.build(frame);
const GpwResult& er = m.calc_energy(frame);   // er.energy_ha, er.e_dftu [Ha], er.C_occ_k / C_occ_k_beta

m.set_stress_strain(2e-3);
const auto san = m.calc_stress(frame);                  // analytic [eV/Å³]
const auto sfd = gpw_stress_fd(frame, m, 2e-3);    // finite differences [eV/Å³]
```

### Validation

Settings: H₂ toy (**Common systems**), H \(L=0\), \(U-J=4.0\) eV, SCF
`tol=1e-7`, stress step \(h=2\times 10^{-3}\).

| # | Quantity | Measured | Tol |
| ---- | -------- | -------------: | --- |
| A1 | \(E_U\) (`e_dftu`) | **−0.28698** Ha (negative: fillings outside \([0,1]\)) | \(\lvert E_U\rvert>10^{-8}\) |
| A2 | \(\max\lvert\sigma_{\mathrm{an}}-\sigma_{\mathrm{fd}}\rvert\) diag | **3.7×10⁻⁸** Ha/Bohr³ | **1×10⁻⁴** Ha/Bohr³ |
| A3 | off-diagonal | 0 | **1×10⁻⁸** |
| A4 | \(\max\lvert\sigma_{\mathrm{diag}}\rvert\) | 5.25×10⁻⁴ | \(>10^{-8}\) |
| A5 | \(E_{\mathrm{tot}}\) [Ha] (k-UKS+U 1×1×2, 100 Ry) | **−0.733970396** | **1×10⁻³** Ha |
| A6 | \(\lvert E(U)-E(0)\rvert\) [Ha] | **2.06×10⁻¹** | \(\ge 10^{-4}\) |
| A7 | \(\max\lvert\sigma_{k\Gamma}-\sigma_\Gamma\rvert\) | **3.3×10⁻⁹** | **5×10⁻⁴** |

A7 shows that the multi-k stress matches the Γ stress. The components are
σ_xx = 5.2485×10⁻⁴, σ_yy = −6.8670×10⁻⁵ and σ_zz = −6.8528×10⁻⁵ Ha/Bohr³.

**CP2K run (not a reference value).** CP2K **2026.1**, on an **8 Bohr** cell with
`STRESS_TENSOR NUMERICAL`
([`h2_uks_dftu_kpoint_stress.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-dftu-kpoint-stress/h2_uks_dftu_kpoint_stress.inp)), reports unphysical Mulliken charges, a large
negative DFT+U (\(\sim-175\) Ha), and the SCF fails within `MAX_SCF=100`:

```text
  DFT+U energy: ~ −175 Ha (unphysical)
  Total energy: ~ −174 Ha
  *** SCF run NOT converged ***
```

### Performance

The SCF, the analytic stress and the finite differences together take **~2.4** s
(OMP=8).

### Limitations

- **Toy H₂, not solid chemistry:** multi-function H \(s\) shell + large \(U\)
  gives negative \(E_U\).
- Stress only here; multi-k +U forces are
  [gpw-dftu-kpoint-forces](#gpw-dftu-kpoint-forces).

## gpw-dftu-kpoints — Multi-k DFT+U SCF energy, H₂ toy {#gpw-dftu-kpoints}


Dudarev DFT+U on multi-k collinear UKS GPW (`set_k_points`, `set_spin`,
`set_plus_u`; method API `build(frame)` + `calc_energy(frame)`), between Γ-only PLUS_U
([gpw-dftu-nio](#gpw-dftu-nio)) and multi-k UKS without U
([gpw-kpoints-uks](gpw-uks.md#gpw-kpoints-uks)). The k-summed occupations and
the same \(V^\sigma\) on **every** \(H_k^\sigma\) are in **Common method**
(`apply_dft_plus_u_k`; SCF wire-up `solve_kpoints` in
`src/cpu/gpw/internal/kpoint_scf.cpp`).

```cpp
// High-spin H2 toy, DZV-GTH-PADE, periodic
const double L = 8.0 * units::kBohrInAngstrom;   // 8 Bohr [Å]
const double d = 0.7 * units::kBohrInAngstrom;   // ±0.7 Bohr [Å]
GpwDft m{{cpu::gpw::Kind{
    molrs::Element::H,
    cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
    cpu::gpw::GthPotential(molrs::Element::H, "GTH-PADE-q1")}}, 120.0, cpu::xc::XCType::PADE};
m.set_spin(2, 0);
m.set_max_iter(120);
m.set_convergence(1e-7);
m.set_mixing(0.35);
m.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});  // MP 2×2×2
m.set_plus_u({{molrs::Element::H, /*l=*/0, /*u_minus_j_ev=*/4.0}});
m.build(frame);
const GpwResult r = m.calc_energy(frame);   // r.energy_ha, r.e_dftu [Ha], r.n_kpts; frame kEnergy [eV]
```

### Validation

Setup: H₂ high-spin, H at \((0.5L\pm 0.7,\,0.5L,\,0.5L)\) Bohr, cell **8 × 8 × 8 Bohr**
(`PERIODIC XYZ`), DZV-GTH-PADE / GTH-PADE-q1, PADE LSD, H \(L=0\),
\(U-J=4.0\) eV; cutoff **100 Ry** (A1) / **120 Ry** (A2–A3); MP **2×2×2** with
time reversal → **4** k (A2–A3); `max_iter` 100–120.

| # | Quantity | Measured | Tol | Notes |
| ---- | -------- | -------: | --- | ----- |
| A1 | \|E(k=Γ complex+U) − E(real Γ-UKS+U)\| | \(9\times 10^{-8}\) Ha | **1×10⁻⁶ Ha** | explicit `KPointList{{{0,0,0}}, {1.0}}` |
| A1 | \|e_dftu(kΓ) − e_dftu(Γ)\| | \(7\times 10^{-6}\) Ha | **1×10⁻⁴ Ha** | first order in the SCF error |
| A2 | \|E(U=4 eV) − E(U=0)\| on MP 2×2×2 | **2.73×10⁻¹** Ha | **≥ 1×10⁻⁴ Ha** | |
| A3 | \(E_{\mathrm{tot}}\) (MP+TR+U, 120 Ry) | **−1.012460412** Ha | **1×10⁻³ Ha** | |
| A3 | \(n_{\mathrm{kpts}}\) after TR fold | **4** | exact | MP 2×2×2 |
| A3 | \(E(U=0)\) | −0.739390333 Ha | — | |
| A3 | e_dftu | −0.43245 Ha | \|e\| \(>10^{-8}\) | fillings outside \([0,1]\) |

**CP2K run (not a reference value),** same H₂ / DZV / PADE / U=4 eV /
MP 2×2×2 / 120 Ry: SCF converged in **42** steps, \(E_U =\) **−158.76078199959053** Ha (unphysical
Mulliken), \(E_{\mathrm{tot}} =\) **−157.66686993943307** Ha, wall ≈ **9.4 s**
(OMP=8).

```text
  *** SCF run converged in    42 steps ***
  DFT+U energy:                                              -158.76078199959053
  Total energy:                                              -157.66686993943307
 *** WARNING … DFT+U energy contribution is negative ***
 *** possibly due to unphysical Mulliken charges! ***
```
