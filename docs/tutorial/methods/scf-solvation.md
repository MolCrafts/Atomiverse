# Polarizable continuum solvation (PCM)

An equilibrium polarizable continuum model embeds the molecule in a cavity inside a
dielectric; apparent surface charges \(q_k\) on the cavity tesserae respond
to the solute potential \(V_k\) and add the electrostatic free energy
\(\Delta G_{\mathrm{el}} = \tfrac12 \sum_k q_k V_k\) (stabilizing ⇒
negative) to the SCF. The public wrapper is
`cpu::scf::WithSolvent<Method>{std::move(mf), SolventModel, eps}` around a
concrete mean-field method (here `cpu::scf::RHF`), with
`set_radii_scale` for the cavity; `calc_energy(frame)` performs the
solvated SCF, `e_solvent()` returns \(\Delta G_{\mathrm{el}}\) [Ha], `mf()`
exposes the wrapped method, and `calc_forces(frame)` returns the forces of the
total free energy (`cpu::scf::GradientResult`). In Python, `scf.CPCM` has the
same `calc_energy(frame)` and `calc_forces(frame)`.

For [Kohn–Sham energies in Python](../molecular-environment.md#continuum-solvation),
use `atv.scf.RKSCPCM("6-31G*", "PBE")` for closed shells or
`atv.scf.UKSCPCM("6-31G*", 5, 4, "PBE", charge=1)` for the water cation.
At each iteration the field responds to the doubly occupied density
or the sum of both spin densities. The Kohn–Sham energy includes
\(\Delta G_{\mathrm{el}}\) once. Read that term in Hartree with `e_solvent()`
after `calc_energy(frame)` converges. The relaxed solvent and vacuum totals
also differ by the electronic relaxation energy.

The sections below cover vertical C-PCM energies, equilibrium IEF-PCM energies and equilibrium C-PCM forces.

Record of the comparison with the reference program: [`regressions/scf/solvation/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/solvation).

## Common setup

- System: H₂O, O (0, 0, 0.1173), H (0, ±0.7572, −0.4692) Å; RHF / 6-31G*
  (`Pople631Gs`, Cartesian d shells).
- Solvent: dielectric **ε = 78.4**, cavity modified Bondi × 1.2
  (`set_radii_scale(1.2)`), Lebedev 302 points per sphere. Only the
  electrostatic term is included (no cavitation / dispersion / repulsion).
- Surface: a tessera that enters another sphere loses its area and charge
  through the smooth switching function of Lange and Herbert
  ([doi:10.1063/1.3511297](https://doi.org/10.1063/1.3511297)), for C-PCM, COSMO and
  IEF-PCM alike, so the energy is smooth in the nuclear coordinates. PySCF uses
  the same surface. Nuclei and electrons interact with normalized Gaussian
  charges on the surface.
- Oracle: PySCF **2.14.0** `solvent.PCM`.

## Vertical nonequilibrium C-PCM {#vertical-cpcm}

For a vertical transition use `target.set_nonequilibrium(reference, eps_optical)`
after the equilibrium reference has converged. Then call `target.calc_energy(frame)`
at unchanged nuclear positions. The [water example](../molecular-environment.md#vertical-c-pcm-energies)
uses closed-shell molecular RHF and two charge states. The reference and
target must have identical static dielectric and cavity settings. The target
can use its own basis. Forces are unavailable for this fixed solvent state.

Let \(V_i=V_{\rm nuc}+B:P_i\) be the solute potential at the surface
points, with negative unit-charge attraction matrices \(B\). Define
\(R(\varepsilon)=-(1-1/\varepsilon)S^{-1}\) for the switched Coulomb
matrix \(S\). Write \(R_s\) for the static response and \(R_o\) for
the optical response. With \(1\leq\varepsilon_o\leq\varepsilon_s\), freeze

\[
q_s=(R_s-R_o)V_0,\qquad W_s=-\tfrac12 V_0^Tq_s .
\]

Charging the slow polarization from zero to its reference value costs
\(W_s\) because the restoring potential grows linearly. In the target
only \(q_f=R_oV_1\) responds to the density. The solvent contribution
returned by `e_solvent()` in Hartree is

\[
G_{\rm el}=\tfrac12 V_1^T q_f + V_1^T q_s + W_s
 = \tfrac12 V_1^T R_s V_1
 - \tfrac12 (V_1-V_0)^T(R_s-R_o)(V_1-V_0).
\]

The last term is a nonnegative penalty. It vanishes at equal potentials or
equal dielectrics. At unit optical dielectric the frozen field and work remain.
The density derivative adds \(B^T(q_f+q_s)\) to the Fock matrix. Subtracting
its half trace from the RHF energy before adding \(G_{\rm el}\) counts the
solvent once. For \(M\) surface points both states share one \(O(M^3)\)
Cholesky factorization, with \(O(M^2)\) work per surface solve.

For the water geometry above with STO-3G, charge 0 to +2 and optical
dielectric 1.78, the static-plus-penalty expression gives a total of
−73.872869970738 Hartree and a solvent term of −0.259023420121 Hartree.
The independent calculation used PySCF 2.15.1 RHF, the switched surface
and Gaussian surface charges, with energy and residual thresholds of \(10^{-11}\).
Each energy is checked to \(10^{-9}\) Hartree. The fixed angular grid
introduces orientation error in numerical derivatives.

## ief-pcm-h2o — IEF-PCM, H₂O / 6-31G* {#ief-pcm-h2o}

Integral-equation formalism PCM (Cancès–Mennucci–Tomasi).

### Theory

IEF-PCM solves a more complete boundary-integral problem than conductor-like
PCM (finite dielectric). The observable `e_solv` ≡ `e_solvent()` ≡
\(\Delta G_{\mathrm{el}}\).

### Practice

```cpp
cpu::scf::RHF sol_mf{cpu::scf::BasisSet::Pople631Gs};
sol_mf.set_convergence(1e-10);
cpu::scf::WithSolvent<cpu::scf::RHF> sol{
    std::move(sol_mf), cpu::scf::SolventModel::IEFPCM, /*eps=*/78.4};
sol.set_radii_scale(1.2);
sol.calc_energy(frame);
double e_solv = sol.e_solvent();   // ΔG_el [Ha]
```

### Results

#### Accuracy vs PySCF 2.14.0 (`method='IEF-PCM'`)

| Quantity | Pin (Ha) | Tol |
| -------- | -------: | --- |
| \(\Delta G_{\mathrm{el}}\) | **−0.01265803490853** | **1e-8** |
| \(E_{\mathrm{gas}}\) | −76.010504988256 | diagnostic |
| \(E_{\mathrm{IEF}}\) total | −76.022025167150 | **1e-8** |

#### Speed

| PySCF calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r=T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) |
| ---- | ---------------------: | -------------------: | ----: |
| vacuum `rhf` | 0.66 s | 6.01 s | **9.08** |

The PySCF time omits the solvent work, so the ratio does not compare two
solvent solvers.

## pcm-grad-h2o — C-PCM free-energy forces, H₂O / 6-31G* {#pcm-grad-h2o}

Nuclear gradient of the **C-PCM solvation free energy**
\(G = E_{\mathrm{HF}}[P] + \Delta G_{\mathrm{el}}[P,R]\).

### Theory

Forces require consistent derivatives of both the vacuum HF pieces and the
solvent contribution. The HF terms are analytic. The derivative of
\(\Delta G_{\mathrm{el}}\) at fixed density is a central difference of the cavity,
its switching functions and the surface potentials. The check is the
**finite difference of \(G\)** itself.

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs};
rhf.set_convergence(1e-12);
cpu::scf::WithSolvent<cpu::scf::RHF> sol{
    std::move(rhf), cpu::scf::SolventModel::CPCM, /*eps=*/78.4};
sol.set_radii_scale(1.2);
const cpu::scf::GradientResult res = sol.calc_forces(frame);   // [eV/Å]
```

### Results

#### Accuracy

| Check | Criterion |
| ----- | --------- |
| Forces vs FD of \(G\) | \(\le 2\times10^{-5}\) eV/Å |

#### Speed

| PySCF calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r=T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) |
| ---- | ---------------------: | -------------------: | ----: |
| vacuum `rhf` | 0.67 s | 42.4 s | **62.9** |

The ATV time covers the solvated SCF, its forces and the finite differences of
\(G\); the PySCF time is one vacuum RHF energy.
