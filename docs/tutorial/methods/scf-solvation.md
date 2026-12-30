# Polarizable continuum solvation (PCM)

A polarizable continuum model embeds the molecule in a cavity inside a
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
