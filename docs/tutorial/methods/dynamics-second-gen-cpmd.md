# Second-generation Car–Parrinello MD

Second-generation Car–Parrinello MD (SGCP; Kühne, Krack, Mohamed & Parrinello,
*Phys. Rev. Lett.* **98**, 066401 (2007), doi:10.1103/PhysRevLett.98.066401)
keeps the nuclei on ordinary NVE velocity Verlet while the electrons use a
**Kolafa ASPC density predictor** plus a **partial SCF corrector** each MD
step. Production steps do not run a full Born–Oppenheimer SCF: once the ASPC
history is warm, the SCF is capped at the wrapper's `corrector_max_iter` (≪ the
method's `max_iter`). There is **no** fictitious electronic mass and **no**
electronic kinetic energy \(T_e\).

The public type is the wrapper
`cpu::electronic::SecondGenCp{cpu::gpw::GPWEvaluator{GpwDft{…},
/*compute_forces=*/true}, aspc_k, corrector_max_iter}`
(`cpu/electronic/second_gen_cp.h`) bound to `cpu::md::MD` + NVE
`cpu::md::VelocityVerlet` with `set_evaluator_ref` (borrow, so `last_result()`
stays readable) or `set_evaluator(std::move(eval))`. The
ASPC order \(K\) and corrector budget are constructor arguments (defaults
\(K=3\), budget 5; the constructor throws for \(K < 0\) or a budget \(< 1\)),
and the wrapper always computes forces. The corrector is the method's
diagonalization/DIIS SCF, or Orbital Transformation (OT) with
`GpwDft::set_orbital_transformation(true)`. The examples cover closed-shell Γ RKS (H₂O) and Γ-UKS (O₂ triplet) with both correctors, and
multi-k (periodic H₂); all CPU, GPW only.

Reference record: [`regressions/dynamics/second-gen-cpmd/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/second-gen-cpmd).

## Theory and common setup

### Method map

| Method | Electronics each MD step | Public type |
| ------ | ------------------------ | ----------- |
| BOMD ([gpw-bomd-water](dynamics-bomd.md#gpw-bomd-water)) | full SCF to `tol` / `max_iter` | `GpwDft` mounted at the force phase |
| XL-BOMD ([xl-bomd-water](dynamics-xl-bomd.md#xl-bomd-water)) | full SCF; Niklasson auxiliary density as guess | `cpu::electronic::XlBomdForce{gpw, k}` |
| Classical CPMD ([cpmd-water](dynamics-car-parrinello.md#cpmd-water)) | fixed-density KS + electronic VV/RATTLE on \(C\); \(T_e\) | `cpu::electronic::CarParrinello{gpw, mu_au}` |
| **SGCP (this page)** | ASPC predict + **budgeted** SCF corrector | `cpu::electronic::SecondGenCp{gpw, aspc_k, corrector_max_iter}` |

| Example | Spin | Sampling | Corrector |
| ------- | ---- | -------- | --------- |
| `second-gen-cpmd-water` | RKS | Γ | diag/DIIS partial SCF |
| `second-gen-cpmd-uks` | UKS | Γ | diag/DIIS partial SCF (dual ASPC) |
| `second-gen-cpmd-ot` | RKS | Γ | **OT** partial SCF |
| `second-gen-cpmd-uks-ot` | UKS | Γ | **OT** partial SCF |
| `second-gen-cpmd-kpoints` | RKS | multi-k | diag partial SCF (ASPC on \(P_k\)) |
| `second-gen-cpmd-ot-kpoints` | RKS | multi-k | **OT** partial SCF |
| `second-gen-cpmd-ot-uks-kpoints` | UKS | multi-k | **OT** partial SCF |

Static siblings: [ot-minimizer-water](gpw-orbital-transformation.md#ot-minimizer-water)
(full OT SCF), [gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma) (O₂ energy /
⟨S²⟩), [cpmd-uks](dynamics-car-parrinello.md#cpmd-uks) (classical CP, not
SGCP), [xl-bomd-uks](dynamics-xl-bomd.md#xl-bomd-uks) (Niklasson XL + full
SCF).

### ASPC predictor and corrector

Kolafa ASPC (*J. Comput. Chem.* **25**, 335 (2004), doi:10.1002/jcc.10385)
of order \(K\) stores \(K+2\) previous densities and extrapolates the next
ionic step with Kolafa's weights,

\[
P_{n+1}^{\mathrm{pred}} = \sum_{j=1}^{K+2} B_j\, D_{n+1-j},\qquad
B_j = (-1)^{j+1}\, j\, \frac{\binom{2K+4}{K+2-j}}{\binom{2K+2}{K+1}}
\]

(\(K=1\): \(B = (5/2, -2, 1/2)\)). These are not Lagrange weights: they are
exact only for a linear trend, which is what makes the predictor-corrector
pair stable.

Until the history is full, `predict()` returns false and the method runs a
full SCF (seed phase; \(K+2\) seed steps). After warm-up, each production force
step:

1. ASPC → initial density guess
2. SCF (or OT) with iteration cap `corrector_max_iter`
3. Kolafa corrector blend of SCF and predicted \(P\)
4. Record the density in the ASPC history
5. Analytic forces at the post-corrector density → `frame.span(kAtom_f*)` [eV/Å]

The primitive is public as `cpu::electronic::ASPCPredictor` (real) and
`ASPCPredictorCplx` (complex Bloch densities), in `aspc_predictor.h`. RKS uses one predictor, UKS two
(α and β), multi-k one per sampled \(k\) (and spin). The nearest CP2K setting is
`&QS EXTRAPOLATION ASPC` with a limited `MAX_SCF`.

### Conserved quantity and protocol

The conserved quantity is the ordinary nuclear NVE total (public units eV on
the Frame),

\[
E = E_{\mathrm{pot}} + E_{\mathrm{kin}} = T_{\mathrm{n}} + E_{\mathrm{KS}},
\]

not the classical CP \(E_{\mathrm{cons}} = T_n + T_e + E_{\mathrm{KS}}\). Its
relative drift is

\[
\delta = \max_t \frac{\lvert E(t)-E_0\rvert}{\max\!\big(1,\,\lvert E_0\rvert\big)},
\]

with \(E_0\) after the first ASPC-warm production step. In the short runs below
it should stay below 0.10; the partial SCF heats more than full-SCF BOMD. Once
the ASPC history is full, `last_result().iterations` stays at or below
`corrector_max_iter`.

Common protocol: ASPC \(K = 1\) (3 seed steps with full SCF), corrector budget
5, \(\Delta t = 0.5\) fs (classical CP uses ~0.1 fs), then 1 baseline step with a
full history and 2 production steps:

```cpp
cpu::gpw::GpwDft dft{kinds, 200.0, cpu::xc::XCType::PBE};
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::SecondGenCp eval{std::move(gpw), /*aspc_k=*/1,
                                  /*corrector_max_iter=*/5};
cpu::md::MD sim;
sim.set_units("metal");                                // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});  // ps (0.5 fs)
sim.set_evaluator_ref(eval);
sim.build();
sim.run(frame, 3);   // seed: full SCF fills ASPC history (K+2 = 3)
sim.run(frame, 1);   // first ASPC-warm step → baseline E0; eval.last_result().iterations <= 5
sim.run(frame, 2);   // production drift window
// E = frame.meta.get(kEnergy) + frame.meta.get(kKinetic)  [eV]
```

Build with `ATV_BUILD_MD=ON` and `ATV_BUILD_GPW=ON` (needs HF and PW).

### Exclusions and guards

- One AIMD wrapper per evaluator: SGCP cannot be combined with
  `CarParrinello` or `XlBomdForce`.
- Propagating modes cannot score reversible MC trials.
- Not covered: electronic / nuclear thermostat, NVT/NPT, cell dynamics,
  metallic smearing or DFT+U under the SGCP corrector, hybrid / meta-GGA XC,
  MPI multi-rank AIMD scaling, CUDA.
- Fixed cell NVE: GPW rejects box changes after `build()`.

### Reference values

The checks use energy conservation and the corrector budget, not a CP2K
trajectory. CP2K's OT is Γ-only, so it has no counterpart of the multi-k OT
examples. [gpw-forces-water](gpw-rks.md#gpw-forces-water) compares the forces of
one geometry with CP2K 2026.1.

### References

- T. D. Kühne, M. Krack, F. R. Mohamed, M. Parrinello, *Phys. Rev. Lett.*
  **98**, 066401 (2007), doi:10.1103/PhysRevLett.98.066401 — second-generation CP
- J. Kolafa, *J. Comput. Chem.* **25**, 335 (2004), doi:10.1002/jcc.10385 — ASPC
- J. VandeVondele, J. Hutter, *J. Chem. Phys.* **118**, 4365 (2003),
  doi:10.1063/1.1543154 — OT
- T. D. Kühne et al., *J. Chem. Phys.* **152**, 194103 (2020) §VII C,
  doi:10.1063/5.0007045 — CP2K / OT formulation followed in-tree
- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW
- J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005) — Quickstep GPW
- S. Goedecker, M. Teter, J. Hutter, *Phys. Rev. B* **54**, 1703 (1996) — PADE
- G. J. Martyna, M. E. Tuckerman, *J. Chem. Phys.* **110**, 2810 (1999) — MT
- Car & Parrinello, *PRL* **55**, 2471 (1985) — classical CPMD (contrast)
- Frenkel & Smit §4.3.4; Marx & Hutter, *Ab Initio Molecular Dynamics* — NVE
  envelope

## second-gen-cpmd-water — SGCP, H₂O NVE (diagonalization corrector) {#second-gen-cpmd-water}

Closed-shell RKS Γ-point GPW with the diagonalization/DIIS corrector.

| Quantity | Value |
| -------- | ----- |
| Species | H₂O (O + 2 H), isolated / MT, CP2K getting-started geometry |
| Masses | O 15.999 amu; H 1.008 amu |
| Cell | cubic \(L = 10\) Å; `nonperiodic = true` (Martyna–Tuckerman) |
| XC / basis / PP | PBE / DZVP-MOLOPT-GTH / GTH-PBE-q6 (O), GTH-PBE-q1 (H) |
| CUTOFF | 200 Ry |
| SCF | `tol = 1e-5`, `max_iter = 60` (seed), mixing 0.3 |
| ASPC \(K\) / corrector | **1** (needs \(K+2=3\) seed densities) / `corrector_max_iter = 5` |
| \(\Delta t\) | 0.5 fs |
| Initial velocity | COM-preserving H stretch \(v_x(\mathrm{H1})=+1.5\), \(v_x(\mathrm{H2})=-1.5\) Å/ps |
| Steps | 3 seed (full SCF) + 1 baseline + 2 production |

| Atom | \(x\) | \(y\) | \(z\) (Å) |
| ---- | ----: | ----: | --------: |
| O | 5.0000 | 5.0000 | 5.0000 |
| H1 | 5.7586 | 5.0000 | 5.5043 |
| H2 | 4.2414 | 5.0000 | 5.5043 |

```cpp
frame.box = cpu::Box::cubic(10.0);
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::SecondGenCp eval{std::move(gpw), /*aspc_k=*/1,
                                  /*corrector_max_iter=*/5};
```

The potential energy is below −100 eV and both O–H distances stay below 1.8 Å.

### Limitations

- Short run only.
- \(K=1\) gives a fast seed; the default is \(K=3\) with corrector budget 5.

## second-gen-cpmd-uks — SGCP on Γ-UKS, O₂ triplet NVE {#second-gen-cpmd-uks}

Open-shell Γ-UKS GPW with **dual Kolafa ASPC** predictors on independent spin
densities \(P^\alpha, P^\beta\) (two `ASPCPredictor` instances), then a partial
SCF corrector with dual DIIS diagonalization (not OT): seed \(K+2\) full-SCF
steps, predict \(P^\sigma_{n+1}\) per spin, run at most `corrector_max_iter`
SCF iterations, record \(P^\sigma\), evaluate forces at that state. Triplet O₂ with GTH-q6 → 12 valence e⁻;
\(n_\alpha=7\), \(n_\beta=5\); spin-resolved PADE LSD on the GPW grid.
\(\langle S^2\rangle\) is the Löwdin single-determinant value (ideal \(S=1\):
\(S(S+1)=2\)), read from `eval.method().last_s2()`.

```cpp
// O₂ triplet, R = 1.2075 Å, centered in a 12 Å cubic MT cell
frame.span(kAtom_vz)[0] = -0.8; // Å/ps antisymmetric stretch
frame.span(kAtom_vz)[1] =  0.8;
frame.box = cpu::Box::cubic(12.0);
cpu::gpw::GpwDft dft{{O}, 200.0, cpu::xc::XCType::PADE};
dft.set_max_iter(80);
dft.set_convergence(1e-5);
dft.set_mixing(0.4);
dft.set_nonperiodic(true);
dft.set_spin(7, 5);
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::SecondGenCp eval{std::move(gpw), /*aspc_k=*/1,
                                  /*corrector_max_iter=*/5};
```

System: O₂ (mass 15.999 amu), \(R=1.2075\) Å, \(L=12\) Å cubic,
MT / `nonperiodic`, PADE LSD, DZVP-MOLOPT-GTH / GTH-PBE-q6, 200 Ry, `tol=1e-5`,
seed `max_iter=80`, ASPC \(K=1\), corrector 5, `dt=0.5` fs, 3 seed + 1 baseline
+ 2 production steps.

The potential energy is below −100 eV and the O–O distance stays between 0.9 and
1.6 Å. [gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma) compares the static
energy of this molecule with CP2K.

## second-gen-cpmd-ot — SGCP with OT corrector, H₂O NVE {#second-gen-cpmd-ot}

The closed-shell Γ-point path where the corrector is **Orbital Transformation**
(OT on) rather than diagonalization/DIIS: ASPC predicts \(P\), the OT
manifold is warm-started from that density (natural-orbital seed), OT runs for at most `corrector_max_iter` steps, and
analytic nuclear forces are taken at the post-corrector state. Not classical
CPMD (no \(\mu\,\ddot C\), no \(T_e\), no electronic RATTLE); not DIIS SGCP
(`second-gen-cpmd-water`, OT off).

### OT corrector (closed-shell)

OT (VandeVondele & Hutter 2003) optimizes occupied coefficients on
\(C^\top S C = I\) without a dense generalized eigensolve each outer step.
Parameterization for reference \(C_0\) and \(S\)-tangent \(x\):

\[
C(x) = C_0\,\cos U + x\,U^{-1}\sin U,\qquad
U = (x^\top S x)^{1/2}.
\]

Closed-shell band-energy gradient consistent with \(P = 2\,C C^\top\):

\[
g = (I - S C_0 C_0^\top)\,(4 H C_0).
\]

Forces use the orbitals and \(H_{\mathrm{KS}}\) of the OT solver. Seed steps run OT
with the full SCF budget. `CarParrinello` and `XlBomdForce` refuse OT.

### Setup

| Item | Value |
| ---- | ----- |
| System | Isolated H₂O, charge 0, closed shell |
| Geometry [Å] | O (5, 5, 5); H (5.7586, 5, 5.5043); H (4.2414, 5, 5.5043) |
| Cell | 10 Å cubic, `PERIODIC NONE`, Martyna–Tuckerman |
| Basis / PP / XC | DZVP-MOLOPT-GTH; GTH-PBE-q6 (O), GTH-PBE-q1 (H); PBE |
| Cutoff / SCF | **200 Ry** / `tol = 1e-5`, `max_iter = 60`, mixing 0.3, OT on |
| dt / ASPC \(K\) | **0.5 fs** / **1** |
| Corrector | OT, `corrector_max_iter = 5` |
| Seed / production | 3 full-OT steps (\(K+2\)) / 1 baseline + 2 production steps |

The potential energy is below −100 eV and both O–H distances stay below 1.8 Å.
[ot-minimizer-water](gpw-orbital-transformation.md#ot-minimizer-water) compares a
single OT calculation with CP2K.

### Limitations

- Short run only.
- Dense OT preconditioner cost (see `ot-minimizer-water`); not sparse OT.

## second-gen-cpmd-uks-ot — SGCP + OT corrector on Γ-UKS, O₂ triplet NVE {#second-gen-cpmd-uks-ot}

Open-shell Γ-UKS with OT as the partial-SCF corrector. Each warm force step:

1. **Dual Kolafa ASPC** predictors on independent spin densities
   \(P^\alpha\), \(P^\beta\);
2. purification of the predicted densities to **spin-resolved natural
   orbitals** that seed the OT manifolds;
3. a **capped OT** corrector (`corrector_max_iter` = 5, not full BOMD);
4. analytic nuclear forces at the post-corrector density.

The histories for \(P^\alpha\) and \(P^\beta\) are independent.

### Setup

| Item | Value |
| ---- | ----- |
| System | Isolated O₂, charge 0, UKS triplet |
| Geometry [Å] | \(R = 1.2075\); O at \(z = L/2 \pm R/2\), \(x=y=L/2\), \(L=12\) |
| Masses | 15.999 amu each |
| Cell | 12 Å cubic, `PERIODIC NONE`, Martyna–Tuckerman |
| Spin | \(n_\alpha=7\), \(n_\beta=5\) (GTH-q6, 12 valence e⁻) |
| Basis / PP / XC | DZVP-MOLOPT-GTH; GTH-PBE-q6; PADE (LSD) |
| Cutoff | **200 Ry** |
| SCF seed | `max_iter=80`, `tol=1e-5`, mixing 0.4, **OT** |
| SGCP | ASPC \(K=1\); `corrector_max_iter=5` once warm |
| \(\Delta t\) / initial velocity | 0.5 fs / antisymmetric stretch \(v_z = \pm 0.8\) Å/ps |
| Steps | 3 seed + 1 baseline + 2 production |

```cpp
cpu::gpw::GpwDft dft{{O}, 200.0, cpu::xc::XCType::PADE};
dft.set_max_iter(80);
dft.set_convergence(1e-5);
dft.set_mixing(0.4);
dft.set_nonperiodic(true);
dft.set_spin(7, 5);  // multiplicity 3, 12 valence e⁻
dft.set_orbital_transformation(true);  // OT partial-SCF corrector
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::SecondGenCp eval{std::move(gpw), /*aspc_k=*/1,
                                  /*corrector_max_iter=*/5};
// … 3 seed steps, then 1 + 2 steps
const double s2 = eval.method().last_s2();
const int iters = eval.last_result().iterations;
```

\(\langle S^2\rangle\) stays close to 2, the potential energy is below −100 eV and
the O–O distance stays between 0.9 and 1.6 Å. Static OT calculations for UKS are
on [ot-uks-kpoints](gpw-orbital-transformation.md#ot-uks-kpoints) and
[ot-uks-dftu](gpw-orbital-transformation.md#ot-uks-dftu).

## second-gen-cpmd-kpoints — Multi-k SGCP, H₂ NVE (ASPC on \(P_k\)) {#second-gen-cpmd-kpoints}

Multi-k closed-shell RKS GPW over a `GpwDft` with a non-Γ k mesh: per sampled
\(k\), one `cpu::electronic::ASPCPredictorCplx` extrapolates the complex Bloch
density; a partial diagonalization SCF refines it; analytic multi-k forces are
taken at the post-corrector density (multi-k force math:
[gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces)).

### ASPC on complex Bloch densities

The same real Kolafa weights \(B_j\) act **element-wise** on Hermitian
\(P_k \in \mathbb{C}^{n_{\mathrm{ao}}\times n_{\mathrm{ao}}}\):

\[
P_k^{\mathrm{pred}}
  = \sum_{j=1}^{K+2} B_j\, P_k^{(n+1-j)},
\]

requiring \(K+2\) history densities (\(K=1\) → 3 seed SCF steps). After a
partial SCF at the new geometry yields \(P_k^{\mathrm{scf}}\), the Kolafa
corrector blend

\[
P_k^{\mathrm{corr}}
  = \frac{K+2}{2K+3}\, P_k^{\mathrm{scf}}
  + \frac{K+1}{2K+3}\, P_k^{\mathrm{pred}}
\]

is recorded for the next step (`ASPCPredictor` / `ASPCPredictorCplx::correct`):

```cpp
cpu::electronic::ASPCPredictorCplx aspc(/*order K=*/1);
// after cold multi-k SCF: aspc.record(P_k);
// when history_size() >= K+2:
//   aspc.predict(P_pred);  // partial SCF → P_scf
//   aspc.correct(P_scf, P_pred, P_corr);
//   aspc.record(P_corr);
```

### System

| Quantity | Value |
| -------- | ----- |
| Species | H₂ (2 × H), periodic, masses 1.008 amu |
| Geometry | \(R = 1.0\) Bohr compressed bond along \(x\), cell-centred |
| Cell | cubic \(L = 12\) Bohr ≈ 6.350 Å (`bohr2ang = 0.52917720859`); periodic XYZ |
| Spin / XC | closed-shell RKS, \(n_{\mathrm{occ}}=1\); PADE (LDA) |
| Basis / PP | DZV-GTH-PADE / GTH-PADE-q1 |
| CUTOFF | 100 Ry |
| k-mesh | an unfolded 1×1×2 mesh → \(n_k=2\) |
| ASPC \(K\) / corrector | 1 / `corrector_max_iter = 5` after ASPC warm |
| Cold SCF | `tol = 1e-5`, `max_iter = 60`, mixing 0.3, DIIS diagonalization |
| \(\Delta t\) / \(v_0\) | 0.5 fs / antisymmetric stretch \(v_x = -1.0, +1.0\) Å/ps |
| Steps | 3 seed + 1 baseline + 2 production |

```cpp
cpu::gpw::GpwDft dft{{H}, 100.0, cpu::xc::XCType::PADE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});  // n_k = 2
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::SecondGenCp eval{std::move(gpw), /*aspc_k=*/1,
                                  /*corrector_max_iter=*/5};
```

The potential energy is below −5 eV and the H–H distance stays between 0.4 and
1.5 Å.

### Limitations

- The cutoff and basis are small to keep the run short.
- Not covered: SGCP + smearing, SGCP + DFT+U + \(k\), hybrid XC SGCP.

## second-gen-cpmd-ot-kpoints — Multi-k SGCP with OT corrector, H₂ NVE {#second-gen-cpmd-ot-kpoints}

Multi-k closed-shell RKS with OT as the partial-SCF corrector. Per sampled
\(k\), `ASPCPredictorCplx` extrapolates \(P_k\); the predicted \(P_k\) is
**purified to natural orbitals** (eigenvectors of \(X_k^\dagger P_k X_k\),
largest occupations, Löwdin-orthonormalized against \(S_k\)) which **seed the
per-k OT manifold**. A partial OT corrector (`corrector_max_iter` ≪
full BOMD) refines the state; analytic multi-k forces are taken at the
post-corrector density.

```cpp
cpu::gpw::GpwDft dft{{H_kind}, 100.0, cpu::xc::XCType::PADE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});  // 1×1×2 Monkhorst–Pack
dft.set_orbital_transformation(true);  // OT partial-SCF corrector
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::SecondGenCp eval{std::move(gpw), /*aspc_k=*/1,
                                  /*corrector_max_iter=*/5};
```

### Checks

- With the full SCF budget, multi-k OT and multi-k diagonalization (`tol = 1e-7`)
  give the same energy at the initial H₂ geometry:
  \(|\Delta E| = 3.0\times10^{-12}\) Ha.
- The worst relative drift is \(5.1\times10^{-4}\).

## second-gen-cpmd-ot-uks-kpoints — Multi-k UKS SGCP with OT corrector, H₂ NVE {#second-gen-cpmd-ot-uks-kpoints}

Multi-k collinear UKS with OT as the partial-SCF corrector. Per sampled \(k\)
and spin \(\sigma\), `ASPCPredictorCplx` extrapolates the complex Bloch spin
density \(P_k^\sigma\); each predicted \(P_k^\sigma\) is purified to natural
orbitals (eigenvectors of \(X_k^\dagger P_k^\sigma X_k\), largest occupations,
Löwdin-orthonormalized against \(S_k\)) which seed the per-(k, σ) OT manifold.

```cpp
cpu::gpw::GpwDft dft{{H_kind}, 100.0, cpu::xc::XCType::PADE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_spin(1, 1);  // collinear UKS path
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});
dft.set_orbital_transformation(true);  // dual-spin per-k OT corrector
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::SecondGenCp eval{std::move(gpw), /*aspc_k=*/1,
                                  /*corrector_max_iter=*/5};
```

### Checks

- With the full SCF budget, multi-k UKS OT and multi-k UKS diagonalization give
  the same energy at the initial H₂ geometry:
  \(|\Delta E| \approx 3.6\times10^{-11}\) Ha. Multi-k UKS reports
  \(\langle S^2\rangle\) from the integer formula \(s_z(s_z+1)+N_\beta\) (= 1 for
  this filling).
- The relative drift should stay below 0.10.

### Limitations

- The example uses singlet fillings (\(n_\alpha = n_\beta = 1\)).
  [ot-uks-kpoints](gpw-orbital-transformation.md#ot-uks-kpoints) covers static
  open-shell k-point OT.
- Integer occupations only.
