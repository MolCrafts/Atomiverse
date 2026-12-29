# Born–Oppenheimer molecular dynamics

Born–Oppenheimer MD (BOMD) integrates the nuclei with a fixed-step symplectic
velocity Verlet and re-solves the electronic problem self-consistently on every
ionic step. There is no fictitious electronic dynamics (Car–Parrinello) and no
extended-Lagrangian or ASPC propagator (see
[XL-BOMD](dynamics-xl-bomd.md#xl-bomd-water) and
[Car–Parrinello](dynamics-car-parrinello.md#cpmd-water) for those).

The workflow is composed, not a dedicated driver: the MD preset
`cpu::md::MD` with an NVE `cpu::md::VelocityVerlet{dt}` integrator, and the
concrete electronic method mounted directly at the force phase with
`sim.on(md::Phase::force).add(std::move(method))` — `cpu::gpw::GpwDft` for GPW
(Quickstep-class Gaussian-and-plane-waves), `cpu::pw::PW` for plane-wave DFT.
The mounted method computes analytic ionic forces because the force phase
requests them, and writes `kEnergy` [eV] and `kAtom_f*` [eV/Å] to the Frame.
Parameters are constructor arguments or `set_*` calls of the method.
`cpu::scf::RHF` and the other Gaussian SCF methods mount in the same way. Select
the `metal` unit style: Å, ps, eV and Å/ps.

Reference record, which also covers H₂ RHF/STO-3G and Ar₂ RHF + D3(BJ): [`regressions/dynamics/bomd/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/bomd).

## Common setup

Build with `ATV_BUILD_MD=ON` and `ATV_BUILD_GPW=ON` (needs HF and PW) or
`ATV_BUILD_PW=ON`.

### Nuclear dynamics (NVE)

\[
\mathbf{v}\!\left(t+\tfrac{\Delta t}{2}\right)
  = \mathbf{v}(t) + \tfrac{\Delta t}{2}\,\mathbf{a}(t),\quad
\mathbf{r}(t+\Delta t)
  = \mathbf{r}(t) + \Delta t\,\mathbf{v}\!\left(t+\tfrac{\Delta t}{2}\right),
\]

\[
\mathbf{a}(t+\Delta t)
  = \mathbf{F}\!\big(\mathbf{r}(t+\Delta t)\big)/m,\quad
\mathbf{v}(t+\Delta t)
  = \mathbf{v}\!\left(t+\tfrac{\Delta t}{2}\right)
  + \tfrac{\Delta t}{2}\,\mathbf{a}(t+\Delta t).
\]

Total energy \(E(t)=E_{\mathrm{pot}}(t)+E_{\mathrm{kin}}(t)\) is conserved up
to bounded, non-secular error when \(\mathbf{F}\approx -\nabla E\) and the
integrator is symplectic (Frenkel & Smit §4.3.4; Allen & Tildesley §3.2;
Marx & Hutter, *Ab Initio Molecular Dynamics*, BOMD chapter).

### Energy conservation

The relative drift of the total energy measures the quality of a trajectory:

\[
\delta = \max_t \frac{\lvert E(t)-E_0\rvert}{\max\!\big(1,\,\lvert E_0\rvert\big)}
  ,
\]

with \(E_0 =\) `frame.meta.get(kEnergy) + frame.meta.get(kKinetic)` [eV] taken
after one warm-up step (`sim.run(frame, 1)`, which populates PE/KE/forces);
production then runs in chunks and \(\delta\) is evaluated after each chunk.
The short runs below should stay below \(\delta = 0.05\).

### Shared limitations

- Short trajectories only — not equilibration, thermostats or statistics.
- Fixed cell NVE: no barostat; the methods reject box changes after `build()`.
  Stress write (only when the plan consumes stress) and multi-rank GPW/PW MD
  are out of scope.

### References

- Frenkel & Smit, *Understanding Molecular Simulation*, 2nd ed., §4.3.4
- Allen & Tildesley, *Computer Simulation of Liquids*, 2nd ed., §3.2
- Marx & Hutter, *Ab Initio Molecular Dynamics* (CUP) — BOMD chapter
- VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005) — GPW
  Quickstep
- Narrative: [ch08-plane-wave.md](../ch08-plane-wave.md),
  [ch09-gpw.md](../ch09-gpw.md), [ch10-classical-md.md](../ch10-classical-md.md)

## gpw-bomd-water — GPW BOMD, H₂O NVE energy drift {#gpw-bomd-water}

### Method

BOMD with GPW forces on every step: `cpu::gpw::GpwDft` mounted at
`md::Phase::force`. GPW Kohn–Sham (VandeVondele et al. 2005): density matrix
in contracted Gaussians (DZVP-MOLOPT-GTH); Hartree / XC / local short-range GTH
PP on a uniform real-space grid; Martyna–Tuckerman isolated Poisson
(`nonperiodic = true`). Forces are analytic
(Hellmann–Feynman + Pulay + grid/core) written to `frame.span(kAtom_f*)`
[eV/Å]. The SCF may warm-start from the previous step's MO coefficients when
available. Closed-shell Γ RKS only.

The system is isolated H₂O at the CP2K getting-started geometry.
[`gpw-forces-water`](gpw-rks.md#gpw-forces-water) compares its forces with
**CP2K 2026.1** (max |ΔF| ≈ 3.4×10⁻⁴ Ha/Bohr at 400 Ry).
[`xl-bomd-water`](dynamics-xl-bomd.md#xl-bomd-water) uses the same system.

### System

| Quantity | Value |
| -------- | ----- |
| Species | H₂O (O + 2 H), isolated / MT |
| Masses | O 15.999 amu; H 1.008 amu |
| Cell | cubic \(L = 10\) Å; `PERIODIC NONE` / `nonperiodic = true` |
| XC / basis / PP | PBE / DZVP-MOLOPT-GTH / GTH-PBE-q6 (O), GTH-PBE-q1 (H) |
| CUTOFF | **200 Ry** (400 Ry in the force comparison) |
| SCF | `tol = 1e-5`, `max_iter = 60`, mixing 0.3 |
| \(\Delta t\) | 0.5 fs |
| Initial velocity | COM-preserving H stretch \(v_x(\mathrm{H1})=+1.5\), \(v_x(\mathrm{H2})=-1.5\) Å/ps |
| Steps | 1 warm-up + 4 production (2 chunks) |

| Atom | \(x\) | \(y\) | \(z\) (Å) |
| ---- | ----: | ----: | --------: |
| O | 5.0000 | 5.0000 | 5.0000 |
| H1 | 5.7586 | 5.0000 | 5.5043 |
| H2 | 4.2414 | 5.0000 | 5.5043 |

The cutoff is lower than in the force comparison to keep the run short.

```cpp
frame.box = cpu::Box::cubic(10.0);
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};  // kinds, cutoff [Ry], XC
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);

cpu::md::MD sim;
sim.set_units("metal");                                // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});  // ps (0.5 fs)
sim.on(md::Phase::force).add(std::move(dft));
sim.build();
sim.run(frame, 1);   // warm-up
sim.run(frame, 2);   // production chunk (×2)
```

The relative drift \(\delta\) of this run is \(\approx 1.2\times 10^{-5}\). The
potential energy is below −100 eV and both O–H distances stay below 1.8 Å. The
five steps take ≈ 35 s with 4 threads.

### Limitations

- 200 Ry / `tol=1e-5` suffice for this short run, not for production AIMD
  accuracy.
- 1 warm-up + 4 production steps.
- No UKS, k-points, hybrid or GAPW in this example.

## pw-bomd-h — Plane-wave BOMD, H atom NVE {#pw-bomd-h}

### Method

BOMD with `cpu::pw::PW` mounted directly at `md::Phase::force` as a nested
Driver node (plane-wave SCF: Poisson → XC → \(V_{\mathrm{eff}}\) → Davidson →
density mix). The PW method keeps Ry/Ha on `last_result()` only. The
pseudopotential is the analytic in-tree **GTH-PBE-q1**
(`std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")`, no external file); that entry has no
nonlocal projectors, so the Kleinman–Bylander term is zero. One valence
electron is a doublet, so the SCF is collinear spin-polarized
(`spin_polarized = true`, `multiplicity = 2`; the restricted force path rejects
an odd electron count). Forces come from the `PW::calc_forces` path — local
Hellmann–Feynman + Ewald ionic contribution [eV/Å] — reusing the converged
density, one SCF per step.

A single H at the origin of a cubic cell has \(\mathbf{F}=\mathbf{0}\) by
symmetry. A hand-set \(v_x\) supplies the kinetic energy.

### System

| Quantity | Value |
| -------- | ----- |
| Species | 1 × H (\(Z=1\)) at the origin, mass 1.008 amu |
| Cell | cubic \(L = 6\) Å |
| Pseudopotential | GTH-PBE-q1 (analytic, local only) |
| \(E_{\mathrm{cut}}\) / k-mesh | 5 Ry / Γ-only (the default) |
| SCF | `tol = 1e-4`, `max_iter = 12`, `mix_beta = 0.5` |
| \(\Delta t\) | 0.5 fs |
| Initial velocity | \(v_x = 2\) Å/ps (hand-set; `InitVelocity` COM-zeros \(N=1\)) |
| Steps | 1 warm-up + 10 production (5 chunks) |

```cpp
frame.box = cpu::Box::cubic(6.0);
cpu::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 5.0};  // PP, Ecut [Ry]; Γ only
pw.set_convergence(1e-4);
pw.set_max_iter(12);
pw.set_mixing(0.5);
pw.set_spin(true, 2);  // lone H: N↑ = 1, N↓ = 0

cpu::md::MD sim;
sim.set_units("metal");                                // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});  // ps (0.5 fs)
sim.on(md::Phase::force).add(std::move(pw));
sim.build();
sim.run(frame, 1);   // warm-up
sim.run(frame, 2);   // production chunk (×5)
```

The relative drift \(\delta\) should stay below 0.05 and the residual force
below 0.5 eV/Å.

### Limitations

- The profiler keeps at most 1024 sites and every plane-wave SCF adds some, at
  every profiling level. A long PW trajectory stops with `Profile: more than
  1024 sites`; a two-atom silicon cell does so between 215 and 250 steps.
- Local-only PP: not for production hydrogen chemistry.
- Single ion with \(\mathbf{F}\approx\mathbf{0}\): free-particle NVE with
  near-flat PE; does not stress multi-atom bonding, cell stress, or long-range
  force cancellation on a molecule.
- 5 Ry, 12 SCF iterations, `tol=1e-4`: not production AIMD accuracy.

## gpw-bomd-kpoints — Multi-k GPW BOMD, periodic H₂ NVE (DZV-GTH-PADE) {#gpw-bomd-kpoints}

### Method

Plain BOMD on a Monkhorst–Pack k-mesh: the nuclei follow NVE velocity Verlet,
and at every step the multi-k closed-shell RKS GPW problem is re-converged to
full SCF tolerance, with analytic k-summed forces driving the integrator. No
auxiliary electronic propagator is involved — contrast
[`xl-bomd-kpoints`](dynamics-xl-bomd.md#xl-bomd-kpoints) (extended-Lagrangian
density), [`cpmd-kpoints`](dynamics-car-parrinello.md#cpmd-kpoints) (fictitious
orbital dynamics) and
[`second-gen-cpmd-kpoints`](dynamics-second-gen-cpmd.md#second-gen-cpmd-kpoints).
After a converged step the complex densities \(\{P_k\}\) seed the next SCF
(as CP2K's `EXTRAPOLATION USE_PREV_P`).

At each MD step \(n\) the electronic problem is solved self-consistently on the
sampled k set \(\{k\}\):

$$ F_k[\,\{P_{k'}\}\,]\,C_k = S_k C_k \varepsilon_k, \qquad
   P = \sum_k w_k\, \mathrm{Re}\, P_k , $$

then the nuclei advance on the k-summed analytic force
\(F_I = -\sum_k w_k\, \partial E_k / \partial R_I\). Spin treatment is
restricted (RKS). The mesh is MP 1×1×2 **unreduced** (`time_reversal = false`, 2 k
points, \(w = 1/2\)), matching CP2K `FULL_GRID .TRUE.`. XC is PADE (LDA); no
dispersion, no smearing, no thermostat. Not included: time-reversal-reduced
meshes, XL/CPMD propagators, k-point stress.

```cpp
cpu::gpw::GpwDft dft{kinds, 300.0, cpu::xc::XCType::PADE};
dft.set_max_iter(200);
dft.set_mixing(0.3);
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});  // 1×1×2
dft.set_convergence(1e-7);
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);

cpu::md::MD sim;
sim.set_units("metal");                                // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});  // ps (0.5 fs)
sim.set_evaluator_ref(gpw);
sim.build();
sim.run(frame, 0);               // step-0 energy and forces
sim.run(frame, 4);               // 4 NVE steps
```

### Validation (vs CP2K)

System:
periodic H₂ (bond 1.0 Bohr, cubic 12 Bohr cell), DZV-GTH-PADE / GTH-PADE-q1 /
PADE, CUTOFF 300 Ry NGRIDS 1, MP 1×1×2 unreduced, NVE dt 0.5 fs × 4 steps, Atomiverse
`tol = 1e-7` ⇔ CP2K `EPS_SCF 1e-7`. **CP2K 2026.1** (`cp2k.psmp`) Quickstep
AIMD (`RUN_TYPE MD` + `&KPOINTS`), single rank, OMP=8.

| Quantity | Atomiverse | CP2K | Notes |
| -------- | ---------: | ---: | ----- |
| Step-0 E_pot [Ha] | −1.074456793 | −1.074050184 | Δ = 4.07e-4 |
| Step-0 \(F_x\) atom 0 [Ha/Bohr] | −0.339676 | −0.345535381 | Δ = 5.86e-3; analytic ≡ FD to 6e-6 ([gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces)) |
| E_pot steps 1–4 [Ha] | | −1.097682104, −1.125544577, −1.130531455, −1.121507812 | worst Δ = 2.33e-4 |
| NVE drift (rel.) | 4.25e-3 | 4.4e-3 | dt = 0.5 fs is deliberately aggressive for this compressed bond |
| SCF iterations | 8 | 14 cold, 8–9 warm | |

The Γ control (600 Ry) shows identical energy/force deltas (4.07e-4 /
5.85e-3), so the difference does not come from the k points; they
contribute < 1e-5.

### Performance

One single point and 4 MD steps at CUTOFF 300 with 2 k points take 2.14 s; CP2K
takes 33.4 s on the same machine (one rank, 8 threads). CP2K uses direct density
mixing, Atomiverse DIIS, both at the same SCF tolerance.

### Limitations

- The energy and force differ from CP2K by 4e-4 Ha / 6e-3 Ha/Bohr on this system.
- Warm start is \(P_k\) reuse only — no multi-step density extrapolation (no
  ASPC on the multi-k path).
- The comparison uses an unreduced mesh.

### References

- Monkhorst & Pack, *Phys. Rev. B* **13**, 5188 (1976)
- Sibling: [gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces)
