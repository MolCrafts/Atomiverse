# Extended-Lagrangian BOMD (XL-BOMD)

Extended-Lagrangian Born–Oppenheimer MD propagates an auxiliary AO density
matrix alongside the nuclei and uses it, instead of the last converged density,
as the electronic starting point at every MD step. The auxiliary density is a
*dynamical variable* with almost time-reversible dynamics, so it removes the
systematic energy drift that plain guess reuse causes in long BOMD trajectories.
Two forms are available: **SCF-converged** XL-BOMD (the SCF still runs to `tol`;
only the guess changes) and **zero-SCF linearized** XL-BOMD (no SCF iterations
on warm steps; energy and forces come from Niklasson's shadow Born–Oppenheimer
functional).

XL-BOMD is a wrapper **type** around a concrete method, bound into the force
slot of `cpu::md::MD` (NVE `cpu::md::VelocityVerlet`) with `set_evaluator_ref`:

- **GPW:** `cpu::electronic::XlBomdForce{cpu::gpw::GPWEvaluator{cpu::gpw::GpwDft{…}, /*compute_forces=*/true}, k}`;
  adding the tag `cpu::electronic::XlBomdLinearized{}` as third argument selects
  the zero-SCF shadow-force path. Γ-RKS, Γ-UKS, multi-k RKS and multi-k UKS.
- **Gaussian SCF:** `cpu::electronic::XlBomdMethod<cpu::scf::{RHF,UHF,RKS,UKS,…}>{method, k}`
  (SCF-converged form only).

The examples cover Γ-RKS H₂O and Γ-UKS O₂ (GPW), multi-k RKS and UKS H₂ (GPW),
RHF/STO-3G H₂O, and zero-SCF linearized forces for Γ-RKS, Γ-UKS and multi-k.
CPU only.

Reference record: [`regressions/dynamics/xl-bomd/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/xl-bomd).

## Theory

**Dissipative XL recursion** (Niklasson, *Phys. Rev. Lett.* **100**, 123004
(2008); dissipative form Niklasson et al., *J. Chem. Phys.* **130**, 214109
(2009)):

\[
P_{n+1} = 2P_n - P_{n-1} + \kappa\,(D_n - P_n)
          + \alpha \sum_{k=0}^{K} c_k P_{n-k},
\]

with \(D_n\) the electronic density at step \(n\) (the SCF-converged density,
or the one-shot diagonalization density on the linearized path) and
\((\kappa,\alpha,c_k)\) the Table-I row for the dissipation order
\(K \in [3,9]\) (history depth \(K+1\)). Default \(K=5\):

| \(K\) | \(\kappa\) | \(\alpha\) | \(c_0\ldots c_K\) |
| ----: | ---------: | ---------: | ---------------- |
| 5 | 1.82 | 0.018 | \(\{-6,\,14,\,-8,\,-3,\,4,\,-1\}\) |

The recursion is time-reversible up to the \(O(\alpha)\) dissipation. Reusing
the last converged density is *not* time-reversible — the guess always lags the
nuclei and the one-sided error pumps energy into the trajectory. Unrestricted
methods propagate α and β independently with identical coefficients; multi-k
paths propagate one complex Hermitian \(P_k\) per sampled Bloch point (real
\((\kappa,\alpha,c)\) act element-wise, so Hermitian history stays Hermitian up
to roundoff). The first MD step seeds the history with the cold SCF density
(stationary start); later steps propagate.

**ASPC ≠ XL.** Kolafa ASPC (`cpu::electronic::ASPCPredictor`, and CP2K MD's
default `EXTRAPOLATION ASPC`) *extrapolates* a polynomial through past
densities; XL *propagates* a dynamical variable. Car–Parrinello
(`cpu::electronic::CarParrinello`) and second-generation CP
(`cpu::electronic::SecondGenCp`) are different electronic propagators again.

**Shadow / linearized functional.** When \(n = P_{\mathrm{aux}}\) is not
self-consistent, the ordinary KS energy and its Hellmann–Feynman force are
inconsistent with the nuclear dynamics. The linearized (shadow) functional

\[
\mathcal{E}(R,n)
  = \mathrm{Tr}\!\bigl(H[n]\,D\bigr)
  - \mathrm{Tr}\!\bigl(H[n]\,n\bigr)
  + E_{\mathrm{KS}}[n],
  \qquad D = q[n]
\]

recovers \(E_{\mathrm{KS}}\) exactly at the fixed point \(D = n\), and
\(\mathrm{Tr}\!\bigl(H[n]\,(D-n)\bigr)\) is the first-order residual heat when
\(D \neq n\). Forces are taken of \(\mathcal{U}(R,n)\) at fixed \(n\) (density
\(D\), KS matrix \(H[n]\)) (Niklasson & Cawkwell, *Phys. Rev. B* **86**, 174308
(2012); Niklasson, *J. Chem. Phys.* **147**, 054103 (2017)). Collinear UKS sums
the trace terms over spin; multi-k weights them by \(w_k\).

**Energy conservation.** The relative drift of the total energy is

\[
\delta = \max_t \frac{\lvert E(t)-E_0\rvert}{\max\!\big(1,\,\lvert E_0\rvert\big)},
\]

with \(E(t)=E_{\mathrm{pot}}(t)+E_{\mathrm{kin}}(t)\) [eV] and \(E_0\) after the
warm-up step (XL histories seeded). In the short runs below it should stay below
\(0.05\) for SCF-converged XL and \(0.10\) for linearized XL. Velocity
Verlet conserves \(E\) up to a bounded non-secular error when
\(\mathbf{F}\approx -\nabla E\) (Frenkel & Smit §4.3.4; Marx & Hutter BOMD).

## Public API

```cpp
// GPW (any of Γ-RKS / Γ-UKS / multi-k): the wrapper owns the evaluator
cpu::gpw::GpwDft dft{kinds, 200.0, cpu::xc::XCType::PBE};
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5};            // SCF-converged
// cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5,
//                                   cpu::electronic::XlBomdLinearized{}};  // zero-SCF shadow

cpu::md::MD sim;
sim.set_units("metal");        // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});  // ps (0.5 fs)
sim.set_evaluator_ref(eval);   // borrow: readbacks stay live after run()
sim.build();
sim.run(frame, 1);             // warm-up / cold seed
sim.run(frame, 4);             // production; frame.meta.get(kEnergy) [eV]
// eval.last_result().{iters, converged, n_kpts, P_k}; eval.method().last_s2()
```

The propagators are public primitives (`cpu/electronic/xl_bomd.h`):

```cpp
cpu::electronic::XlBomd xl(5);      // real; XlBomdCplx for one Bloch point
// D_scf: converged density of this step
xl.advance(D_scf);                  // first call seeds; later calls propagate
const auto& guess = xl.aux();       // initial density for the next step
// both throw unless 3 <= K <= 9
```

- Configure the `GpwDft` before moving it in. `set_spin` selects UKS
  (dual propagators); a non-Γ k mesh selects the complex per-k propagators.
- Force binding is `set_evaluator_ref(eval)` (borrow) or
  `set_evaluator(std::move(eval))` (own); `on(md::Phase::force).add_ref(...)`
  remains available when a specific order is needed.
- **Mutual exclusion** (`std::invalid_argument`): XL × OT, XL × CPMD, XL ×
  second-gen CP, and on the SCF methods XL × `set_predictor(...)` (ASPC). The
  linearized path always computes forces and refuses the finite-difference
  stress.
- Fixed cell (NVE): GPW rejects box changes after `build()`.
- With `set_units("metal")` the Frame has eV, Å, Å/ps and eV/Å. The cutoff is in
  Ry.

Sources: `xl_bomd.h` + `src/cpu/electronic/xl_bomd.cpp` (propagators),
`xl_bomd_force.h` (`XlBomdForce`, `XlBomdLinearized`), `aimd_method.h`
(`XlBomdMethod`), `gpw_evaluator.h` + `src/cpu/gpw/gpw_evaluator.cpp`
(GPW XL advance, `guess_P_k`, warm shadow paths),
`src/cpu/gpw/internal/gpw_forces.cpp` (`internal::gpw_forces_at_density`,
`gpw_forces_from_scf`), `src/cpu/gpw/internal/kpoint_scf.cpp`
(`solve_kpoints`).

## GPW electronic structure

GPW Kohn–Sham (Quickstep family; Lippert, Hutter, Parrinello, *Mol. Phys.*
**92**, 477 (1997); VandeVondele et al., *Comput. Phys. Commun.* **167**, 103
(2005)): contracted Gaussian AO basis, density collocated on a uniform grid,
FFT Poisson Hartree, grid XC, GTH analytic pseudopotentials. Isolated systems
use Martyna–Tuckerman electrostatics (`nonperiodic = true` / CP2K
`PERIODIC NONE` + `PSOLVER MT`; Martyna & Tuckerman, *J. Chem. Phys.* **110**,
2810 (1999)) with the molecule **centred** in the cell; periodic systems use the
periodic Poisson solver (`nonperiodic = false`). UKS: separate
\(\rho_\alpha,\rho_\beta\) and KS matrices, spin-resolved **PADE (LSD)** XC
(Goedecker, Teter, Hutter, *Phys. Rev. B* **54**, 1703 (1996)), dual-spin DIIS,
explicit integer fillings from `set_spin(n_alpha, n_beta)`. Multi-k:
complex Bloch matrices per \(k\), k-summed density and forces (Monkhorst & Pack,
*Phys. Rev. B* **13**, 5188 (1976)). Analytic forces write
`frame.span(kAtom_f*)` [eV/Å].

### Systems

| | H₂O (Γ-RKS) | O₂ triplet (Γ-UKS) | H₂ periodic (multi-k) |
| --- | --- | --- | --- |
| Boundary | isolated / MT, cubic \(L = 10\) Å | isolated / MT, cubic \(L = 12\) Å | periodic, cubic \(L = 12\) Bohr ≈ 6.350 Å |
| Geometry | CP2K getting-started (below) | \(R = 1.2075\) Å along \(z\), centred | \(R = 1.0\) Bohr compressed bond along \(x\), cell-centred |
| Masses [amu] | O 15.999; H 1.008 | 15.999 each | 1.008 each |
| XC | PBE | PADE (LSD) | PADE |
| Basis / PP | DZVP-MOLOPT-GTH; GTH-PBE-q6 (O), GTH-PBE-q1 (H) | DZVP-MOLOPT-GTH; GTH-PBE-q6 | DZV-GTH-PADE; GTH-PADE-q1 |
| Electrons | closed shell | \(n_\alpha=7\), \(n_\beta=5\) (12 valence e⁻, multiplicity 3) | \(n_{\mathrm{occ}}=1\) |
| \(v_0\) [Å/ps] | COM-preserving H stretch \(v_x(\mathrm{H1/H2}) = \pm 1.5\) | antisymmetric stretch \(v_z(\mathrm{O1/O2}) = \mp 0.8\) | antisymmetric stretch \(v_x = \mp 1.0\) |
| SCF | `tol = 1e-5`, `max_iter = 60`, mixing 0.3 | `tol = 1e-5`, `max_iter = 80`, mixing 0.4 | `tol = 1e-5`, `max_iter = 60`, mixing 0.3 |

All runs: DIIS diagonalization, \(K=5\), NVE (no thermostat / barostat),
\(\Delta t = 0.5\) fs, 1 warm-up + 4 production steps.

| Atom | x | y | z (Å) |
| ---- | - | - | - |
| O | 5.0000 | 5.0000 | 5.0000 |
| H1 | 5.7586 | 5.0000 | 5.5043 |
| H2 | 4.2414 | 5.0000 | 5.5043 |

| Atom | \(x\) | \(y\) | \(z\) (Å) |
| ---- | ----: | ----: | --------: |
| O1 | 6.0000 | 6.0000 | 5.39625 |
| O2 | 6.0000 | 6.0000 | 6.60375 |

## Reference values

The checks use energy conservation, not an absolute energy. CP2K's closest
analogue is `EXTRAPOLATION ASPC`, which is not XL-BOMD. The linearized multi-k
example is compared with a converged CP2K 2026.1 trajectory. These pages compare
single-point energies and forces with CP2K:
[gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma),
[gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces) and
[gpw-kpoint-uks-forces](gpw-uks.md#gpw-kpoint-uks-forces).

Build with `ATV_BUILD_MD=ON` and `ATV_BUILD_GPW=ON` (needs HF and PW) or, for the
Gaussian SCF methods, `ATV_BUILD_HF=ON`.

## Shared limitations

- **Short trajectories** (1 + 4 steps on GPW): conservation checks,
  not equilibration, thermostats, statistics or multi-ps production AIMD.
  Long-time drift — XL-BOMD's headline property — is not demonstrated here.
- **Low cutoffs** keep the runs short.
- **Not combined:** XL + OT, + CPMD / second-gen CP, + smearing, + DFT+U,
  hybrid / meta-GGA XC, GAPW; no CUDA.

## References

- A. M. N. Niklasson, *Phys. Rev. Lett.* **100**, 123004 (2008)
- A. M. N. Niklasson et al., *J. Chem. Phys.* **130**, 214109 (2009) — Table I
- A. M. N. Niklasson & M. J. Cawkwell, *Phys. Rev. B* **86**, 174308 (2012)
- A. M. N. Niklasson, *J. Chem. Phys.* **147**, 054103 (2017)
- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW
- J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005) — GPW
- S. Goedecker, M. Teter, J. Hutter, *Phys. Rev. B* **54**, 1703 (1996) — PADE LSD
- Martyna & Tuckerman, *J. Chem. Phys.* **110**, 2810 (1999) — MT Poisson
- Monkhorst & Pack, *Phys. Rev. B* **13**, 5188 (1976)
- Related: [gpw-bomd-water](dynamics-bomd.md#gpw-bomd-water) (plain BOMD),
  [gpw-bomd-kpoints](dynamics-bomd.md#gpw-bomd-kpoints),
  [cpmd-rhf-h2](dynamics-car-parrinello.md#cpmd-rhf-h2); narrative [ch09-gpw.md](../ch09-gpw.md),
  [ch10-classical-md.md](../ch10-classical-md.md)

## xl-bomd-water — SCF-converged XL-BOMD, Γ-RKS H₂O NVE (GPW) {#xl-bomd-water}

The system and settings of [gpw-bomd-water](dynamics-bomd.md#gpw-bomd-water)
(PBE / DZVP-MOLOPT-GTH / GTH-PBE / MT, 200 Ry, dt 0.5 fs, 1 + 4 steps) with XL.
The SCF still runs to `tol` each step; XL improves the guess.

```cpp
// frame: 3 atoms at the H₂O geometry above, H stretch vx = ±1.5 Å/ps
frame.box = cpu::Box::cubic(10.0);
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5};
```

The relative drift \(\delta\) should stay below 0.05, with a converged SCF in every
step.

## xl-bomd-rhf-water — XL-BOMD on Gaussian SCF, RHF/STO-3G H₂O NVE {#xl-bomd-rhf-water}

### Summary

The same propagator (`cpu::electronic::XlBomd`) for the Gaussian SCF methods: `XlBomdMethod<Method>` hands `aux()` to the SCF as the
initial guess each MD step; the SCF still runs to `tol`, so warm steps converge
in fewer iterations **and** without ASPC's corrector bias. The GPW sibling is
[xl-bomd-water](#xl-bomd-water), the Car–Parrinello sibling
[cpmd-rhf-h2](dynamics-car-parrinello.md#cpmd-rhf-h2). The linearized / zero-SCF shadow variant
is GPW-only.

### API

| Public surface | Meaning |
| --- | --- |
| `cpu::electronic::XlBomdMethod<Method>{Method method, int k = 5}` | Move a configured `RHF` / `UHF` / `RKS` / `UKS` in and engage XL auxiliary-density propagation with dissipation order \(K\) (history depth \(K+1\)). \(K \notin [3,9]\) throws `std::invalid_argument` at build |
| `int xl_advances() const` (on `wrapper.method()`) | Auxiliary propagations taken — one per **converged nested** run; 0 under plain BOMD |

The wrapper (`cpu/electronic/aimd_method.h`) owns the method. Construct the method
with its basis and set the convergence before moving it in; inspect it afterwards through
`wrapper.method()`.

#### The guess ladder

Each step takes the first available guess:

| Rank | Source | When it wins |
| --- | --- | --- |
| 1 | the caller's **explicit** `SCFInitialGuess` | whenever `calc_energy(frame, &guess)` supplies one |
| 2 | **XL** `aux()` | the method is wrapped in `XlBomdMethod` and the history is seeded |
| 3 | **ASPC** `predict()` | `set_predictor(n)` called and the polynomial is filled |
| 4 | **last-P** reuse | a previous converged density exists |

#### Exclusivity and history integrity

XL-BOMD is mutually exclusive with `set_predictor(...)` (ASPC) and with CP
(Car–Parrinello propagates the *coefficients* and runs no SCF); each pair
throws. The auxiliary density follows the MD steps:

- it advances exactly **once per converged nested run** (`xl_advances()`
  increments in lockstep with the MD steps);
- a **standalone** `calc_energy()` / `calc_forces()` is allowed but leaves the history
  untouched — a single point is somewhere else in configuration space (GPW
  behaves the same);
- an **unconverged** nested run *drops* the history rather than propagating an
  SCF residual into every later guess.

Channel convention: RHF/RKS propagate the factor-2 total density in one
channel; UHF/UKS/ROHF/ROKS propagate α and β independently; GHF propagates the
single 2n-dimensional spinor density.

### Usage

```cpp
cpu::scf::RHF rhf_base{cpu::scf::BasisSet::STO3G};   // or UHF / RKS / UKS
rhf_base.set_convergence(1e-6); // Ha, |dE| SCF exit
cpu::electronic::XlBomdMethod<cpu::scf::RHF> rhf{std::move(rhf_base), /*k=*/5};

cpu::md::MD sim;
sim.set_units("metal");                 // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{0.00025});  // ps (0.25 fs) — see below
sim.set_evaluator_ref(rhf);             // borrow: diagnostics stay readable
sim.build();
sim.run(frame, 20);                     // frame.meta.get(kEnergy) [eV]
rhf.method().xl_advances();             // == 20: one advance per converged step
```

Step 1 is a cold seed (nothing has been propagated yet); every later step is a
normal SCF that starts from `aux()`.

#### Choosing the timestep

The auxiliary density is a harmonic oscillator whose Verlet coupling
\(\kappa = \omega^2\Delta t^2\) is **fixed by the Table-I row**, so raising
\(\Delta t\) does not "cost accuracy" gradually — it moves the auxiliary
oscillator toward the nuclear frequency and the guess stops tracking. Measured
on H₂O/STO-3G (guess error = one-shot energy minus the converged energy at the
same geometry [Ha]; full table in the reference record above):

| Δt (fs) | steps per O–H period | err(XL) / err(last-P reuse) |
| --- | --- | --- |
| 0.25 | ≈ 36 | **128–507× better** |
| 0.5 | ≈ 18 | 3.9–7.9× better (one sampled step: 8× *worse*) |
| 1.0 | ≈ 9 | **0.4–1.8× — mostly worse than plain reuse** |

Rule of thumb: XL-BOMD wants Δt well under the fastest vibrational period —
here ≈ 0.25 fs with hydrogens moving. The GPW examples use 0.5 fs to keep the
runs short.

The *iteration count* is a coarser meter than the guess error, because the SCF
exits on \(|\Delta E| < \)`tol`: once a guess is "good enough" the counter
saturates. Warm-step mean over steps 9–20 at Δt = 0.25 fs, `tol` = 1e-6 Ha:

| Guess owner | mean SCF iterations |
| --- | --- |
| XL-BOMD (K = 5) | **3.00** |
| plain BOMD (last-P reuse) | 4.50 |
| ASPC(3) | 3.00 |
| cold start (fresh method each geometry) | 6.00 |

The relative energy drift over the 20 steps is 1.8e-6.

### Limitations

- Linearized / zero-SCF shadow XL-BOMD needs the shadow-energy force assembly
  and is GPW-only ([xl-bomd-linearized-forces](#xl-bomd-linearized-forces)).
- No multi-k XL on the AO methods, no CUDA.

## xl-bomd-uks — SCF-converged XL-BOMD, Γ-UKS O₂ triplet NVE (GPW) {#xl-bomd-uks}

### Summary

Open-shell Γ-UKS GPW forces with independent auxiliary densities \(P^\alpha\)
and \(P^\beta\), propagated with the same Table-I recursion
and used as SCF initial spin
densities each step — the dual-spin counterpart of the closed-shell
[xl-bomd-water](#xl-bomd-water). Löwdin \(\langle S^2\rangle\) is computed after
each SCF (ideal high-spin \(S(S+1)=2\)).

```cpp
constexpr double L = 12.0;     // Å, O₂ centred at z = L/2 ∓ R/2
frame.span(kAtom_vz)[0] = -0.8;   // antisymmetric stretch [Å/ps]
frame.span(kAtom_vz)[1] = 0.8;
frame.box = cpu::Box::cubic(L);
cpu::gpw::GpwDft dft{{O}, 200.0, cpu::xc::XCType::PADE};
dft.set_max_iter(80);
dft.set_convergence(1e-5);
dft.set_mixing(0.4);
dft.set_nonperiodic(true);
dft.set_spin(7, 5);  // multiplicity 3, 12 valence e⁻
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5};
// after warm-up: E0 = kEnergy + kKinetic [eV]; s2 = eval.method().last_s2()
```

### Expected result

The relative drift \(\delta\) should stay below 0.05 and \(\langle S^2\rangle\) close
to 2. The potential energy is below −100 eV and the O–O distance stays between
0.9 and 1.6 Å.

### Limitations

- 200 Ry / `tol=1e-5` are not production AIMD settings.
- Γ-UKS diagonalization only here; multi-k UKS is
  [xl-bomd-uks-kpoints](#xl-bomd-uks-kpoints), zero-SCF is
  [xl-bomd-linearized-uks](#xl-bomd-linearized-uks).

## xl-bomd-kpoints — SCF-converged multi-k XL-BOMD, periodic H₂ NVE (GPW) {#xl-bomd-kpoints}

### Summary

Multi-k closed-shell RKS GPW forces: one complex auxiliary density \(P_k\) per
sampled Bloch point via `cpu::electronic::XlBomdCplx`, fed as the vector of
guesses into the multi-k SCF (SCF still to `tol`). System: the periodic H₂ of
[gpw-kpoint-forces](gpw-rks.md#gpw-kpoint-forces) at 100 Ry, \(1\times1\times2\)
unreduced mesh (`time_reversal = false` → \(n_k=2\)).

```cpp
constexpr double bohr2ang = 0.52917720859;
constexpr double L_bohr = 12.0;      // R = 1.0 Bohr along x, cell-centred
frame.span(kAtom_vx)[0] = -1.0;      // Å/ps antisymmetric stretch
frame.span(kAtom_vx)[1] =  1.0;
frame.box = cpu::Box::cubic(L_bohr * bohr2ang);
cpu::gpw::GpwDft dft{{H}, 100.0, cpu::xc::XCType::PADE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});  // two sampled k (unreduced)
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5};
// after warm-up: eval.last_result().n_kpts, .P_k, .converged
```

### Expected result

The relative drift \(\delta\) should stay below 0.05, with a converged SCF in every
step. The potential energy is below −5 eV and the H–H distance stays between 0.4
and 1.5 Å.

### Limitations

- Diagonalization/DIIS only, no OT.
- The 100 Ry cutoff is low, to keep the run short.

## xl-bomd-linearized-forces — Zero-SCF linearized XL-BOMD, Γ-RKS H₂O NVE (GPW shadow BO) {#xl-bomd-linearized-forces}

### Summary

Nuclear forces of the shadow Born–Oppenheimer potential with **no iterative
SCF** on warm MD steps, on the system of [xl-bomd-water](#xl-bomd-water) (only
the `XlBomdLinearized{}` tag differs). Warm steps report
`last_result().iterations == 0`.

### Method

| Stage | Action |
| ----- | ------ |
| 0. Cold seed | Full Γ-RKS SCF seeds the history |
| 1. Fixed-\(n\) KS | No SCF iterations at \(n = P_{\mathrm{aux}}\) → \(H[n]\), \(E_{\mathrm{KS}}[n]\) |
| 2. One diag | Generalized Fock diagonalization → \(D = q[n]\), \(C_{\mathrm{occ}}\) |
| 3. Shadow \(E\) | \(\mathcal{E} = \mathrm{Tr}(H D) - \mathrm{Tr}(H n) + E_{\mathrm{KS}}[n]\) → `kEnergy` [eV] |
| 4. Forces | Analytic at \((D, C_{\mathrm{occ}}, H[n])\) → eV/Å |
| 5. XL advance | \(D\) enters the recursion (Table-I \(K=5\)); `last_result().iterations = 0`, `converged = true` |

The cold seed needs a full SCF. A warm step costs one \(H\) build and one
diagonalization.

```cpp
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
// The third argument is a tag type, not a bool: it selects the zero-SCF
// shadow-BO force path (and turns forces on) at construction.
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5,
                                  cpu::electronic::XlBomdLinearized{}};
// sim.run(frame, 1): cold seed, iterations > 0; then 2 chunks × 2 production steps
```

### Expected result

The relative drift \(\delta\) should stay below 0.10. The potential energy is below
−100 eV and both O–H distances stay below 1.8 Å.

## xl-bomd-linearized-kpoints — Zero-SCF linearized XL-BOMD on the k path, periodic H₂ NVE {#xl-bomd-linearized-kpoints}

### Summary

Zero-SCF linearized XL-BOMD on Monkhorst–Pack meshes, RKS and collinear UKS,
with complex Bloch densities: the `XlBomdLinearized` tag on a `GPWEvaluator`
whose `GpwDft` samples more than Γ; one `cpu::electronic::XlBomdCplx` per sampled
(k, σ). The cold seed runs one full multi-k SCF; warm steps do one KS build at
fixed \(\{n_k\}\) (`max_iter = 0`), one generalized diagonalization per (k, σ)
→ \(D_k^\sigma = q[n]\), and the k-weighted shadow energy

\[
\mathcal{E}(R, \{n_k\})
  = \sum_k w_k \sum_\sigma \mathrm{Re}\,\mathrm{Tr}\!\left[
    H_k^\sigma[n]\,\bigl(D_k^\sigma - n_k^\sigma\bigr)\right]
  + E_{\mathrm{KS}}[n],
\]

with k-summed analytic forces at the \((D_k, \varepsilon_k,
C_k^{\mathrm{occ}})\) payload — since the \(C_k\) are exact eigenvectors of
\(H_k[n]\), the Γ off-BO energy-weighted density
\(W = C (C^\dagger H C) C^\dagger\) reduces to the standard
\(\sum_i f \varepsilon_i C C^\dagger\) the k assembly builds. Then each
\(D_k^\sigma\) enters the recursion with Table-I \(K = 5\).

The per-step shadow \(E_{\mathrm{pot}}\) is
compared with a converged CP2K k-point BOMD trajectory of the same system. The
shadow potential follows the BO surface to \(O((D-n)^2)\).

### Method

| Stage | Action |
| ----- | ------ |
| 0. Cold seed | Full multi-k SCF seeds the history of each (k, σ) |
| 1. Fixed-\(n\) KS | No SCF iterations at \(n_k^\sigma\) → \(H_k^\sigma[n]\), \(S_k\), \(E_{\mathrm{KS}}[n]\) |
| 2. Diagonalizations | One per (k, σ) → \(D_k^\sigma\), \(\varepsilon_k^\sigma\) (occ 2 RKS / 1 per spin) |
| 3. Shadow \(E\) | k-weighted formula above → `kEnergy` [eV] |
| 4. Forces | Analytic at \((D_k, \varepsilon_k, C_k^{\mathrm{occ}})\) → eV/Å |
| 5. XL advance | One per (k, σ); `last_result().iterations = 0`, `converged = true` |

System: the periodic H₂ of [xl-bomd-kpoints](#xl-bomd-kpoints) at the
[gpw-bomd-kpoints](dynamics-bomd.md#gpw-bomd-kpoints) settings — CUTOFF
300 Ry, MP 1×1×2 unreduced (2 k, CP2K `FULL_GRID`), cold-seed `tol = 1e-7`,
v₀ = ∓1.0 Å/ps, cold seed + 4 production steps. Three runs: **A** SCF-converged
XL (RKS), **B** linearized RKS, **C** linearized UKS with
\(n_\alpha = n_\beta = 1\). Metallic smearing throws on the linearized path.

```cpp
cpu::gpw::GpwDft dft{{H}, 300.0, cpu::xc::XCType::PADE};
dft.set_max_iter(60);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});  // two sampled k (CP2K FULL_GRID)
// dft.set_spin(1, 1);                // collinear UKS leg (dual P_k^σ)
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5,
                                  cpu::electronic::XlBomdLinearized{}};
```

### Validation and performance

Potential energy per step [Ha]; the reference is the converged-SCF NVE run of
**CP2K 2026.1**:

| Step | CP2K 2026.1 | A (SCF-XL) | B (linearized) | C (UKS lin.) |
| ---- | ----------- | ---------- | -------------- | ------------ |
| 0 | −1.074050184 | −1.074456793 | −1.074456793 | −1.074456793 |
| 1 | −1.097682104 | −1.097482136 | −1.097521796 | −1.097521784 |
| 2 | −1.125544577 | −1.125333978 | −1.125443925 | −1.125443902 |
| 3 | −1.130531455 | −1.130595564 | −1.130587128 | −1.130587132 |
| 4 | −1.121507812 | −1.121740443 | −1.121722124 | −1.121722125 |

| Comparison | Largest difference |
| ---------- | ------------------ |
| B vs CP2K | 4.066e-4 Ha (at step 0) |
| B vs A | 1.099e-4 Ha |
| C vs B | 2.31e-8 Ha |

The relative drift is 4.056e-3 for B and C, 4.253e-3 for A and 4.4e-3 for CP2K.
The cold seed takes 8 (A, B) or 7 (C) SCF iterations.

On one rank with 8 threads, run B takes 1.96 s and the 4-step CP2K run 1.49 s.

## xl-bomd-linearized-uks — Zero-SCF linearized XL-BOMD on Γ-UKS, O₂ triplet NVE {#xl-bomd-linearized-uks}

### Summary

Zero-SCF linearized XL-BOMD on collinear spin-polarized Γ GPW: the system of
[xl-bomd-uks](#xl-bomd-uks) with only the `XlBomdLinearized{}` tag added (dual
α/β `cpu::electronic::XlBomd` propagators). The cold seed runs a full dual-spin
UKS SCF (~23 iterations) that seeds **both** auxiliary densities
\(n^\sigma = P^\sigma_{\mathrm{aux}}\); warm steps build \(H^\sigma[n]\) at fixed
auxiliary densities, one generalized diagonalization **per
spin** \(D^\sigma = q^\sigma[n]\) (occupancy 1), and the dual-spin shadow energy

\[
\mathcal{E}(R, n^\alpha, n^\beta)
  = \sum_{\sigma}\Bigl[\mathrm{Tr}\!\bigl(H^\sigma[n]\,D^\sigma\bigr)
  - \mathrm{Tr}\!\bigl(H^\sigma[n]\,n^\sigma\bigr)\Bigr]
  + E_{\mathrm{KS}}[n^\alpha, n^\beta],
\]

with analytic forces at the same fixed densities. Then each \(D^\sigma\) enters
its recursion.

| Stage | Action |
| ----- | ------ |
| 0. Cold seed | Full dual-spin UKS SCF seeds both histories |
| 1. Fixed-\(n\) KS | No SCF iterations at \(n^\sigma\) → \(H^\sigma[n]\), \(E_{\mathrm{KS}}[n^\alpha,n^\beta]\) |
| 2. Two diagonalizations | One generalized diagonalization per spin → \(D^\sigma = q^\sigma[n]\), \(C^\sigma_{\mathrm{occ}}\) |
| 3. Shadow \(E\) | \(\mathcal{E}\) per the dual-spin formula → `kEnergy` [eV] |
| 4. Forces | Analytic at \((D^\sigma, C^\sigma, H^\sigma)\) → eV/Å |
| 5. ⟨S²⟩ | Löwdin at the shadow densities (Szabo & Ostlund §2.5) |
| 6. XL advance | One per spin; `last_result().iterations = 0`, `converged = true` |

```cpp
cpu::gpw::GpwDft dft{{O}, 200.0, cpu::xc::XCType::PADE};
dft.set_max_iter(80);
dft.set_convergence(1e-5);
dft.set_mixing(0.4);
dft.set_nonperiodic(true);
dft.set_spin(7, 5);  // multiplicity 3, 12 valence e⁻
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5,
                                  cpu::electronic::XlBomdLinearized{}};
// s2 = eval.method().last_s2()  — Löwdin at the shadow densities
```

### Result

The relative drift \(\delta\) is **1.8e-07**. \(\langle S^2\rangle\) is 2.0047 at the
seed and at the end, and the final O–O distance is 1.220 Å. The five steps take
40 s with 8 threads.

## xl-bomd-uks-kpoints — SCF-converged multi-k UKS XL-BOMD, periodic H₂ NVE {#xl-bomd-uks-kpoints}

### Summary

Dual-spin multi-k XL: independent complex auxiliary densities \(P_k^\alpha\)
and \(P_k^\beta\) per sampled \(k\) (one `XlBomdCplx` per \((k,\sigma)\)), used
as the multi-k UKS SCF initial densities each ionic step (SCF still to `tol`).
Multi-k UKS solves \(H_k^\sigma\) per sampled \(k\); complex Bloch densities are
Hermitian and real \((\kappa,\alpha,c)\) act element-wise on
`linalg::CplxMatrix`. System: the periodic H₂ of
[xl-bomd-kpoints](#xl-bomd-kpoints) (100 Ry, an unfolded 1×1×2 mesh, \(n_k = 2\), PADE (LSD)). Multi-k UKS force math:
[gpw-kpoint-uks-forces](gpw-uks.md#gpw-kpoint-uks-forces) /
[gpw-kpoints-uks](gpw-uks.md#gpw-kpoints-uks).

**Why closed-shell fillings on the UKS path?** High-spin H₂ (\(N_\alpha=2\),
\(N_\beta=0\)) is unbound at this level. The example uses \(N_\alpha = N_\beta = 1\) on the collinear UKS path:
both spin channels are non-empty and the molecule stays bound.

```cpp
cpu::gpw::GpwDft dft{{H}, 100.0, cpu::xc::XCType::PADE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_spin(1, 1);  // closed-shell fillings on UKS path
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});  // n_k = 2
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::XlBomdForce eval{std::move(gpw), /*k=*/5};
```

### Expected result

The relative drift \(\delta\) should stay below 0.05, with a converged SCF in every
step. The potential energy is below −5 eV and the H–H distance stays between 0.4
and 1.5 Å.

### Limitations

- Closed-shell UKS fillings only.
- The multi-k UKS \(\langle S^2\rangle\) is the integer seed formula, not the
  full Löwdin diagnostic used on Γ UKS.
