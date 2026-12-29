# Car–Parrinello molecular dynamics

Car–Parrinello molecular dynamics (CPMD; Car & Parrinello, *PRL* **55**, 2471
(1985); Marx & Hutter, *Ab Initio Molecular Dynamics*, CUP 2009, §2.4–2.5)
treats the occupied orbitals as classical fictitious degrees of freedom with
mass \(\mu\). After one cold SCF seed, production steps do **not** re-converge
the SCF: they evaluate the Kohn–Sham (or Fock) energy and matrix once at the
current density and take analytic nuclear forces at that fixed electronic
state, so the SCF iteration count is 0 on every production step. This is not
[Born–Oppenheimer MD](dynamics-bomd.md#gpw-bomd-water) (SCF every step), not
[XL-BOMD](dynamics-xl-bomd.md#xl-bomd-water) (auxiliary density + SCF), and not
[second-generation CP](dynamics-second-gen-cpmd.md#second-gen-cpmd-water) (ASPC +
partial SCF, no fictitious mass).

CP mode is a **wrapper type**, not a flag on the method. On the GPW side
`cpu::electronic::CarParrinello{cpu::gpw::GPWEvaluator{GpwDft{…},
/*compute_forces=*/true}, mu_au}` (`cpu/electronic/car_parrinello.h`), with an
optional third argument `cpu::electronic::ElectronicThermostat{ekin_target_ha,
tau_e_fs}`. On
the Gaussian SCF side `cpu::electronic::CarParrinelloMethod<Method>{method,
mu_au}` for `cpu::scf::{RHF, RKS, UHF, UKS}` (`cpu/electronic/aimd_method.h`),
with optional `ElectronicThermostat{ekin_target_ha, tau_e_fs}`. Either
wrapper is bound to `cpu::md::MD` + NVE `cpu::md::VelocityVerlet` with
`set_evaluator_ref` (a borrow, so readbacks stay live after `calc_energy()`), and
`cpu::md::CpmdConserved` publishes the conserved energy. The examples cover
closed-shell Γ GPW (H₂O), Γ-UKS GPW (O₂ triplet), multi-k RKS and UKS GPW
(periodic H₂), the electronic Nosé–Hoover thermostat, and the AO methods
(H₂ RHF, H₂O RKS, O₂ UHF); all CPU.

Reference record: [`regressions/dynamics/car-parrinello/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/car-parrinello).

## Theory and common API

### Extended Lagrangian

\[
\mathcal{L} = \sum_I \tfrac12 M_I \dot R_I^2
            + \sum_i \tfrac12 \mu \lVert \dot c_i\rVert^2
            - E_{\mathrm{KS}}[C,R]
            - \text{constraints }(C^\top S C = I).
\]

Nuclei integrate with the ordinary MD `VelocityVerlet`. Electrons share the
same \(\Delta t\) and integrate with velocity Verlet + **electronic RATTLE**
(Andersen, *J. Comput. Phys.* **52**, 24 (1983)) on the occupied MO matrix
\(C\): a position stage with Lagrange multipliers restoring \(C^\top S C = I\),
then a velocity stage killing \(\mathrm{sym}(C^\top S \dot C)\). For
closed-shell \(P = 2 C C^\top\) the S-tangent band force is

\[
\mu\,\ddot C = -(I - S C C^\top)\,(4 H C).
\]

The conserved quantity is

\[
E_{\mathrm{cons}} = T_{\mathrm{n}} + T_{\mathrm{e}} + E_{\mathrm{KS}},
\qquad T_{\mathrm{e}} = \tfrac12\mu\sum_i\lVert\dot c_i\rVert^2 ,
\]

with \(T_{\mathrm{e}}\) on `frame.meta[kEnergyElectronKinetic]` [eV] (also
`last_electronic_ke_ev()`) and \(E_{\mathrm{KS}}\) on
`frame.meta.get(kEnergy)`. With the electronic Nosé–Hoover thermostat
(Blöchl & Parrinello, *PRB* **45**, 9413 (1992)) the conserved quantity is the
extended energy \(E_{\mathrm{ext}} = E_{\mathrm{cons}} + E_{\mathrm{therm}}\)
(`kEnergyElectronThermostat`, `last_electronic_thermostat_ev()`). Public
energies are eV on the Frame; internal KS work is Hartree.

### Timestep: one clock

`cpu::md::MD::build()` passes the time step of the integrator to the wrapper, so
nuclei and electrons share one step. A CP-wrapped method without an MD
integrator throws at build.

!!! warning "Metal units"
    The CP wrappers read the step they receive as femtoseconds in every unit
    style. In `metal` units the integrator passes picoseconds, so the electrons
    move with a step 1000 times shorter than the nuclei. The reference values
    on this page are for equal steps.

```cpp
constexpr double dt = 0.0001;  // ps (0.1 fs) — nuclear and electronic step
cpu::gpw::GpwDft dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
dft.set_max_iter(60);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
// mu [a.u. electron mass] is a constructor argument of the CP wrapper.
cpu::electronic::CarParrinello eval{std::move(gpw), /*mu_au=*/2000.0};

cpu::md::MD sim;
sim.set_units("metal");                           // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{dt});  // owns dt
sim.set_evaluator_ref(eval);
sim.set_observer(cpu::md::CpmdConserved{});       // E_cons -> meta[kConserved]
sim.build();
sim.run(frame, n_steps);

const double e_cons = frame.meta.get(kConserved);  // [eV]
```

### Watching the conserved energy

`cpu::md::CpmdConserved` (`cpu/dynamics/cpmd_conserved.h`) is the single owner
of \(E_{\mathrm{cons}}\): bound at `md::Phase::end_of_step` order −90 (after
`KineticEnergy` at −100), it sums `kEnergy + kKinetic + kEnergyElectronKinetic
+ kEnergyElectronThermostat` onto `frame.meta[kConserved]` [eV], so Thermo's
`Conserved` column reports CP drift instead of a nuclear-only quantity — and it
throws (naming the missing key) rather than substituting 0 when no CPMD
evaluator ran. Do **not** combine it with another `kConserved` owner
(`NoseHooverNH`, `ParrinelloRahmanNPT`, `FixCSVR`): two
components would fight over one channel, and CPMD is an NVE-nuclei path.

Because the value lives on the frame, a drift watchdog is ordinary user code —
a `Criterion` written outside the library:

```cpp
class StopWhenDrift : public cpu::Criterion {
  public:
    explicit StopWhenDrift(double max_rel) : max_rel_(max_rel) {}
    std::string name() const override { return "stop_when_drift"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}  // no per-step work
    ATV::Verdict verdict(const cpu::LoopState& s) override {
        const double e = s.frame.meta.get(ATV::kConserved);
        if (!seeded_) { e0_ = e; seeded_ = true; return ATV::Verdict::Continue; }
        return (std::abs(e - e0_) > max_rel_ * std::abs(e0_))
                   ? ATV::Verdict::Stop : ATV::Verdict::Continue;
    }
  private:
    double max_rel_, e0_ = 0.0; bool seeded_ = false;
};

sim.add_criterion(StopWhenDrift{1e-3});  // halt past 0.1 % relative drift
```

Take the baseline on the first poll, not at construction: the cold SCF seed has
\(T_e = 0\), so a baseline there would count the electronic turn-on as drift. The
seed runs in the force initialization, before the first step. The examples below
use the first step as baseline and scale the drift by
\(\max(1,\lvert E_0\rvert)\).

### Propagator primitives

`cpu::electronic::Cpmd` (`cpu/electronic/cpmd.h`, real Γ) and
`cpu::electronic::CpmdCplx` (complex Bloch \(C_k\), one per k and spin
channel):

```cpp
cpu::electronic::Cpmd cp(2000.0);  // throws if mu <= 0
cp.set_thermostat(cpu::electronic::ElectronicThermostat{1e-5, 50.0});  // optional NH: K0 [Ha], tau_e [fs]
// C_occ, S, H: orbitals, overlap and Hamiltonian of the method
cp.seed(C_occ);             // after cold SCF; NH state reset
cp.align_to_overlap(S);     // after nuclei move
cp.advance(H, S, dt_fs);    // NH½ → VV+RATTLE → NH½
double te_ha = cp.kinetic_ha();
double eth = cp.thermostat_energy_ha();
```

### Build

Build with `ATV_BUILD_MD=ON` and `ATV_BUILD_GPW=ON` (needs HF and PW) or, for
the Gaussian SCF methods, `ATV_BUILD_HF=ON`.

### Reference values

CP2K 2026.1 has **no fictitious-mass Car–Parrinello propagator**: its
`RUN_TYPE MD` is Born–Oppenheimer and its CP-like method is second-generation
CPMD. The checks below therefore use the conservation of
\(E_{\mathrm{cons}}\), not a CP2K energy. The static GPW pages compare
single-point energies and forces with CP2K.

### Common exclusions

- CP refuses an orbital transformation (OT) seed. It cannot be combined with
  XL-BOMD or second-generation CP.
- Nuclear thermostat / joint ion–electron NVT-CP; nuclear RATTLE (`FixRattle`).
- Hybrid XC, GAPW, PW CP, CPMD stress; multi-ps production trajectories.
- CPU backend only.

### References

- Car & Parrinello, *Phys. Rev. Lett.* **55**, 2471 (1985)
- Andersen, *J. Comput. Phys.* **52**, 24 (1983) — RATTLE
- Blöchl & Parrinello, *Phys. Rev. B* **45**, 9413 (1992) — electronic thermostat
- Marx & Hutter, *Ab Initio Molecular Dynamics* (CUP) — CP conserved energy

## cpmd-water — GPW CPMD, H₂O NVE {#cpmd-water}

Closed-shell RKS Γ-point GPW CP on isolated H₂O, reading the conserved energy
from the `kConserved` channel published by `CpmdConserved` (the snippet under
*Timestep: one clock* is this example).

### Setup

| Item | Value |
| ---- | ----- |
| System | Isolated H₂O (CP2K getting-started geometry) |
| Cell | 10 Å cubic, Martyna–Tuckerman (`nonperiodic = true`) |
| XC / basis / PP | PBE / DZVP-MOLOPT-GTH / GTH-PBE |
| CUTOFF | 200 Ry |
| dt | 0.1 fs (nuclear = electronic) |
| \(\mu\) | 2000 a.u. (the AO residual is stiffer than the plane-wave textbook \(\mu\) ~ 400) |
| Protocol | SCF seed, 1 baseline step, 4 production steps |

### Expected result

The relative \(E_{\mathrm{cons}}\) drift is ~8×10⁻⁷ after \(T_e\) is engaged. No
production step runs SCF iterations, the O–H distances stay below 1.8 Å and the
potential energy is below −100 eV. The run takes ~32 s with 8 threads.

## cpmd-rhf-h2 — AO-basis CPMD on the SCF methods: RHF / RKS / UHF {#cpmd-rhf-h2}

### Method

On the Gaussian-basis (AO) side the propagated variables are the occupied
**MO coefficient columns** \(C_\sigma\) of the determinant:

\[
\mathcal{L} = \sum_I \tfrac12 M_I \dot R_I^2
            + \sum_\sigma \tfrac12 \mu \lVert \dot C_\sigma\rVert^2
            - E[\{C\},\{R\}]
            - \text{constraints }(C_\sigma^\top S C_\sigma = I),
\]

giving \(\mu\,\ddot C = -(I - S C C^\top)\,\partial E/\partial C\) — the
electronic RATTLE inside `cpu::electronic::Cpmd`. Two things make this work on
an AO method rather than on a plane-wave grid:

1. a **fixed-density evaluation entry** — build the Fock/KS matrix and the
   energy at a *given* \(P\), with no SCF iterations at all; and
2. **forces at a non-eigenstate \(C\)** — the full Lagrange-multiplier form of
   the Pulay weight,
   \(W_\sigma = \mathrm{occ}\cdot C_\sigma (C_\sigma^\top F_\sigma C_\sigma)
   C_\sigma^\top\), which reduces to \(\sum_i \varepsilon_i c_i c_i^\top\)
   exactly when \(C\) are eigenvectors of \(F\).

The force initialization is a **cold seed**: one full converged SCF plus
Born–Oppenheimer forces, whose occupied columns seed the propagator. Every
step is one fixed-density evaluation plus one electronic advance, so
`iterations()` is **0** after it. RHF/RKS propagate one channel at
occupancy 2; UHF/UKS propagate α and β independently at occupancy 1 each. The
conserved quantity is
\(E_{\mathrm{cons}} = T_{\mathrm{n}} + T_{e} + E_{\mathrm{el}}
\;(+\; E^{e}_{\mathrm{therm}})\).

### API

`cpu::electronic::CarParrinelloMethod<Method>` owns the method. Construct the
method with its basis and set the convergence before moving it in; inspect parameters and results afterwards
through `wrapper.method()`.

| Public surface | Meaning |
| --- | --- |
| `CarParrinelloMethod<Method>{Method method, double mu_au}` | Move a configured `RHF` / `RKS` / `UHF` / `UKS` in and enable CP with fictitious electronic mass μ [a.u. electron mass]. Throws `std::invalid_argument` unless μ is finite and > 0. Only for the MD force slot: `calc_energy()` / `calc_forces()` on a CP-enabled method throws |
| `CarParrinelloMethod<Method>{Method, double mu_au, ElectronicThermostat{ekin_target_ha, tau_e_fs}}` | Same, plus a Nosé–Hoover thermostat on the fictitious DOF: target fictitious kinetic energy \(K_0\) [Hartree] and coupling time τ_e [fs]. The two-argument constructor is NVE electrons |
| `double last_electronic_ke_ev() const` (on `wrapper.method()`) | \(T_e\) [eV] of the last step; also on `frame.meta[kEnergyElectronKinetic]` |
| `double last_electronic_thermostat_ev() const` (on `wrapper.method()`) | \(E^{e}_{\mathrm{therm}}\) [eV]; exactly 0 without the thermostat; also on `frame.meta[kEnergyElectronThermostat]` |

**`determinant()` is not refreshed on production steps.** Propagated orbitals
have no canonical eigenvalues, so the published wavefunction (coefficients,
orbital energies, occupations, \(\langle S^2\rangle\)) stays the **seed SCF's**.
Observers must read it as the launch state, not the current one.

**Unsupported combinations.** ROHF/ROKS (shared spatial orbitals are not independent
channels), GHF, `set_predictor()`,
density fitting, X2C, a continuum solvent, a MOM reference, SOSCF, point
charges, a nonzero external field, D4, `set_compute_force(false)`,
non-positive or non-finite μ / thermostat parameters, and a near-singular
overlap (`n_dropped > 0`) at the seed all throw. **Dispersion is refused
because the CP force carries no D4 term** while the total energy
(`e_total_`) includes the dispersion contribution — \(E_{\mathrm{cons}}\) would
drift silently. XL-BOMD
([xl-bomd-rhf-water](dynamics-xl-bomd.md#xl-bomd-rhf-water)) is mutually
exclusive with CP.

```cpp
constexpr double dt = 0.00005;  // ps (0.05 fs)
cpu::scf::RKS rks_base{cpu::scf::BasisSet::STO3G, cpu::xc::XCType::LSDA};  // or RHF / UHF{basis, n_a, n_b} / UKS
rks_base.set_convergence(1e-9);
cpu::electronic::CarParrinelloMethod<cpu::scf::RKS> rks{std::move(rks_base),
                                                        /*mu_au=*/1000.0};
cpu::md::MD sim;
sim.set_units("metal");  // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{dt});
sim.set_evaluator_ref(rks);
sim.set_observer(cpu::md::CpmdConserved{});
sim.build();
sim.run(frame, 0);          // cold SCF seed  (iterations() > 0)
sim.run(frame, n_steps);    // production     (iterations() == 0)
const double t_e = frame.meta.get(kEnergyElectronKinetic);  // [eV]
```

### Choosing μ

The AO residual is stiffer than a plane-wave one, so the plane-wave textbook
μ ≈ 400 a.u. is frequently **outside** the adiabatic window. Scanned worst
relative \(E_{\mathrm{cons}}\) drift over 40 production steps:

| Case | μ = 400, dt 0.05 | μ = 1000, dt 0.05 | μ = 2000, dt 0.05 | μ = 400, dt 0.1 |
| ---- | ---- | ---- | ---- | ---- |
| RHF H₂ | 4.2e−07 | **4.2e−07** | 4.2e−07 | 1.6e−06 |
| RKS H₂O | 3.4e−06 | **5.9e−06** | 5.2e−06 | diverges (≈ step 25) |
| UHF O₂ | 1.1e−07 | **2.8e−07** | 2.6e−07 | 5.5e−02 (\(T_e\) → 161 eV) |

μ = 400 looks competitive at 40 steps but is already non-adiabatic: extended to
120 steps the water run dies and the O₂ electrons heat to \(T_e\) ≈ 25 eV,
while μ = 1000 stays flat in both. **μ = 1000 a.u. at dt = 0.05 fs** is the
setting of the three examples. Judge a candidate μ by watching
`kEnergyElectronKinetic` stay small and *bounded*, not by the drift over a
short window.

### Expected result

μ = 1000 a.u., dt = 0.05 fs, SCF seed + 1 baseline step + 40 production steps:

| Method / system | Worst relative drift | \(T_e\) over production [eV] |
| --- | --- | --- |
| RHF/STO-3G, H₂ r = 0.74 Å | 4.195e−07 | ≡ 0 (see below) |
| RKS(LSDA)/STO-3G, H₂O (CP2K getting-started) | 5.851e−06 | 1.1e−07 … 7.4e−02 |
| UHF triplet 9/7, STO-3G, O₂ r = 1.21 Å | 2.810e−07 | 2.1e−10 … 7.7e−03 |

The spin contamination of the O₂ seed is \(\langle S^2\rangle - S(S+1) = 0.0128\).

#### Why H₂ shows \(T_e \equiv 0\)

H₂ is homonuclear, so its AO Fock matrix is persymmetric at every bond length,
and in the 2-function STO-3G space the σ_g and σ_u blocks are
**one-dimensional**. The occupied σ_g vector is therefore geometry-independent
and remains an exact S-metric eigenvector along the whole trajectory: the CP
band force \(-(I - S C C^\top)(\partial E/\partial C)\) vanishes identically and
\(T_e\) stays at zero (observed ≤ 2.3e−32 eV). In O₂ the σ_g/σ_u blocks are
**three-dimensional** (1s/2s/2p_z combinations), so the occupied subspace mixes as
the bond changes and \(T_e > 0\).

### Source

| What | Path |
| ---- | ---- |
| CP composed node (`CarParrinelloMethod`, `ElectronicThermostat`) | `aimd_method.h`, `electronic_thermostat.h` |
| Mode storage, `TimestepConsumer`, seed/step | `mean_field_method.h`, `src/cpu/scf/mean_field_dynamics.cpp` |
| Fixed-state gradient (`compute_at_density`) | `gradient.h`, `src/cpu/scf/internal/gradient.cpp` |
| Fixed-density energy | `src/cpu/scf/internal/mean_field_energy.cpp` |
| Propagator / \(E_{\mathrm{cons}}\) assembler | `cpmd.h` / `cpmd_conserved.h` |

### Limitations

- PW CPMD, OT-CP, multi-k and CPMD stress are not on the AO path.
- No QM/MM point charges.
- The CP force has no D4 term, so a reference with D4 is refused.
- The examples use LSDA only, not GGA or hybrid XC.

## cpmd-uks — GPW CPMD on Γ-UKS, O₂ triplet NVE {#cpmd-uks}

### Method

Collinear Γ-point UKS on the GPW path: occupied MO coefficients for **α and
β** are fictitious degrees of freedom, each advanced by its own `Cpmd`
propagator with electronic RATTLE on \(C_\sigma^\top S C_\sigma = I\):

\[
\mathcal{L}
= \sum_I \tfrac12 M_I \dot R_I^2
+ \sum_{\sigma}\sum_i \tfrac12 \mu \lVert \dot c_{i\sigma}\rVert^2
- E_{\mathrm{KS}}[C_\alpha,C_\beta,R]
- \sum_{\sigma}\text{constraints}\bigl(C_\sigma^\top S C_\sigma = I\bigr),
\]

\[
\mu\,\ddot C_\sigma
= -(I - S C_\sigma C_\sigma^\top)\,(2 H_\sigma C_\sigma),
\qquad
T_{\mathrm{e}} = T_{\mathrm{e}}^\alpha + T_{\mathrm{e}}^\beta
= \tfrac12\mu\sum_{\sigma\in\{\alpha,\beta\}}\sum_i \lVert\dot c_{i\sigma}\rVert^2 .
\]

After one cold UKS SCF seed, production steps evaluate dual-spin KS
energy/forces at the current densities (`iterations == 0`). Spin densities
\(\rho_\alpha,\rho_\beta\); Hartree from the total density; spin-resolved
**PADE LSD** XC (Goedecker, Teter, Hutter, *Phys. Rev. B* **54**, 1703
(1996)); dual KS matrices \(H_\alpha,H_\beta\). Occupations are set
with `set_spin(n_alpha, n_beta)`: O GTH-q6 → 6 valence e⁻
per O → 12 valence e⁻; multiplicity 3 ⇒ \(N_\alpha=7\), \(N_\beta=5\).
Martyna–Tuckerman isolated electrostatics (Martyna & Tuckerman, *J. Chem.
Phys.* **110**, 2810 (1999); `nonperiodic=true` / CP2K `PSOLVER MT`); the
molecule must be **cell-centered**. The geometry is shared with
[gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma) and
[xl-bomd-uks](dynamics-xl-bomd.md#xl-bomd-uks).

```cpp
cpu::gpw::GpwDft dft{{O}, 200.0, cpu::xc::XCType::PADE};
dft.set_max_iter(80);
dft.set_convergence(1e-5);
dft.set_mixing(0.4);
dft.set_nonperiodic(true);
dft.set_spin(7, 5);  // multiplicity 3, 12 valence e⁻
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::CarParrinello eval{std::move(gpw), /*mu_au=*/2000.0};
// … MD in metal units + VelocityVerlet{0.0001} + set_evaluator_ref(eval) as above
const double e_cons = frame.meta.get(kKinetic) + frame.meta.get(kEnergy)
                    + eval.last_electronic_ke_ev();
const double s2 = eval.method().last_s2(); // Löwdin ⟨S²⟩ from last full SCF
```

Sources: `gpw_evaluator.h`, `car_parrinello.h`, `cpmd.h`, dual α/β path in
`src/cpu/gpw/gpw_evaluator.cpp`.

### Setup

| Item | Value |
| ---- | ----- |
| System | Isolated O₂ triplet, \(R=1.2075\) Å |
| Coordinates (Å) | O (6, 6, 5.39625), O (6, 6, 6.60375) — cell-centered |
| Cell | `cpu::Box::cubic(12.0)` (12 × 12 × 12 Å), `PERIODIC NONE` |
| Basis / PP | DZVP-MOLOPT-GTH / GTH-PBE-q6 |
| XC | PADE LSD (`XCType::PADE` / CP2K `&XC_FUNCTIONAL PADE` + `LSD`) |
| Cutoff | **200 Ry** |
| Masses | O 15.999 amu |
| Initial velocity | antisymmetric stretch \(v_z = -0.8, +0.8\) Å/ps (no COM translation) |
| dt / \(\mu\) | **0.1 fs** (nuclear = electronic) / **2000 a.u.** |
| Protocol | SCF seed, 1 baseline step, 4 production steps |

### Expected result

The relative \(E_{\mathrm{cons}}\) drift should stay below 0.10, with 0 SCF
iterations in every production step. \(\langle S^2\rangle\) is close to the ideal
\(S(S+1)=2\); it comes from the seed SCF and is not updated later. The potential
energy is below −100 eV and the O–O distance stays between 0.9 and 1.6 Å.

### Limitations

| In | Out |
| -- | --- |
| Collinear Γ-UKS GPW + dual fictitious e⁻ DOF | Non-collinear |
| Electronic RATTLE (pos + vel), NVE electrons | Electronic thermostat |
| Short O₂ NVE run | Multi-ps production |
| PADE LSD + MT isolated | Hybrid XC CPMD; OT-seeded CP |
| RKS and UKS share the `CarParrinello` wrapper | Simultaneous XL / second-gen CP |

## cpmd-kpoints — Multi-k CPMD on Bloch \(C_k\), H₂ NVE {#cpmd-kpoints}

### Method

Fictitious electronic degrees of freedom on **multi-k closed-shell RKS** GPW:
one `CpmdCplx` propagator per sampled Bloch \(k\), complex coefficients
\(C_k\), with the holonomic constraint \(C_k^\dagger S_k C_k = I\) enforced by
electronic RATTLE and the velocity constraint killing
\(\mathrm{Herm}(C_k^\dagger S_k \dot C_k)\). Production steps run at fixed
density (`iterations == 0`). Electronic kinetic energy is
\(T_e = \sum_k w_k \tfrac12 \mu \lVert \dot C_k\rVert_F^2\).

### System

| Quantity | Value |
| -------- | ----- |
| Species | H₂ (periodic), \(R = 1.0\) Bohr compressed bond along \(x\), cell-centred |
| Cell | cubic \(L = 12\) Bohr (≈ 6.350 Å) |
| Spin / XC | closed-shell RKS, \(n_{\mathrm{occ}} = 1\); PADE |
| Basis / PP | DZV-GTH-PADE / GTH-PADE-q1 |
| Cutoff | 100 Ry |
| k-mesh | \(1\times1\times2\), time reversal off → \(n_k = 2\) |
| CPMD | \(\mu = 400\) a.u.; `dt` = 0.1 fs (nuclear = electronic) |
| Trajectory | SCF seed, 1 baseline step, 4 production steps, NVE |

### Expected result

The relative \(E_{\mathrm{cons}}\) drift \(\delta\) should stay below 0.10, with 0
SCF iterations in every production step and an H–H distance between 0.4 and
1.5 Å. Multi-k UKS CP is [cpmd-uks-kpoints](#cpmd-uks-kpoints).

## cpmd-uks-kpoints — Multi-k UKS CPMD on dual-spin Bloch \(C_k^\sigma\), H₂ NVE {#cpmd-uks-kpoints}

### Method

The [cpmd-kpoints](#cpmd-kpoints) (multi-k RKS Bloch CP) ×
[cpmd-uks](#cpmd-uks) (Γ dual-spin CP) crossing: one complex propagator per
sampled Bloch \(k\) **and spin channel** \(\sigma \in \{\alpha, \beta\}\),
each with \(C_k^{\sigma\dagger} S_k C_k^\sigma = I\) enforced by electronic
RATTLE, and the spin-diagonal occupancy-1 EOM

\[
\mu\,\ddot C_k^\sigma
  = -(I - S_k C_k^\sigma C_k^{\sigma\dagger})\,(2 H_k^\sigma C_k^\sigma)
    + \text{RATTLE}
\]

on the spin-resolved KS matrices \(H_k^\alpha / H_k^\beta\) from the
**dual-spin fixed-density multi-k evaluation** at the propagated
\(\{P_k^\alpha, P_k^\beta\}\) (`iterations == 0` on every production step). \(T_e = \sum_k w_k \sum_\sigma \tfrac12 \mu \lVert \dot C_k^\sigma
\rVert_F^2\). Electrons are NVE here; the electronic thermostat is added in
[cpmd-uks-thermostat-kpoints](#cpmd-uks-thermostat-kpoints).

### System

Same as [cpmd-kpoints](#cpmd-kpoints) (H₂, 12 Bohr cell, DZV-GTH-PADE /
GTH-PADE-q1, 100 Ry, 1×1×2 unreduced, \(\mu = 400\) a.u., dt 0.1 fs, 1 baseline + 4
production steps), except spin: collinear UKS, \(n_\alpha = n_\beta = 1\)
(closed-shell fillings — both channels propagate, molecule stays bound); PADE
(LSD).

```cpp
cpu::gpw::GpwDft dft{{H}, 100.0, cpu::xc::XCType::PADE};
dft.set_max_iter(80);
dft.set_convergence(1e-5);
dft.set_mixing(0.3);
dft.set_spin(1, 1);  // collinear UKS
dft.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}, /*gamma_centered=*/false, /*time_reversal=*/false});  // 1×1×2, n_k = 2
cpu::gpw::GPWEvaluator gpw(std::move(dft), /*compute_forces=*/true);
cpu::electronic::CarParrinello cp{std::move(gpw), /*mu_au=*/400.0};
cpu::md::MD sim;
sim.set_units("metal");                                // Å, ps, eV
sim.set_integrator(cpu::md::VelocityVerlet{0.0001});  // ps (0.1 fs), NVE
sim.set_evaluator_ref(cp);
sim.build();
sim.run(frame, /*steps=*/5);        // SCF seed, then 1 baseline + 4 production steps
```

Headers: `cpu/electronic/car_parrinello.h`, `cpu/electronic/cpmd.h`,
`cpu/gpw/gpw_evaluator.h`.

### Expected result

- The relative \(E_{\mathrm{cons}}\) drift \(\delta\) should stay below 0.10, with 0
  SCF iterations in every production step and \(T_e > 0\).
- With `tol = 1e-7` the UKS energy equals the closed-shell RKS energy within
  \(3\times10^{-4}\) eV. [gpw-bomd-kpoints](dynamics-bomd.md#gpw-bomd-kpoints)
  compares the RKS path with CP2K 2026.1,
  [gpw-kpoints-uks](gpw-uks.md#gpw-kpoints-uks) the UKS path.
- The potential energy is below −5 eV and the H–H distance stays between 0.4 and
  1.5 Å.

### Limitations

- The example uses closed-shell fillings (\(n_\alpha=n_\beta=1\)) because triplet
  H₂ is unbound.

## cpmd-electronic-thermostat — GPW CPMD + Nosé–Hoover electronic thermostat, H₂O {#cpmd-electronic-thermostat}

### Method

The [cpmd-rattle-water](#cpmd-rattle-water) system with a Nosé–Hoover
thermostat on the fictitious orbital velocities \(\dot C\) (Blöchl &
Parrinello 1992; Sprik; Marx & Hutter): friction \(\xi\) and coordinate
\(\eta\) regulate \(T_e = \tfrac12\mu\lVert\dot C\rVert_F^2\) toward a cool
target \(K_0\) with coupling time \(\tau_e\) and thermostat mass
\(Q = 2 K_0\tau_e^2\). Symmetric NH half-steps wrap the mechanical VV+RATTLE
step, so the extended energy

\[
E_{\mathrm{ext}} = T_{\mathrm{n}} + T_{\mathrm{e}} + E_{\mathrm{KS}} + E_{\mathrm{therm}},
\qquad E_{\mathrm{therm}} = \tfrac12 Q\xi^2 + 2 K_0\eta,
\]

is the literature conserved quantity. Nuclei stay NVE: adiabatic separation is
maintained by keeping \(T_e\) cool relative to nuclear KE, not by nuclear NVT.
This example is closed-shell RKS at Γ.

```cpp
cpu::electronic::CarParrinello eval{
    std::move(gpw), /*mu_au=*/2000.0,
    cpu::electronic::ElectronicThermostat{/*ekin_target_ha=*/1e-5, // K0 [Ha]
                                          /*tau_e_fs=*/50.0}};     // [fs]
// … MD in metal units + VelocityVerlet{0.0001} + set_evaluator_ref(eval)
const double e_ext = frame.meta.get(kKinetic) + frame.meta.get(kEnergy)
                   + eval.last_electronic_ke_ev()
                   + eval.last_electronic_thermostat_ev();
```

`ElectronicThermostat` throws `std::invalid_argument` on non-finite or
non-positive \(K_0\) / \(\tau_e\). \(\tau_e\) is always in fs.

### System

| Quantity | Value |
| -------- | ----- |
| Species | Isolated H₂O (CP2K getting-started geometry) |
| Cell | 10 Å cubic, MT / `nonperiodic = true` |
| XC / basis / PP | PBE / DZVP-MOLOPT-GTH / GTH-PBE-q6,q1 |
| CUTOFF | 200 Ry |
| \(\Delta t\) / \(\mu\) | 0.1 fs (nuclear = electronic) / 2000 a.u. |
| \(K_0\) / \(\tau_e\) | \(1\times 10^{-5}\) Ha / 50 fs |
| Initial velocity | COM-preserving H stretch \(\pm 1.5\) Å/ps |
| Steps | SCF seed, 1 baseline step, 4 production steps |

| Atom | \(x\) | \(y\) | \(z\) (Å) |
| ---- | ----: | ----: | --------: |
| O | 5.0000 | 5.0000 | 5.0000 |
| H1 | 5.7586 | 5.0000 | 5.5043 |
| H2 | 4.2414 | 5.0000 | 5.5043 |

### Expected result

The relative \(E_{\mathrm{ext}}\) drift should stay below 0.10 and \(T_e\) below
0.05 eV, with 0 SCF iterations in every production step. The O–H distances stay
below 1.8 Å and the potential energy is below −100 eV.

### Limitations

- Short trajectory.
- Multi-chain electronic NH is not implemented.

## cpmd-rattle-water — GPW CPMD + electronic RATTLE, H₂O NVE {#cpmd-rattle-water}

The [cpmd-water](#cpmd-water) system and settings (PBE / DZVP-MOLOPT-GTH /
GTH-PBE, 200 Ry, μ=2000 a.u., dt=0.1 fs, 1 baseline + 4 production steps), with
the conserved energy assembled from the evaluator readbacks:

```cpp
cpu::electronic::CarParrinello eval{std::move(gpw), /*mu_au=*/2000.0};
// … MD in metal units + VelocityVerlet{0.0001} + set_evaluator_ref(eval)
const double Te = eval.last_electronic_ke_ev(); // [eV]
const double Econs = frame.meta.get(kEnergy) + frame.meta.get(kKinetic) + Te;
```

The relative \(E_{\mathrm{cons}}\) drift should stay below 0.05.

| In | Out |
| -- | --- |
| Closed-shell RKS Γ GPW | UKS, OT, k-points |
| Electronic RATTLE (pos + vel) | Nuclear RATTLE (`FixRattle`) |
| Short H₂O NVE run | Multi-ps production |

## cpmd-uks-thermostat-kpoints — Multi-k UKS CPMD with electronic Nosé–Hoover, H₂ {#cpmd-uks-thermostat-kpoints}

[cpmd-uks-kpoints](#cpmd-uks-kpoints) with an electronic thermostat: one
thermostatted `CpmdCplx` per sampled Bloch \(k\) and spin channel
\(\sigma \in \{\alpha, \beta\}\), each with electronic RATTLE and its own NH
variable targeting the full \(K_0\) (Γ-UKS convention). Published totals are
k-weighted dual-spin sums:

\[
T_e = \sum_k w_k \sum_\sigma \tfrac12\mu\lVert\dot C_k^\sigma\rVert_F^2,\qquad
E_{\mathrm{therm}} = \sum_k w_k \sum_\sigma E_{\mathrm{therm}}^{(k,\sigma)}.
\]

The conserved diagnostic is
\(E_{\mathrm{ext}} = T_n + T_e + E_{\mathrm{KS}} + E_{\mathrm{therm}}\); nuclei
stay NVE; production steps use dual-spin fixed-density multi-k KS evals
(`iterations == 0`). System as [cpmd-uks-kpoints](#cpmd-uks-kpoints) (H₂, 12 Bohr ≈
6.350 Å, UKS \(n_\alpha = n_\beta = 1\), PADE, 100 Ry, 1×1×2 unreduced,
\(\mu = 400\) a.u., dt 0.1 fs, 1 + 4 steps) plus the thermostat
\(K_0 = 10^{-5}\) Ha, \(\tau_e = 50\) fs per (k, σ).

```cpp
cpu::electronic::CarParrinello cp{
    std::move(gpw), /*mu_au=*/400.0,     // gpw: multi-k UKS GPWEvaluator
    cpu::electronic::ElectronicThermostat{/*K0=*/1e-5, /*tau_e_fs=*/50.0}};
sim.set_evaluator_ref(cp);  // sim: MD in metal units with VelocityVerlet{0.0001}
sim.build();
sim.run(frame, /*steps=*/5);
```

The relative \(E_{\mathrm{ext}}\) drift should stay below 0.10 and \(T_e\) below
0.05 eV, with 0 SCF iterations in every production step.
