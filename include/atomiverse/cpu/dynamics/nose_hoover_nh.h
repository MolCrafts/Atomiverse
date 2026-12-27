/// @file cpu/dynamics/nose_hoover_nh.h
/// @brief CPU port of LAMMPS FixNH: `fix npt` (thermostat and barostat,
///        optional temperature ramp), `fix nph` (barostat only) or
///        `fix nvt` (thermostat only); the barostat isotropic or per-axis.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief LAMMPS FixNH (Martyna-Tobias-Klein) with Nosé-Hoover chains.
///
/// With `tau_T > 0` mirrors LAMMPS `fix npt temp T_target T_stop tau_T iso
/// P_target P_target tau_P`. With `tau_T == 0` there is no atom thermostat
/// and it mirrors `fix nph iso P_target P_target tau_P` (FixNH with
/// `tstat_flag = 0`): the barostat and its chain run unchanged, and their
/// masses use the reference temperature t0 — `T_target` when positive
/// (LAMMPS `ptemp`), otherwise the temperature at the first build (LAMMPS
/// default). t0 is fixed at the first build and kept across runs, as in
/// `FixNH::setup`; without a thermostat `T_stop` must stay unset. With
/// `tau_P == 0` there is no barostat and it mirrors `fix nvt temp T_target
/// T_stop tau_T` (FixNH with `pstat_flag = 0`): the atom chain, kicks and
/// drift run unchanged; the box, the barostat chain and the virial are not
/// touched.
/// Each of the two NHC objects (one for the atom
/// KE, one for the barostat KE) is a **Nosé-Hoover chain of length M**
/// (default `M = 3`, matching LAMMPS `mtchain`/`mpchain`). The chain
/// provides natural damping of the innermost thermostat-momentum
/// oscillation that a single-chain integrator cannot absorb, which is
/// what keeps an over-compressed start-state (large `P_target − P_int`)
/// from producing the 8000 K-then-freeze ringing an amorphous-polyethylene
/// LAMMPS comparison exhibited under length-1 chains.
///
/// Algorithm (Tuckerman 2006, *J. Phys. A* 39, 5629; Shinoda 2004,
/// *Phys. Rev. B* 69, 134103):
///
/// Trotter splitting per timestep `dt`. The outer-NHC pair runs
/// baro-then-atoms on the front half and atoms-then-baro on the back
/// half — required for symmetric Trotter and matches LAMMPS
/// `fix_nh.cpp::initial_integrate` / `final_integrate` ordering:
///
///     [P1] NHC-baro step       (dt/2)   updates η_b, η̇_b; scales ε̇
///     [P2] NHC-atom step       (dt/2)   updates η_t, η̇_t; scales v
///     [P3] barostat-momentum   (dt/2)   ε̇ += G_ε · dt/2
///     [P4] barostat-velocity   (dt/2)   v *= exp(-(1+1/N) · ε̇ · dt/2)
///     [P5] velocity half-kick  (dt/2)   v += (dt/2) · F/m
///     [P6] position+box update (dt)     remap(dt/2), drift(dt), remap(dt/2);
///                                       box *= e^{ε̇dt}
///                                  ↓ (force evaluation; pair virial)
///     [P7] velocity half-kick  (dt/2)   v += (dt/2) · F/m
///     [P8] barostat-velocity   (dt/2)
///     [P9] barostat-momentum   (dt/2)   ε̇ += G_ε(P_new, KE_new) · dt/2
///     [P10] NHC-atom step      (dt/2)
///     [P11] NHC-baro step      (dt/2)
///
/// where the driving force is
///
///     G_ε = [V·(P_internal - P_target) + 2·KE/(3·N_atoms)] / axis_mass
///
/// with `P_internal = (σ_xx + σ_yy + σ_zz) / (3V)` — the LAMMPS-standard
/// pressure-tensor convention (positive trace ⇔ compressive). `P_target`
/// uses the same sign convention as LAMMPS `fix npt iso`, so passing
/// `P_target = 0` matches LAMMPS at the same setpoint. Since
/// `lammps-api-align-04` this is the SAME sign convention used by
/// `cpu::md::Barostat` (Berendsen) and LAMMPS `compute pressure`: a single positive-trace-is-compressive
/// convention holds across every Atomiverse pressure component.
///
/// Phase distribution:
///
///   * `initial_integrate @ 0`  -- steps P1 through P6
///   * `final_integrate   @ 0`  -- step  P7
///   * `end_of_step      @ -40` -- steps P8 through P11
///                                 (after `Reduce @ -50` so
///                                  pressure & KE are global)
///
/// ── LAMMPS correspondence ───────────────────────────────────────────
///
/// Reference: LAMMPS `src/fix_nh.cpp` (github.com/lammps/lammps,
/// release 22 Jul 2025). Atomiverse implements the same MTK scheme;
/// each helper maps to a `FixNH` method:
///
///   | Atomiverse (this class)        | LAMMPS `FixNH` (`src/fix_nh.cpp`) |
///   |--------------------------------|-----------------------------------|
///   | `build()` (Q/W mass init)      | `FixNH::setup()`                  |
///   | `launch()` initial_integrate   | `FixNH::initial_integrate()`      |
///   | `launch()` final + end_of_step | `FixNH::final_integrate()`        |
///   | `nhc_atoms_half()`             | `FixNH::nhc_temp_integrate()`     |
///   | `nhc_baro_half()`              | `FixNH::nhc_press_integrate()`    |
///   | `update_eps_dot()`             | `FixNH::nh_omega_dot()`           |
///   | `scale_v_by_baro()`            | `FixNH::nh_v_press()`             |
///   | `kick_v_by_force()`            | `FixNH::nve_v()` (+ `nve_x()`)    |
///   | `propagate_x_and_box()`        | `FixNH::nve_x()` + `FixNH::remap()`|
///
/// ── Per-parameter audit (`lammps-api-align-04`) ──────────────────────
///
/// Every constructor parameter maps to a `fix npt` keyword. Audit verdict —
/// each row checked against `src/fix_nh.cpp` (branch `stable`):
///
///   | Parameter        | LAMMPS `fix npt` keyword            | Verdict |
///   |------------------|-------------------------------------|---------|
///   | `T_target`       | `temp Tstart ...` (ramp start)      | aligned |
///   | `T_stop`         | `temp ... Tstop ...` (ramp end)     | aligned |
///   | `tau_T`          | `temp ... ... Tdamp`                | aligned |
///   | `P_target`       | `iso Pstart Pstop` (here Pstart==Pstop) | aligned |
///   | `tau_P`          | `iso ... ... Pdamp`                 | aligned |
///   | `dt`             | `timestep` (global, not a fix arg)  | aligned |
///   | `drag`           | `drag Df`                           | aligned |
///   | `mtchain`        | `mtchain N` (thermostat NHC length) | aligned |
///   | `mpchain`        | `mpchain N` (barostat NHC length)   | aligned |
///   | `couple_axis`    | `x`/`y`/`z` per-axis `p_flag[]`     | aligned |
///
/// Pressure-sign verdict: `NoseHooverNH` already uses the LAMMPS
/// `compute pressure` convention `P = +trace(σ)/(3V)`, positive ⇔
/// compressive — no change. This is the reference sign for the whole
/// `lammps-api-align-04` link. **Audit only — no code change here;**
/// the MTK algorithm itself was aligned in `msu-pe-align-01-aniso-npt`.
///
/// ── Anisotropic per-axis barostat (msu-pe-align-01) ──────────────────
///
/// `couple_axis` (`std::array<bool,3>`, default `{true,true,true}`)
/// selects which of x, y, z are barostatted. The barostat momentum is a
/// per-axis vector `ε̇_α` (member `eps_dot_`), mirroring LAMMPS's per-axis
/// `omega_dot[]` and `p_flag[]`. For each active axis α the driving force
/// is the MTK per-axis form
///
///     G_{ε,α} = [V·(P_α − P_target) + 2·KE_active/(pdim·N_atoms)] / axis_mass
///
/// Each enabled axis uses the corresponding coupled pressure. Disabled
/// axes keep their initial edge length.
///
/// ── Couple xy + constant surface tension (surface-tension-coupling) ─
///
/// `set_couple_xy(true)` mirrors LAMMPS `fix npt … couple xy`: average
/// the lateral stresses \f$(P_{xx}+P_{yy})/2\f$, keep
/// \f$\dot\varepsilon_x=\dot\varepsilon_y\f$, and leave \f$z\f$ independent
/// (no full-ISO three-axis pressure average).
///
/// `set_surface_tension(γ, n_surf)` enables couple-xy and the constant
/// surface-tension (NPγT) lateral target
///
///     P_⊥(t) = P_target − n_surf · γ / L_z(t),   P_z = P_target
///
/// with \f$γ\f$ in eV/Å² and \f$P\f$ in eV/Å³. Instantaneous planar
/// \f$\gamma_\mathrm{inst} = L_z/2 · (P_{zz} - (P_{xx}+P_{yy})/2)\f$.
///
/// ── Continuous temperature ramp (msu-pe-align-01) ────────────────────
///
/// `T_stop` (default folds to `T_target` when < 0) enables a linear thermostat
/// setpoint ramp. With the run span `[nfirst, nlast]` supplied via
/// `set_run_span()` (mirrors LAMMPS capturing `update->beginstep` /
/// `endstep` at run setup), the live setpoint each step is
///
///     delta    = (step − nfirst) / (nlast − nfirst)   ∈ [0,1]
///     T_target = T_start + delta·(T_stop − T_start)
///
/// exactly as `fix_nh.cpp::compute_temp_target()`. With `T_stop ==
/// T_target` (the default) the ramp is the constant `T_start`, i.e. no
/// behavioural change for existing callers.
///
/// **Replaces (do not add alongside)** `VelocityVerlet`, `NoseHoover`,
/// and `Barostat`. Compatible with `KineticEnergy` -- this component
/// rewrites `frame.kinetic` after the second NHC update so any thermo
/// output bound at `end_of_step @ > -40` reads the post-NPT value.
class NoseHooverNH : public cpu::Integrator, public cpu::TimestepProvider {
  public:
    /// @brief Construct the FixNH integrator (parameters assigned immediately).
    /// @param T_target Target temperature [run temperature units] (also ramp start). With
    ///                 `tau_T == 0`: the barostat reference temperature
    ///                 (LAMMPS `ptemp`); <= 0 takes the starting temperature.
    /// @param tau_T Thermostat coupling time [run time units] (LAMMPS Tdamp); 0 turns
    ///              the atom thermostat off (`fix nph`).
    /// @param P_target Target pressure [style pressure] (LAMMPS sign, positive compressive).
    /// @param tau_P Barostat coupling time [run time units] (LAMMPS Pdamp); 0 turns
    ///              the barostat off (`fix nvt`).
    /// @param dt Timestep [run time units].
    /// @param drag Empirical NHC drag (LAMMPS drag); 0 disables.
    /// @param mtchain Atom-NHC chain length (default 3).
    /// @param mpchain Baro-NHC chain length (default 3).
    /// @param couple_axis Per-axis barostat enable {x,y,z}.
    /// @param T_stop Ramp end T [run temperature units]; <0 folds to T_target (no ramp).
    NoseHooverNH(double T_target, double tau_T, double P_target, double tau_P,
                 double dt, double drag = 0.0, int mtchain = 3, int mpchain = 3,
                 std::array<bool, 3> couple_axis = {true, true, true},
                 double T_stop = -1.0);

    /// @brief Set the temperature-ramp run span `[nfirst, nlast]` (in MD
    ///        step indices), mirroring LAMMPS `update->beginstep` /
    ///        `update->endstep` captured at run setup.
    ///
    /// Must be called before the driver's `run()` if a ramp
    /// (`T_stop != T_target`) is configured. With the default span
    /// (`nlast <= nfirst`) the ramp `delta` is pinned to 0, so the
    /// setpoint stays at `T_target` — a no-op, consistent with the
    /// `T_stop == T_target` default.
    ///
    /// @param nfirst First MD step index of the run.
    /// @param nlast  Last MD step index of the run.
    /// @return `*this`, so the call can chain before `set_integrator`.
    NoseHooverNH& set_run_span(std::int64_t nfirst, std::int64_t nlast) {
        nfirst_ = nfirst;
        nlast_ = nlast;
        return *this;
    }

    /// @brief Enable LAMMPS-style `couple xy` (lockstep \f$L_x,L_y\f$).
    /// @param on When true, average lateral pressures and force
    ///           \f$\dot\varepsilon_x=\dot\varepsilon_y\f$.
    /// @return `*this` for chaining.
    NoseHooverNH& set_couple_xy(bool on = true) {
        couple_xy_ = on;
        return *this;
    }

    /// @brief Constant surface-tension target (implies couple xy).
    /// @param gamma Surface tension \f$\gamma\f$ [energy/length², style units:
    ///              eV/Å² metal, kcal/mol/Å² real]; P_⊥ = P_n − n γ/L_z with
    ///              P_n/nktv2p in energy/volume.
    /// @param n_surfaces Number of interfaces (default 2 for a PBC slab).
    /// @return `*this` for chaining.
    NoseHooverNH& set_surface_tension(double gamma, int n_surfaces = 2) {
        gamma_ = gamma;
        n_surfaces_ = n_surfaces > 0 ? n_surfaces : 2;
        couple_xy_ = true;
        return *this;
    }

    /// @brief Whether couple-xy lockstep is active.
    bool couple_xy() const { return couple_xy_; }
    /// @brief Target surface tension [eV/Å²] (0 ⇒ no \f$P_\perp\f$ offset).
    double surface_tension() const { return gamma_; }
    /// @brief Number of planar interfaces in the surface-tension formula.
    int n_surfaces() const { return n_surfaces_; }

    /// @brief The barostat reads the virial; `fix nvt` does not.
    bool requires_system_stress() const override { return barostat_; }
    std::string name() const override { return "nose_hoover_nh"; }
    /// @brief LAMMPS FixNH rRESPA hooks (chains and barostat outermost,
    ///        kicks on every level, remap and drift innermost).
    bool supports_respa() const override { return true; }
    /// @brief Whether the atom thermostat runs (`tau_T > 0`).
    /// @return True when temperature coupling is enabled.
    bool thermostat() const { return thermostat_; }
    /// @brief Whether the barostat runs (`tau_P > 0`).
    /// @return True when pressure coupling is enabled.
    bool barostat() const { return barostat_; }
    /// @brief Reference temperature [K]: the live setpoint with a
    ///        thermostat, else the barostat t0 (0 before the first build).
    /// @return Thermostat target or barostat reference temperature [run temperature units].
    double reference_temperature() const { return thermostat_ ? T_live_ : t0_; }
    const cpu::TimestepProvider* as_timestep_provider() const override {
        return this;
    }
    /// @brief Published nuclear timestep [fs] (the constructor `dt`).
    double timestep() const override { return dt_; }
    /// @brief Role tag — Integrator. Although this component subsumes
    /// VelocityVerlet + NoseHoover + Barostat in one Trotter splitting,
    /// only one structural role is exposed; the integrator role is the
    /// load-bearing one for `cpu::md::MD::validate_components()`.
    /* role via Integrator base */
    /// @brief Write-set: MTK: propagates x and v, and scales the cell.
    /// @brief Reads the virial `frame.stress` to compute the internal
    /// pressure feedback (the kinetic part is computed fresh from the
    /// current velocities).
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0),
                ATV::make_binding(ATV::md::Phase::end_of_step, -40)};
    }
    void build(const cpu::BuildContext& ctx) override;
    void initialize_forces(const cpu::LaunchContext& ctx) override {
        if (ctx.at(ATV::md::Phase::end_of_step)) {
            KE_global_ = ctx.frame.meta.get(kKinetic);
            ctx.frame.meta.get(kConserved) = extended_hamiltonian(ctx);
        }
    }
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    double nktv2p_ = 1.0; ///< The run's nktv2p (pressure → energy/volume).
    // Configuration
    double T_target_; ///< Ramp start temperature [K] (LAMMPS `t_start`).
    double T_stop_;   ///< Ramp end temperature [K] (LAMMPS `t_stop`).
    double tau_T_;
    /// @brief LAMMPS `tstat_flag`: false for `tau_T == 0` (`fix nph`).
    bool thermostat_;
    /// @brief LAMMPS `pstat_flag`: false for `tau_P == 0` (`fix nvt`).
    bool barostat_;
    /// @brief LAMMPS `t0` [K] without a thermostat; 0 until the first build.
    double t0_ = 0.0;
    double P_target_;
    double tau_P_;
    double dt_;
    double drag_;
    int mtchain_;
    int mpchain_;
    /// @brief Per-axis barostat enable flags `{x,y,z}` — LAMMPS `p_flag`.
    std::array<bool, 3> couple_axis_;
    /// @brief Count of `true` entries in `couple_axis_` — LAMMPS `pdim`.
    int pdim_ = 3;
    /// @brief Number of independent strain rates, which the barostat chain
    /// thermostats: one when all three edges move together.
    int strain_dof() const { return pdim_ == 3 && !couple_xy_ ? 1 : pdim_; }
    /// @brief LAMMPS `couple xy`: lockstep lateral edges + average \f$P_{xx},P_{yy}\f$.
    bool couple_xy_ = false;
    /// @brief Target surface tension [eV/Å²]; 0 disables the \f$P_\perp\f$ offset.
    double gamma_ = 0.0;
    /// @brief Surfaces in \f$\gamma\f$ formula (default 2 for one slab + PBC).
    int n_surfaces_ = 2;

    // Temperature-ramp run span (LAMMPS `update->beginstep` / `endstep`).
    std::int64_t nfirst_ = 0; ///< First MD step of the run.
    std::int64_t nlast_ = 0;  ///< Last MD step of the run.
    /// @brief Live thermostat setpoint [K], interpolated each step from
    /// the ramp; equals `T_target_` when no ramp is active.
    double T_live_ = 0.0;

    // Derived in build(): (1 - drag * half_dt / tau). `1.0` = no drag.
    double tdrag_factor_ = 1.0;
    double pdrag_factor_ = 1.0;

    // Derived in build()
    BigInt n_atoms_global_ = 0;
    int n_dof_ = 0;                 ///< 3N - 3 (COM removed)
    double kT_ = 0.0;               ///< boltz · T_target [energy]
    double boltz_ = 1.0;            ///< The run's boltz, cached at build().
    std::vector<double> Q_t_;       ///< Atom-NHC masses per chain link [eV·fs²]
    std::vector<double> Q_b_;       ///< Baro-NHC masses per chain link [eV·fs²]
    double reference_volume_ = 0.0; ///< FixNH::vol0 at setup.
    double axis_mass_ = 0.0;        ///< Barostat mass [eV·fs²]

    std::vector<double> eta_t_dotdot_, eta_b_dotdot_;

    // Extended-Lagrangian state (per-step)
    std::vector<double> eta_t_dot_; ///< Atom-NHC momenta [1/fs]
    std::vector<double> eta_t_;     ///< Atom-NHC positions
    std::vector<double> eta_b_dot_; ///< Baro-NHC momenta [1/fs]
    std::vector<double> eta_b_;     ///< Baro-NHC positions
    /// @brief Per-axis box log-length momenta `ε̇_{x,y,z}` [1/fs] —
    /// LAMMPS `omega_dot[0..2]`. An axis with `couple_axis_[α]==false`
    /// stays exactly 0. For the all-axes-coupled case all three entries
    /// are equal and the integrator reduces to the isotropic scheme.
    std::array<double, 3> eps_dot_ = {0.0, 0.0, 0.0};

    // Cached global kinetic energy carried between phases
    double KE_global_ = 0.0; ///< 0.5 · Σ m·v² (global, eV)

    // Helpers --------------------------------------------------------
    double compute_global_KE(cpu::Context& runtime, const cpu::Frame& f,
                             int n) const;
    /// @brief Per-axis kinetic energy `{KE_x, KE_y, KE_z}` [eV] from
    ///        the current velocities (MPI-reduced). Each `KE_α =
    ///        ½·Σ m·v_α²`; the trace `KE_x+KE_y+KE_z` equals the global
    ///        kinetic energy. Used by the anisotropic barostat so each
    ///        axis's driving pressure carries its own kinetic diagonal,
    ///        which is what keeps the per-axis Trotter split symplectic.
    std::array<double, 3> compute_axis_KE(const cpu::LaunchContext& ctx) const;
    /// @brief Interpolate the live thermostat setpoint for `step`,
    ///        mirroring LAMMPS `fix_nh.cpp::compute_temp_target()`.
    ///        Updates `T_live_` and `kT_`.
    void compute_temp_target(BigInt step);
    void nhc_atoms_half(const cpu::LaunchContext& ctx, double half_dt);
    void nhc_baro_half(double half_dt);
    void update_eps_dot(const cpu::LaunchContext& ctx, double half_dt);
    void scale_v_by_baro(const cpu::LaunchContext& ctx, double half_dt);
    /// @param drift With no barostat, the innermost drift step: `nve_x`
    ///        follows in the same sweep. Zero for the kick alone.
    void kick_v_by_force(const cpu::LaunchContext& ctx, double half_dt,
                         double drift = 0.0);
    /// @brief `FixNH::nve_x` inside the two half `remap`s: the barostat's
    ///        drift (without one, `kick_v_by_force` drifts).
    /// @param dt Drift step: the run step, or the innermost rRESPA step.
    void propagate_x_and_box(const cpu::LaunchContext& ctx, double dt);
    /// @brief The conserved MTK extended Hamiltonian — written to
    /// `frame.conserved` each step so `Thermo` can log it and a flat
    /// trace can confirm the integrator is symplectic.
    double extended_hamiltonian(const cpu::LaunchContext& ctx) const;
};

} // namespace md
} // namespace cpu
} // namespace ATV
