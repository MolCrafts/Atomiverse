/// @file cpu/dynamics/nose_hoover_nh.h
/// @brief CPU Nosé-Hoover-chain integrator (Martyna-Tobias-Klein): NPT
///        (thermostat and barostat, optional temperature ramp), NPH (barostat
///        only) or NVT (thermostat only); the barostat isotropic or per-axis.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV::cpu::md
{

/// @brief Martyna-Tobias-Klein integrator with Nosé-Hoover chains.
///
/// With `tau_T > 0` and `tau_P > 0` it samples NPT. With `tau_T == 0` there is
/// no atom thermostat (NPH): the barostat and its chain run unchanged, and
/// their masses use the reference temperature t0 — `T_target` when positive,
/// otherwise the temperature at the first build (default). t0 is fixed at the
/// first build and kept across runs; without a thermostat `T_stop` must stay
/// unset. With `tau_P == 0` there is no barostat (NVT): the atom chain, kicks
/// and drift run unchanged; the box, the barostat chain and the virial are not
/// touched. Additional links damp oscillations in the innermost thermostat
/// momentum of each active chain.
///
/// Algorithm (Tuckerman 2006, *J. Phys. A* 39, 5629; Shinoda 2004,
/// *Phys. Rev. B* 69, 134103):
///
/// Trotter splitting per timestep `dt`. The outer-NHC pair runs
/// baro-then-atoms on the front half and atoms-then-baro on the back half —
/// required for a symmetric Trotter step:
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
/// with `P_internal = (σ_xx + σ_yy + σ_zz) / (3V)`, positive when compressive.
/// `P_target` has the same sign, as has every other pressure component of the
/// project, for example `cpu::md::Barostat` (Berendsen).
/// For isotropic NPH, P3 uses the live pressure and the KE measured at
/// setup or P9 of the previous step. An external Berendsen bath acts after
/// P11. Its rescaling affects the next pressure, while the MTK correction
/// retains the pre-bath KE. P9 uses the current KE for both terms.
///
/// Phase distribution:
///
///   * `initial_integrate @ 0`  -- steps P1 through P6
///   * `final_integrate   @ 0`  -- step  P7
///   * `end_of_step      @ -40` (-48 for isotropic NPH) -- steps P8 through P11
///                                 (after `Reduce @ -50` so
///                                  pressure & KE are global)
///
/// ── Anisotropic per-axis barostat ──────────────────
/// `couple_axis` (`std::array<bool,3>`, default `{true,true,true}`)
/// selects which of x, y, z are barostatted. The barostat momentum is a
/// per-axis vector `ε̇_α` (member `eps_dot_`). For each active axis α the
/// driving force is the MTK per-axis form
///
///     G_{ε,α} = [V·(P_α − P_target) + 2·KE_active/(pdim·N_atoms)] / axis_mass
///
/// Each enabled axis uses the corresponding coupled pressure. Disabled
/// axes keep their initial edge length.
///
/// ── Couple xy + constant surface tension ─
///
/// `set_couple_xy(true)` couples x and y: average the lateral stresses
/// \f$(P_{xx}+P_{yy})/2\f$, keep \f$\dot\varepsilon_x=\dot\varepsilon_y\f$, and
/// leave \f$z\f$ independent (no full-ISO three-axis pressure average).
///
/// `set_surface_tension(γ, n_surf)` enables couple-xy and the constant
/// surface-tension (NPγT) lateral target
///
///     P_⊥(t) = P_target − n_surf · γ / L_z(t),   P_z = P_target
///
/// with \f$γ\f$ in eV/Å² and \f$P\f$ in eV/Å³. Instantaneous planar
/// \f$\gamma_\mathrm{inst} = L_z/2 · (P_{zz} - (P_{xx}+P_{yy})/2)\f$.
///
/// ── Continuous temperature ramp ────────────────────
///
/// `T_stop` enables a linear thermostat
/// setpoint ramp. With the run span `[nfirst, nlast]` supplied via
/// `set_run_span()`, the live setpoint each step is
///
///     delta    = (step − nfirst) / (nlast − nfirst)   ∈ [0,1]
///     T_target = T_start + delta·(T_stop − T_start)
///
/// With `T_stop == T_target` (the default) the setpoint is constant.
///
/// Replaces `VelocityVerlet`. A separate thermostat requires NPH and
/// a separate barostat requires NVT. Alongside `KineticEnergy` this component
/// rewrites `frame.kinetic` after the second NHC update so any thermo
/// output bound at `end_of_step @ > -40` reads the post-NPT value.
class NoseHooverNH : public cpu::Integrator, public cpu::TimestepProvider
{
  public:
    /// @brief Construct the integrator (parameters assigned immediately).
    /// @param T_target Target temperature [run temperature units] (also ramp
    ///                 start). With `tau_T == 0`: the barostat reference
    ///                 temperature; <= 0 takes the starting temperature.
    /// @param tau_T Thermostat coupling time [run time units]; 0 turns the atom
    ///              thermostat off (NPH).
    /// @param P_target Target pressure [style pressure] (positive compressive).
    /// @param tau_P Barostat coupling time [run time units]; 0 turns the
    ///              barostat off (NVT).
    /// @param dt Timestep [run time units].
    /// @param drag Empirical NHC drag; 0 disables.
    /// @param mtchain Atom-NHC chain length (default 3).
    /// @param mpchain Baro-NHC chain length (default 3).
    /// @param couple_axis Per-axis barostat enable {x,y,z}.
    /// @param T_stop Ramp end T [run temperature units]. Constant setpoint when absent.
    NoseHooverNH(double T_target, double tau_T, double P_target, double tau_P, double dt, double drag = 0.0,
                 int mtchain = 3, int mpchain = 3, std::array<bool, 3> couple_axis = {true, true, true},
                 std::optional<double> T_stop = {});

    /// @brief Set the temperature-ramp run span `[nfirst, nlast]` (in MD step
    ///        indices), captured at run setup.
    ///
    /// Must be called before the driver's `run()` if a ramp
    /// (`T_stop != T_target`) is configured. With the default span
    /// (`nlast <= nfirst`) the ramp `delta` is pinned to 0, so the
    /// setpoint stays at `T_target` — a no-op, consistent with the
    /// `T_stop == T_target` default.
    ///
    /// @param nfirst First MD step index of the run.
    /// @param nlast  Last MD step index of the run.
    void set_run_span(std::int64_t nfirst, std::int64_t nlast)
    {
        if (nlast < nfirst)
            throw std::invalid_argument("NoseHooverNH: the run span needs nlast >= nfirst");
        nfirst_ = nfirst;
        nlast_ = nlast;
    }

    /// @brief Enable x-y coupling (lockstep \f$L_x,L_y\f$).
    /// With MD::set_integrator_ref, the coupling at setup determines the
    /// default order. Turning xy coupling off for three-axis NPH places
    /// the pressure update before Berendsen, without re-registering.
    /// @param on When true, average lateral pressures and force
    ///           \f$\dot\varepsilon_x=\dot\varepsilon_y\f$.
    void set_couple_xy(bool on) noexcept { couple_xy_ = on; }

    /// @brief Constant surface-tension target (implies couple xy).
    /// @param gamma Surface tension \f$\gamma\f$ [energy/length², style units:
    ///              eV/Å² metal, kcal/mol/Å² real]; P_⊥ = P_n − n γ/L_z with
    ///              P_n/nktv2p in energy/volume.
    /// @param n_surfaces Number of interfaces >= 1 (default 2 for a PBC slab).
    void set_surface_tension(double gamma, int n_surfaces = 2)
    {
        if (!std::isfinite(gamma))
            throw std::invalid_argument("NoseHooverNH: the surface tension must be finite");
        if (n_surfaces < 1)
            throw std::invalid_argument("NoseHooverNH: n_surfaces must be >= 1");
        gamma_ = gamma;
        n_surfaces_ = n_surfaces;
        couple_xy_ = true;
    }

    /// @brief Whether couple-xy lockstep is active.
    [[nodiscard]] bool couple_xy() const { return couple_xy_; }
    /// @brief Target surface tension [eV/Å²] (0 ⇒ no \f$P_\perp\f$ offset).
    [[nodiscard]] double surface_tension() const { return gamma_; }
    /// @brief Number of planar interfaces in the surface-tension formula.
    [[nodiscard]] int n_surfaces() const { return n_surfaces_; }

    /// @brief The barostat reads the virial; NVT does not.
    [[nodiscard]] bool requires_system_stress() const override { return barostat_; }
    [[nodiscard]] std::string name() const override { return "nose_hoover_nh"; }
    /// @brief rRESPA hooks (chains and barostat outermost, kicks on every
    ///        level, remap and drift innermost).
    [[nodiscard]] bool supports_respa() const override { return true; }
    /// @brief Whether the atom thermostat runs (`tau_T > 0`).
    /// @return True when temperature coupling is enabled.
    [[nodiscard]] bool thermostat() const { return thermostat_; }
    /// @brief Whether the barostat runs (`tau_P > 0`).
    /// @return True when pressure coupling is enabled.
    [[nodiscard]] bool barostat() const { return barostat_; }
    /// @brief Reference temperature [K]: the live setpoint with a
    ///        thermostat, else the barostat t0 (0 before the first build).
    /// @return Thermostat target or barostat reference temperature [run temperature units].
    [[nodiscard]] double reference_temperature() const { return thermostat_ ? T_live_ : t0_.value_or(0.0); }
    [[nodiscard]] const cpu::TimestepProvider* as_timestep_provider() const override { return this; }
    /// @brief Published nuclear timestep [run time units] (the constructor `dt`).
    [[nodiscard]] double timestep() const override { return dt_; }
    /// @brief Role tag — Integrator. Although this component subsumes
    /// VelocityVerlet + NoseHoover + Barostat in one Trotter splitting,
    /// only one structural role is exposed; the integrator role is the
    /// load-bearing one for `cpu::md::MD::validate_components()`.
    /* role via Integrator base */
    /// @brief Write-set: MTK: propagates x and v, and scales the cell.
    /// @brief Reads the virial `frame.stress` to compute the internal
    /// pressure feedback (the kinetic part is computed fresh from the
    /// current velocities).
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0),
                ATV::make_binding(ATV::md::Phase::end_of_step, isotropic_nph() ? -48 : -40)};
    }
    void build(const cpu::BuildContext& ctx) override;
    void initialize_forces(const cpu::LaunchContext& ctx) override
    {
        if (ctx.at(ATV::md::Phase::end_of_step))
        {
            KE_global_ = ctx.frame.meta.get(kKinetic);
            ctx.frame.meta.get(kConserved) = extended_hamiltonian(ctx);
        }
    }
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    double nktv2p_ = 1.0; ///< The run's nktv2p (pressure → energy/volume).
    // Configuration
    double T_target_; ///< Ramp start temperature [K].
    double T_stop_;   ///< Ramp end temperature [K].
    double tau_T_;
    /// @brief Whether atoms are thermostatted: false for `tau_T == 0` (NPH).
    bool thermostat_;
    /// @brief Whether the cell is barostatted: false for `tau_P == 0` (NVT).
    bool barostat_;
    std::optional<double> t0_; ///< NPH reference [run temperature units] after setup.
    double P_target_;
    double tau_P_;
    double dt_;
    double drag_;
    int mtchain_;
    int mpchain_;
    /// @brief Per-axis barostat enable flags `{x,y,z}`.
    std::array<bool, 3> couple_axis_;
    /// @brief Count of `true` entries in `couple_axis_`.
    int pdim_ = 3;
    /// @brief Number of independent strain rates, which the barostat chain
    /// thermostats: one when all three edges move together.
    [[nodiscard]] int strain_dof() const { return pdim_ == 3 && !couple_xy_ ? 1 : pdim_; }
    /// @brief x-y coupling: lockstep lateral edges + average
    /// \f$P_{xx},P_{yy}\f$.
    bool couple_xy_ = false;
    /// @brief Target surface tension [eV/Å²]; 0 disables the \f$P_\perp\f$ offset.
    double gamma_ = 0.0;
    /// @brief Surfaces in \f$\gamma\f$ formula (default 2 for one slab + PBC).
    int n_surfaces_ = 2;

    // Temperature-ramp run span.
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
    double reference_volume_ = 0.0; ///< Cell volume at setup.
    double axis_mass_ = 0.0;        ///< Barostat mass [eV·fs²]

    std::vector<double> eta_t_dotdot_, eta_b_dotdot_;

    // Extended-Lagrangian state (per-step)
    std::vector<double> eta_t_dot_; ///< Atom-NHC momenta [1 / run time unit]
    std::vector<double> eta_t_;     ///< Atom-NHC positions
    std::vector<double> eta_b_dot_; ///< Baro-NHC momenta [1 / run time unit]
    std::vector<double> eta_b_;     ///< Baro-NHC positions
    /// @brief Per-axis box log-length momenta `ε̇_{x,y,z}` [1 / run time unit]. An axis with
    /// `couple_axis_[α]==false` stays exactly 0. For the all-axes-coupled case
    /// all three entries are equal and the integrator reduces to the isotropic
    /// scheme.
    std::array<double, 3> eps_dot_ = {0.0, 0.0, 0.0};

    // Cached global kinetic energy carried between phases
    double KE_global_ = 0.0; ///< 0.5 · Σ m·v² (global, eV)

    // Helpers --------------------------------------------------------
    double compute_global_KE(cpu::Context& runtime, const cpu::Frame& f, int n) const;
    /// @brief Per-axis kinetic energy `{KE_x, KE_y, KE_z}` [eV] from
    ///        the current velocities (MPI-reduced). Each `KE_α =
    ///        ½·Σ m·v_α²`; the trace `KE_x+KE_y+KE_z` equals the global
    ///        kinetic energy. Used by the anisotropic barostat so each
    ///        axis's driving pressure carries its own kinetic diagonal,
    ///        which is what keeps the per-axis Trotter split symplectic.
    [[nodiscard]] std::array<double, 3> compute_axis_KE(const cpu::LaunchContext& ctx) const;
    /// @brief Interpolate the live thermostat setpoint for `step`. Updates
    ///        `T_live_` and `kT_`.
    void compute_temp_target(BigInt step);
    void nhc_atoms_half(const cpu::LaunchContext& ctx, double half_dt);
    void nhc_baro_half(double half_dt);
    void update_eps_dot(const cpu::LaunchContext& ctx, double half_dt, double mtk_kinetic);
    [[nodiscard]] bool isotropic_nph() const { return !thermostat_ && pdim_ == 3 && !couple_xy_; }
    void scale_v_by_baro(const cpu::LaunchContext& ctx, double half_dt);
    /// @param drift With no barostat, the innermost drift step: `nve_x`
    ///        follows in the same sweep. Zero for the kick alone.
    void kick_v_by_force(const cpu::LaunchContext& ctx, double half_dt, double drift = 0.0);
    /// @brief The barostat's drift, inside the two half remaps of the cell
    ///        (without one, `kick_v_by_force` drifts).
    /// @param dt Drift step: the run step, or the innermost rRESPA step.
    void propagate_x_and_box(const cpu::LaunchContext& ctx, double dt);
    /// @brief The conserved MTK extended Hamiltonian — written to
    /// `frame.conserved` each step so `Thermo` can log it and a flat
    /// trace can confirm the integrator is symplectic.
    [[nodiscard]] double extended_hamiltonian(const cpu::LaunchContext& ctx) const;
};

} // namespace ATV::cpu::md
