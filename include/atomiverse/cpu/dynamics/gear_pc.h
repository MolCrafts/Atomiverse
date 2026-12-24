/// @file cpu/dynamics/gear_pc.h
/// @brief Fifth-order Gear predictor–corrector integrator with optional
///        Gaussian kinetic or configurational Nosé–Hoover thermostats (CPU).
///
/// Replaces `VelocityVerlet`. The thermostat is inside the step (it changes
/// the equations of motion), so do not add `NoseHoover`, `Langevin` or any
/// other thermostat beside it.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/curvature_protocol.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/dynamics/configurational_temperature.h"
#include "atomiverse/cpu/dynamics/gauss_thermostat.h"
#include "atomiverse/cpu/dynamics/internal/gauss_constraint.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Six-value Gear predictor–corrector on the first-order equations of
///        motion \(\dot r = v\), \(\dot v = F/m - \alpha w\).
///
/// Each Cartesian position and velocity component carries a scaled Nordsieck
/// vector through its fifth derivative (`core/gear_pc.h`). The step is
///  - `initial_integrate`: predict every vector (positions and velocities
///    in the frame are the predicted values afterwards);
///  - `force`: the forces at the predicted positions (one evaluation per
///    step);
///  - `final_integrate`: evaluate the right-hand side at the predicted state
///    and correct with Gear's first-order coefficients.
///
/// Without a thermostat this is adiabatic (Petravic & Delhommelle eq. 8 with
/// \(\alpha = 0\)): an external field such as `FixEfield` heats the system.
/// With a `GaussThermostat` the multiplier \(\alpha\) of
/// `internal::GaussConstraint` is evaluated from the predicted velocities
/// and the total force, and after each corrector the constrained kinetic
/// energy is restored exactly by scaling the peculiar velocities (the
/// nearest point on the constraint surface in the mass metric). The relative
/// correction that took, `constraint_drift()`, is the integrator's own
/// truncation error and stays at round-off-to-\(O(h^6)\) level; the first
/// step also moves the initial velocities onto the constraint surface.
///
/// With a `ConfigurationalThermostat` the multiplier enters the POSITION
/// equation, the configurational Nosé–Hoover thermostat of C. Braga and
/// K. P. Travis, J. Chem. Phys. 123, 134101 (2005):
/// \(\dot r_i = v_i + \xi F_i\),
/// \(\dot\xi = (\sum_i |F_i|^2 - k_B T_0 \sum_i \nabla_i^2 U)/Q\), with
/// \(F_i = -\nabla_i U\) the interaction force and the Laplacian from
/// `CurvatureAssembly` at the predicted positions (every force term of the
/// run must be a `CurvatureSource` or an `ExternalDrive`). \(\xi\)
/// starts at 0 and is integrated by the same Gear law. Only the sums enter
/// \(\dot\xi\), never their ratio, so an instantaneous \(\sum\nabla^2 U
/// \le 0\) is an ordinary state of the run (see `ConfigurationalThermostat`).
///
/// **Start-up.** The first launch after `build()` (or after the caller
/// changed positions, velocities or the cell between runs) sets
/// \(z_1 = h\,\dot y\) for every variable, \(z_2 = \tfrac{h^2}{2}\ddot r\)
/// for positions, and the remaining derivatives (which need force
/// derivatives) to zero, the customary Gear start. The method is sixth-order
/// accurate from an exact start; this start leaves a one-time transient that
/// persists as an \(O(h^2)\) offset of the trajectory (a harmonic oscillator
/// shows it), harmless for steady-state averages started from an
/// equilibrated state.
///
/// **Step size.** The predictor–corrector map is stable on a harmonic mode
/// of angular frequency \(\omega\) only for \(\omega h < 0.114\) (its
/// spectral radius exceeds 1 beyond; 1.25 at \(\omega h = 0.2\)), a much
/// smaller interval than velocity Verlet's \(\omega h < 2\). For a
/// Tosi–Fumi NaCl melt at 1500 K the paper's 1 fs runs (T_CONF of a
/// Gauss-isokinetic run stays at the target), while 2 fs diverges within
/// 200 steps on the stiff Born contacts.
///
/// **Bookkeeping.** The Nordsieck history (30 doubles per atom) follows the
/// atoms by tag, so spatial sorting may reorder rows between steps. The
/// integrator needs every atom on the rank (`requires_full_frame`), and it
/// refuses holonomic constraints (the Gauss geometry assumes
/// \(N_\mathrm{dof} = 3N-3\) for the unconstrained system). The forces at
/// the corrected positions are never evaluated: thermo output at
/// `end_of_step` pairs corrected velocities with the forces and energy of
/// the predicted positions, as in every Gear predictor–corrector.
class GearPC : public cpu::Integrator,
               public cpu::TimestepProvider,
               public cpu::CurvatureConsumer {
  public:
    /// @brief Adiabatic Gear PC.
    /// @param dt_fs Timestep in the run's time unit (ps for `metal`; > 0).
    explicit GearPC(double dt_fs);

    /// @brief Gear PC with a Gaussian kinetic thermostat.
    /// @param dt_fs      Timestep in the run's time unit (> 0).
    /// @param thermostat Constrained temperature and its geometry.
    GearPC(double dt_fs, GaussThermostat thermostat);

    /// @brief Gear PC with the configurational Nosé–Hoover thermostat.
    /// @param dt_fs      Timestep in the run's time unit (> 0).
    /// @param thermostat Target \(T_0\) and feedback constant `Q`.
    GearPC(double dt_fs, ConfigurationalThermostat thermostat);

    std::string name() const override { return "gear_pc"; }
    const cpu::TimestepProvider* as_timestep_provider() const override {
        return this;
    }
    double timestep() const override { return dt_; }
    bool requires_full_frame() const override { return true; }
    CurvatureConsumer* as_curvature_consumer() override {
        return configurational_ ? this : nullptr;
    }
    void set_curvature_terms(std::vector<CurvatureSource*> sources,
                             std::vector<const ExternalDrive*> drives) override;

    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }

    /// @brief Positions, velocities or the cell changed between runs: the
    ///        history no longer describes the trajectory, so the next step
    ///        starts afresh.
    void invalidate_inputs(InputChange changes,
                           const BuildContext& ctx) override;

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Relative correction \(|K_w/K_0 - 1|\) the last Gaussian
    ///        projection removed (0 without a Gaussian thermostat).
    double constraint_drift() const { return drift_; }

    /// @brief Gaussian multiplier \(\alpha\) [1/time] at the last corrector.
    double gauss_multiplier() const { return alpha_; }

    /// @brief Configurational thermostat variable \(\xi\)
    ///        [length²/(energy·time)] after the last corrector.
    double xi() const { return xi_[0]; }

    /// @brief \(T_{C1}\) [K] at the last evaluated (predicted) state.
    double configurational_temperature() const { return t_c1_; }

  private:
    void start_(const cpu::LaunchContext& ctx);
    void follow_rows_(const cpu::LaunchContext& ctx);
    void load_state_(const cpu::LaunchContext& ctx);
    void rates_(const cpu::LaunchContext& ctx);
    void project_(const cpu::LaunchContext& ctx);
    void predict_(const cpu::LaunchContext& ctx);
    void correct_(const cpu::LaunchContext& ctx);
    double* hist_(int var, int k) {
        return hist_store_.data() + (5 * var + (k - 1)) * n_;
    }

    double dt_;
    std::optional<GaussThermostat> gauss_;
    internal::GaussConstraint constraint_;
    double k0_twice_ = 0.0; ///< target Σ m w² [mass·velocity²]
    std::optional<ConfigurationalThermostat> configurational_;
    CurvatureAssembly assembly_;
    double xi_[6] = {0, 0, 0, 0, 0, 0}; ///< Nordsieck vector of ξ
    double xi_rate_ = 0.0;              ///< ξ̇ at the last evaluation
    double t_c1_ = 0.0;

    bool started_ = false;
    int n_ = 0;
    std::vector<double> hist_store_; ///< z1..z5 of x y z vx vy vz, 30·n
    std::vector<TagInt> row_tag_;    ///< tag of each history row
    std::vector<double> state_;      ///< x y z vx vy vz of the frame, 6·n
    std::vector<double> mass_;       ///< per row [mass]
    std::vector<double> rate_;       ///< ẋ ẏ ż v̇x v̇y v̇z, 6·n
    std::vector<double> w_;          ///< peculiar velocities, 3·n

    double drift_ = 0.0;
    double alpha_ = 0.0;
};

} // namespace md
} // namespace cpu
} // namespace ATV
