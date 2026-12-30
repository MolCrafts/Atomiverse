/// @file cpu/minimize/fire.h
/// @brief minimizer::FIRE — Bitzek FIRE 1.0 Optimizer for Minimize.
///
/// Fast Inertial Relaxation Engine (unit mass, symplectic Euler, no line
/// search). Pluggable alternative to `LBFGS` / `CG` on
/// `cpu::minimizer::Minimize`. Publishes `ConvergenceMetrics`; never
/// declares convergence (`ForceConverged` judges).
///
/// Private pseudo-velocity is component-owned — Frame `kAtom_v*` is never
/// written. MPI/DD: owned-row loops + `global_sum`/`global_max`; migration
/// generation bump restarts inertial state (like CG).
///
/// References:
///   Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006),
///     DOI 10.1103/PhysRevLett.97.170201
///   Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020),
///     DOI 10.1016/j.commatsci.2020.109584 (FIRE 2.0 context; not this class)
#pragma once
#include "atomiverse/cpu/frame/internal/search_axes.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/optimization_record.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/optimizer.h"

namespace ATV::cpu::minimizer
{

/// @brief Bitzek FIRE 1.0 geometry Optimizer (unit mass).
///
/// The defaults are those of FIRE 1.0. The setters act from the next `build()`.
///
/// The pseudo-timestep is not a time in the run's units: the update is
/// unit-mass with no unit factor (`v += dt·F`, `Δx = dt·v`), so `dt²` is a
/// length per force in the run's units.
class FIRE : public cpu::Optimizer
{
  public:
    /// @brief Construct with the FIRE 1.0 defaults.
    FIRE() = default;

    /// @brief Choose the pseudo-timestep range.
    /// @param dt0 Initial pseudo-timestep (dt²: length/force, > 0, default 0.1).
    /// @param dt_max Largest pseudo-timestep (≥ dt0); empty is 10 dt0, as Bitzek et al. advise.
    /// @throws std::invalid_argument when a value is out of range.
    void set_timestep(double dt0, std::optional<double> dt_max = {});
    /// @brief Choose how the pseudo-timestep follows the power P = F·v.
    /// @param n_min Steps with P > 0 before it grows (≥ 0, default 5).
    /// @param f_inc Growth factor while accelerating (≥ 1).
    /// @param f_dec Shrink factor when P ≤ 0 (in (0, 1)).
    /// @throws std::invalid_argument when a value is out of range.
    void set_acceleration(int n_min, double f_inc = 1.1, double f_dec = 0.5);
    /// @brief Choose how strongly the velocity turns to the force direction.
    /// @param alpha0 Initial mixing fraction (in [0, 1], default 0.1).
    /// @param f_alpha Decay factor of the fraction while accelerating (in (0, 1]).
    /// @throws std::invalid_argument when a value is out of range.
    void set_velocity_mixing(double alpha0, double f_alpha = 0.99);
    /// @brief Limit the displacement of an atom in one step.
    /// @param max_step Largest |Δx| [length] (> 0, default 0.2); empty is no limit.
    /// @throws std::invalid_argument when the value is out of range.
    void set_max_step(std::optional<double> max_step);

    /// @return Initial pseudo-timestep (dt²: length/force).
    [[nodiscard]] double dt0() const { return dt0_; }
    /// @return Largest pseudo-timestep (dt²: length/force).
    [[nodiscard]] double dt_max() const { return dt_max_.value_or(10 * dt0_); }
    /// @return Steps with P > 0 before the pseudo-timestep grows.
    [[nodiscard]] int n_min() const { return n_min_; }
    /// @return Growth factor of the pseudo-timestep.
    [[nodiscard]] double f_inc() const { return f_inc_; }
    /// @return Shrink factor of the pseudo-timestep.
    [[nodiscard]] double f_dec() const { return f_dec_; }
    /// @return Initial mixing fraction.
    [[nodiscard]] double alpha0() const { return alpha0_; }
    /// @return Decay factor of the mixing fraction.
    [[nodiscard]] double f_alpha() const { return f_alpha_; }
    /// @return Largest |Δx| of an atom per step [length], empty without a limit.
    [[nodiscard]] std::optional<double> max_step() const { return max_step_; }

    [[nodiscard]] std::string name() const override { return "fire"; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::minimizer::Phase::search_direction, 0),
                ATV::make_binding(ATV::minimizer::Phase::convergence_check, 0)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Latest published max force magnitude [eV/Å].
    [[nodiscard]] double max_force() const { return max_force_; }

    /// @brief Per-step diagnostic records (energy, forces, displacements).
    [[nodiscard]] const std::vector<ATV::minimizer::OptRecord>& trace() const { return trace_; }

  private:
    double dt0_ = 0.1;
    std::optional<double> dt_max_;
    int n_min_ = 5;
    double f_inc_ = 1.1;
    double f_dec_ = 0.5;
    double alpha0_ = 0.1;
    double f_alpha_ = 0.99;
    std::optional<double> max_step_ = 0.2;

    cpu::internal::SearchAxes mask_;
    // Runtime FIRE state (reset in build / on migration).
    double dt_ = 0.1;    ///< Current pseudo-timestep (dt²: length/force).
    double alpha_ = 0.1; ///< Current mixing α (dimensionless).
    int n_pos_ = 0;      ///< Consecutive steps with P > 0.
    BigInt step_ = 0;    ///< Completed search_direction count.

    std::vector<double> v_;      ///< Private pseudo-velocity (dt·F), 3N.
    std::vector<double> x_prev_; ///< Geometry at previous step [Å], 3N.
    bool has_prev_ = false;
    bool x_prev_valid_ = false;
    std::uint64_t last_generation_ = ~std::uint64_t{0};

    double max_force_ = 0;
    double energy_prev_ = 0;
    std::vector<ATV::minimizer::OptRecord> trace_;
};

} // namespace ATV::cpu::minimizer
