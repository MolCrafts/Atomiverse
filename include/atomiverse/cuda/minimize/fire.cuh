/// @file cuda/minimize/fire.cuh
/// @brief Unit-mass FIRE 1.0 for the CUDA Minimize driver.
#pragma once

#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"

#include <optional>

namespace ATV::cuda::minimizer
{
namespace internal
{
struct FireState;
}

/// @brief Bitzek FIRE 1.0 with private pseudo-velocities and device-side mixing.
/// The setters act from the next build. The driver judges
/// convergence from the shared ConvCheck measurements.
class FIRE : public Optimizer
{
  public:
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

    /// @brief Identify this optimizer.
    /// @return "fire".
    [[nodiscard]] std::string name() const override { return "fire"; }

    /// @brief Register the move and metric phases.
    /// @return Bindings in the Minimize loop.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::minimizer::Phase::search_direction, 0),
                ATV::make_binding(ATV::minimizer::Phase::convergence_check, 0)};
    }

    /// @brief Reset inertia and allocate scratch.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;
    /// @brief Move atoms or publish metrics for the completed move.
    /// @param ctx Bound phase, frame and runtime services.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release optimizer storage.
    /// @param ctx Frame and runtime services.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Read the latest convergence measurement.
    /// @return Maximum atom force magnitude [eV/Å].
    [[nodiscard]] double max_force() const { return conv_.max_force(); }

  private:
    double dt0_ = 0.1;
    std::optional<double> dt_max_;
    int n_min_ = 5;
    double f_inc_ = 1.1;
    double f_dec_ = 0.5;
    double alpha0_ = 0.1;
    double f_alpha_ = 0.99;
    std::optional<double> max_step_ = 0.2;

    mixed_t* velocity_ = nullptr;
    mixed_t* previous_ = nullptr;
    internal::FireState* state_ = nullptr;
    BigInt step_ = 0;
    ConvCheck conv_;
    std::vector<ATV::minimizer::OptRecord> history_;
};
} // namespace ATV::cuda::minimizer
