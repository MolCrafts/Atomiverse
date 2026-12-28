/// @file cuda/minimize/fire.cuh
/// @brief Unit-mass FIRE 1.0 for the CUDA Minimize driver.
#pragma once

#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"

namespace ATV::cuda::minimizer
{
namespace internal
{
struct FireState;
}

/// @brief Bitzek FIRE 1.0 with private pseudo-velocities and device-side mixing.
/// Configure the parameters before building Minimize. The driver judges
/// convergence from the shared ConvCheck measurements.
class FIRE : public Optimizer
{
  public:
    double dt0 = 0.1;      ///< Initial pseudo-timestep [fs].
    double dt_max = 1.0;   ///< Upper pseudo-timestep bound [fs].
    int n_min = 5;         ///< Positive-power moves before acceleration.
    double f_inc = 1.1;    ///< Timestep growth factor.
    double f_dec = 0.5;    ///< Timestep reduction factor.
    double alpha0 = 0.1;   ///< Initial mixing fraction.
    double f_alpha = 0.99; ///< Mixing decay factor.
    double max_step = 0.2; ///< Per-atom displacement cap [Å], disabled if ≤ 0.

    /// @brief Identify this optimizer.
    /// @return "fire".
    std::string name() const override { return "fire"; }

    /// @brief Register the move and metric phases.
    /// @return Bindings in the Minimize loop.
    std::vector<DefaultBinding> default_bindings() const override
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
    double max_force() const { return conv_.max_force(); }

  private:
    mixed_t* velocity_ = nullptr;
    mixed_t* previous_ = nullptr;
    internal::FireState* state_ = nullptr;
    BigInt step_ = 0;
    ConvCheck conv_;
    std::vector<ATV::minimizer::OptRecord> history_;
};
} // namespace ATV::cuda::minimizer
