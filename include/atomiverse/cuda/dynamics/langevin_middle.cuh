/// @file cuda/dynamics/langevin_middle.cuh
/// @brief Langevin dynamics in the middle discretization (Zhang, Liu, Yan,
///        Tuckerman and Liu, J. Phys. Chem. A 123, 6056 (2019)).
///
/// One step is a full kick, half a drift, the exact Ornstein-Uhlenbeck update of
/// the velocity, and the other half of the drift:
///
///   v ← v + Δt F(r)/m                       (previous final_integrate)
///   r ← r + (Δt/2) v
///   v ← e^{−γΔt} v + √(1 − e^{−2γΔt}) √(k_B T/m) ξ,   ξ ~ N(0, 1)
///   r ← r + (Δt/2) v
///
/// Configurations are sampled far more accurately at a large step than with a
/// friction force added to velocity Verlet.
#pragma once

#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda::md
{

/// @brief Middle-scheme Langevin integrator and thermostat in one component.
///
/// The drift and the velocity update run at `initial_integrate`, the kick at
/// `final_integrate`, where constraint components remove the velocity along
/// their bonds right after it; they correct positions at `post_integrate`. So
/// `FixSettle` and `FixRattle` work with it as with `VelocityVerlet`, and no other
/// thermostat is registered.
///
/// The velocities on the Frame are those after the kick, half a step ahead of
/// the positions. Their kinetic energy is the one to compare with the set
/// temperature. A run starts with the drift: the first step uses the given
/// velocities as they are.
///
/// Noise is keyed by seed, atom tag and step in its own Philox counter window.
/// So the normals of the next step can be drawn beside the forces of this one
/// (`prepare_next_step`); they are the same numbers wherever they are drawn.
class LangevinMiddle : public cuda::Integrator, public cuda::TimestepProvider
{
  public:
    /// @param dt Timestep [run time units], > 0.
    /// @param temperature Bath temperature [K], >= 0.
    /// @param damp Damping time 1/γ [run time units], > 0.
    /// @param seed Seed of the noise.
    /// @throws std::invalid_argument on a value outside these ranges.
    LangevinMiddle(double dt, double temperature, double damp, std::uint32_t seed);
    ~LangevinMiddle() override;
    LangevinMiddle(LangevinMiddle&&) noexcept;
    LangevinMiddle& operator=(LangevinMiddle&&) noexcept;

    [[nodiscard]] const cuda::TimestepProvider* as_timestep_provider() const override { return this; }
    /// @return The constructor `dt` [run time units].
    [[nodiscard]] double timestep() const override { return dt_; }
    [[nodiscard]] std::string name() const override { return "langevin_middle"; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] KineticAccess kinetic_access() const override { return KineticAccess::none; }
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }

    /// @brief Refuse atoms without a usable mass before the upload.
    /// @throws std::invalid_argument naming the first offending atom.
    void check_frame(const cpu::Frame& frame, int massless_sites) const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    [[nodiscard]] bool prepares_next_step() const override { return prepared_ != nullptr; }
    void prepare_next_step(const LaunchContext& ctx) override;
    [[nodiscard]] std::size_t memory_bytes() const override;

  private:
    struct Prepared;
    double dt_;
    double temperature_;
    double damp_;
    std::uint32_t seed_;
    std::unique_ptr<Prepared> prepared_; ///< Normals of the next step; null before `build`.
};

} // namespace ATV::cuda::md
