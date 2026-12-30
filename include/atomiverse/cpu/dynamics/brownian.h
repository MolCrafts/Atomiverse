/// @file cpu/dynamics/brownian.h
/// @brief Overdamped Brownian dynamics Integrator (CPU).
///
///   r ← r + (D / kT) F Δt + √(2 D Δt) ξ,  ξ ~ N(0,1)
///
/// Free particle (F=0): Einstein ⟨r²⟩ = 6 D t in 3D.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV::cpu::md
{

/// @brief Overdamped Brownian dynamics integrator.
class Brownian : public cpu::Integrator, public cpu::TimestepProvider
{
  public:
    /// @brief Advance positions with Gaussian noise and force drift.
    /// @param dt Timestep [run time].
    /// @param D Diffusion constant [length²/time].
    /// @param temperature Temperature [run temperature] (for force drift term).
    /// @param seed RNG seed.
    Brownian(double dt, double D, double temperature = 300.0, std::uint64_t seed = 1);

    [[nodiscard]] std::string name() const override { return "brownian"; }
    [[nodiscard]] const cpu::TimestepProvider* as_timestep_provider() const override { return this; }
    /// @brief Published nuclear timestep [run time] (the constructor `dt`).
    [[nodiscard]] double timestep() const override { return dt_; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // Single-phase move at initial_integrate; final_integrate is no-op.
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }

    void launch(const cpu::LaunchContext& ctx) override;

    /// @return Diffusion coefficient in run length²/time.
    [[nodiscard]] double D() const { return D_; }
    /// @return Step length in run time units.
    [[nodiscard]] double dt() const { return dt_; }
    /// @brief Temperature used for force drift.
    /// @return Temperature in run units.
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @brief Seed of the tag- and step-indexed Gaussian stream.
    /// @return The full 64-bit seed.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }

  private:
    double dt_;
    double D_;
    double temperature_;
    std::uint64_t seed_;
};

} // namespace ATV::cpu::md
