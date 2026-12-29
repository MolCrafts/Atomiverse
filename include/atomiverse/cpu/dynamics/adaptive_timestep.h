/// @file cpu/dynamics/adaptive_timestep.h
/// @brief Displacement and work limits on the next Verlet interval.
#pragma once

#include <optional>
#include <vector>

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{
class VelocityVerlet;

/// @brief End-of-step selector owned and scheduled by MD.
class AdaptiveTimestep final : public Component
{
  public:
    [[nodiscard]] std::string name() const override { return "adaptive_timestep"; }
    [[nodiscard]] int frequency() const override { return every_; }
    [[nodiscard]] int frequency_phase() const override { return every_ - 1; }
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    void launch(const LaunchContext& ctx) override { select_(ctx, ctx.step + 1); }

  private:
    friend class MD;
    AdaptiveTimestep(double xmax, int every, std::optional<double> tmin, std::optional<double> tmax,
                     std::optional<double> emax, std::optional<int> group_mask);
    void select_(const LaunchContext& ctx, BigInt completed);

    double xmax_;
    int every_;
    std::optional<double> tmin_, tmax_, emax_;
    std::optional<int> group_mask_;
    VelocityVerlet* verlet_ = nullptr;
    std::vector<TimestepConsumer*> consumers_;
};
} // namespace ATV::cpu::md
