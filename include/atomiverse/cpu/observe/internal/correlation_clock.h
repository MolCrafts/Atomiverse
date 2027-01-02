/// @file cpu/observe/internal/correlation_clock.h
/// @brief Shared fixed sampling interval for the MSD and VACF accumulators.
#pragma once

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV::cpu::internal
{
class CorrelationClock final : public TimestepConsumer
{
  public:
    /// @param interval Time between captured frames [run time units].
    /// @param frequency Capture cadence [steps], zero for every step.
    CorrelationClock(double interval, int frequency)
        : declared_interval_(interval), interval_(interval), frequency_(frequency)
    {
        if (!std::isfinite(interval) || interval <= 0)
            throw std::invalid_argument("correlator dt (time between captured frames) must be finite and positive");
    }

    [[nodiscard]] int frequency() const { return frequency_; }
    [[nodiscard]] int stride() const { return std::max(1, frequency_); }
    [[nodiscard]] double interval() const { return interval_; }

    [[nodiscard]] bool timestep_required() const override { return true; }
    [[nodiscard]] bool supports_adaptive_timestep() const override { return false; }

    void set_timestep(double dt) override
    {
        const double expected = dt * stride();
        // Allow rounding of a decimal interval and of the product (e.g. 0.3 vs 3 * 0.1).
        // Pass the product to the accumulator so every lag uses the integrator's clock.
        if (!std::isfinite(expected) || expected <= 0 ||
            std::abs(declared_interval_ - expected) > 2 * std::numeric_limits<double>::epsilon() * expected)
        {
            throw std::invalid_argument(std::format("correlator dt {} must equal timestep {} times capture stride {} "
                                                    "({} in run time units)",
                                                    declared_interval_, dt, stride(), expected));
        }
        interval_ = expected;
    }

  private:
    // A rounded product from an earlier negotiation must not move the acceptance bounds.
    double declared_interval_;
    double interval_;
    int frequency_;
};
} // namespace ATV::cpu::internal
