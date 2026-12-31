/// @file core/langevin.h
/// @brief Langevin timestep and force scheduling shared by CPU and CUDA.
#pragma once

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/respa.h"
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace ATV::md::internal
{

inline void validate_langevin_timestep(double dt)
{
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::invalid_argument("FixLangevin: timestep must be finite and positive");
}

inline void validate_langevin_damping(double damp)
{
    if (!(damp > 0.0) || !std::isfinite(damp))
        throw std::invalid_argument("FixLangevin: damp must be finite and > 0");
}

// Explicit on(phase) registration can bypass the thermostat binding.
template <class LaunchContext>
void validate_langevin_level(const LaunchContext& ctx)
{
    const auto& md = ctx.runtime.md;
    if (md.respa && (!ctx.at(Phase::post_force) || md.respa_level != md.respa->outermost()))
        throw std::invalid_argument("fix_langevin requires outermost post_force under run_style respa");
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_LANGEVIN_HD __host__ __device__
#else
#define ATV_LANGEVIN_HD
#endif

// Setup replays the preceding completed step. At step zero, unsigned
// wraparound reserves a distinct draw before the first production kick.
ATV_LANGEVIN_HD inline std::uint64_t langevin_counter(BigInt step, bool setup)
{
    return static_cast<std::uint64_t>(step) - static_cast<std::uint64_t>(setup);
}

// Pass the same ramp by value to the kernel that the host uses for T_target().
class LangevinRamp
{
  public:
    // Without a stop temperature the setpoint is constant.
    LangevinRamp(double start, std::optional<double> stop) : start_(start), stop_(stop.value_or(start))
    {
        if (!(start_ >= 0.0) || !std::isfinite(start_) || !(stop_ >= 0.0) || !std::isfinite(stop_))
            throw std::invalid_argument("FixLangevin: T_start and T_stop must be finite and >= 0");
    }

    void set_run_span(BigInt first, BigInt last)
    {
        first_ = first;
        last_ = last;
    }

    [[nodiscard]] ATV_LANGEVIN_HD double target(BigInt step, bool setup) const
    {
        // Verlet and rRESPA increment ntimestep before integration. Advance
        // only the production setpoint, leaving the random stream unchanged.
        if (!setup && step < last_)
            ++step;
        return ramp_target(start_, stop_, step, first_, last_);
    }

  private:
    double start_, stop_;
    BigInt first_ = 0, last_ = 0;
};

#undef ATV_LANGEVIN_HD

} // namespace ATV::md::internal
