/// @file core/langevin.h
/// @brief Langevin timestep and force scheduling shared by CPU and CUDA.
#pragma once

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/respa.h"
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ATV::md::internal {

inline void validate_langevin_timestep(double dt) {
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::invalid_argument(
            "FixLangevin: timestep must be finite and positive");
}

// Explicit on(phase) registration can bypass the thermostat binding.
template <class LaunchContext>
void validate_langevin_level(const LaunchContext& ctx) {
    const auto& md = ctx.runtime.md;
    if (md.respa
        && (!ctx.at(Phase::post_force)
            || md.respa_level != md.respa->outermost()))
        throw std::invalid_argument(
            "fix_langevin requires outermost post_force under run_style respa");
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_LANGEVIN_HD __host__ __device__
#else
#define ATV_LANGEVIN_HD
#endif

// Setup replays the preceding completed step. At step zero, unsigned
// wraparound reserves a distinct draw before the first production kick.
ATV_LANGEVIN_HD inline std::uint64_t langevin_counter(BigInt step, bool setup) {
    return static_cast<std::uint64_t>(step) - setup;
}

// Pass the same ramp by value to the kernel that the host uses for T_target().
class LangevinRamp {
  public:
    // A negative stop temperature requests a constant setpoint.
    LangevinRamp(double start, double stop)
        : start_(start), stop_(stop < 0.0 ? start : stop) {}

    void set_run_span(BigInt first, BigInt last) {
        first_ = first;
        last_ = last;
    }

    ATV_LANGEVIN_HD double target(BigInt step, bool respa, bool setup) const {
        // LAMMPS Respa::run increments ntimestep before recurse. Advance
        // only the production setpoint, leaving the random stream unchanged.
        if (respa && !setup && step < last_)
            ++step;
        return ramp_target(start_, stop_, step, first_, last_);
    }

  private:
    double start_, stop_;
    BigInt first_ = 0, last_ = 0;
};

#undef ATV_LANGEVIN_HD

} // namespace ATV::md::internal
