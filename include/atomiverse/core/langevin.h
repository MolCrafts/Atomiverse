/// @file core/langevin.h
/// @brief Langevin timestep and force scheduling shared by CPU and CUDA.
#pragma once

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/respa.h"
#include <cmath>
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

// LAMMPS Respa::run increments ntimestep before recurse. Advance only
// the production setpoint, leaving the random stream on the original step.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double langevin_target(double start, double stop, BigInt step,
                                  BigInt first, BigInt last, bool respa,
                                  bool setup) {
    if (respa && !setup && step < last)
        ++step;
    return ramp_target(start, stop, step, first, last);
}

} // namespace ATV::md::internal
