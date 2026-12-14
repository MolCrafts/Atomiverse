/// @file core/force_tolerances.h
/// @brief Shared geometry convergence predicate for host and device criteria.
#pragma once

#include "atomiverse/core/verdict.h"

namespace ATV {

/// @brief Test the measured geometry norms against strict upper bounds.
/// @param m Current geometry metrics.
/// @param ftol Maximum atomic force tolerance [run force unit].
/// @param rms_ftol RMS force tolerance [run force unit].
/// @param max_dtol Maximum displacement tolerance [run length unit].
/// @param rms_dtol RMS displacement tolerance [run length unit].
/// @param etol Absolute energy change tolerance [run energy unit].
/// @return True when every measured norm is finite and below its bound.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline bool meets_force_tolerances(const ConvergenceMetrics& m, double ftol,
                                       double rms_ftol, double max_dtol,
                                       double rms_dtol, double etol) {
    return m.max_force >= 0 && m.max_force < ftol && m.rms_force >= 0
           && m.rms_force < rms_ftol && m.energy_change >= 0
           && m.energy_change < etol
           && (!m.has_displacement
               || (m.max_displacement >= 0 && m.max_displacement < max_dtol
                   && m.rms_displacement >= 0
                   && m.rms_displacement < rms_dtol));
}

} // namespace ATV
