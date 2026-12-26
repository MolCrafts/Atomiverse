#pragma once

#include "atomiverse/core/frame_schema.h"

#include "atomiverse/core/verdict.h"
#include <cmath>
#include <stdexcept>

namespace ATV::minimizer {
namespace internal {
struct DistanceThresholds {
    double force, tolerance;

    DistanceThresholds(double force, double tolerance)
        : force(force), tolerance(tolerance) {
        if (!(force > 0 && std::isfinite(force) && tolerance > 0
              && tolerance < 1))
            throw std::invalid_argument(
                "Use positive force and fractional distance thresholds");
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        Verdict verdict(const ConvergenceMetrics& metrics) const {
        return metrics.max_force <= force && metrics.residual <= tolerance
                   ? Verdict::Converged
                   : Verdict::Continue;
    }
};
} // namespace internal

/// @brief Three Cartesian components of distance reaction per atom [force].
inline constexpr ColKey<AccReal> kDistanceReaction{
    "atoms", "distance_reaction", kDynamicFieldId, ColDType::Acc};
/// @brief Three components of the mobile tangent energy gradient [force].
inline constexpr ColKey<AccReal> kProjectedGradient{
    "atoms", "projected_gradient", kDynamicFieldId, ColDType::Acc};
} // namespace ATV::minimizer
