/// @file cuda/dynamics/fix_lincs.cuh
/// @brief LINCS distance projections on a single GPU.
#pragma once

#include "atomiverse/cuda/dynamics/distance_constraints.cuh"
#include <stdexcept>

namespace ATV::cuda::md {
/// @brief LINCS projection for weakly coupled bonds and 1–3 distances.
/// Strong coupling can cause the expansion to diverge and fault the run.
class FixLincs : public DistanceConstraints {
  public:
    /// @brief Configure the truncated inverse and iterative refinement.
    /// @param dt Timestep in the run's time unit.
    /// @param tolerance Relative squared-length and tangency tolerance.
    /// @param max_iter Maximum correction sweeps per stage.
    /// @param order Highest matrix power retained (at least one).
    explicit FixLincs(double dt, double tolerance = default_tolerance(),
                      int max_iter = 500, int order = 4)
        : DistanceConstraints(dt, tolerance, max_iter, true) {
        if (order < 1)
            throw std::invalid_argument(
                "cuda::md::FixLincs: order must be >= 1");
        expansion_order_ = order;
    }
};
} // namespace ATV::cuda::md
