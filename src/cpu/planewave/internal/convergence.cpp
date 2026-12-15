/// @file cpu/planewave/internal/convergence.cpp
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include <cmath>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

BandTolerance::BandTolerance(double scf_tolerance)
    : target_(band_residual_target(scf_tolerance)),
      current_(std::fmax(target_, kInitialHa)) {}

void BandTolerance::tighten(AccReal density_residual) {
    current_ =
        std::fmax(target_, std::fmin(current_, kTightening * density_residual));
}

bool ConvergenceCheck::step(AccReal resid_l2) {
    ++iter_;
    if (iter_ <= warmup_)
        return false;
    return resid_l2 < tol_;
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
