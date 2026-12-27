#pragma once
#include "atomiverse/electronic/smearing.h"

namespace ATV::cpu::pw::internal {
/// Fill one spin channel at fixed chemical potential using QE's MP1 tails.
electronic::SmearFill fill_mp1(const std::vector<AccReal>& levels,
                               const std::vector<AccReal>& weights, AccReal mu,
                               AccReal width);
} // namespace ATV::cpu::pw::internal
