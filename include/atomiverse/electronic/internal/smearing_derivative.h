#pragma once
#include "atomiverse/electronic/smearing.h"

namespace ATV::electronic::internal {
/// Spin-inclusive df/dμ for Gaussian (order zero) and MP bands, in inverse energy.
AccReal gaussian_band_derivative(AccReal x, AccReal width, int order);
} // namespace ATV::electronic::internal
