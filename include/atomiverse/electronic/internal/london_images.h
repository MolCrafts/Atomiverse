#pragma once

#include "atomiverse/core/mat3.h"
#include "atomiverse/electronic/london_d2.h"
#include <limits>

namespace ATV::electronic::internal {

struct LondonImages {
    Mat3 inverse;
    double cutoff2, zero2, bounds[3];

    LondonImages(const Mat3& cell, double cutoff, int max_bound)
        : inverse(cell.inverse()), cutoff2(cutoff * cutoff),
          zero2(1e-10 * (cell * Vec3{1, 0, 0}).norm_squared()) {
        for (int axis = 0; axis < 3; ++axis) {
            const Vec3 row{inverse(axis, 0), inverse(axis, 1), inverse(axis, 2)};
            const double bound = cutoff * row.norm();
            if (!std::isfinite(bound) || bound > max_bound)
                throw std::invalid_argument("LondonD2: invalid image extent");
            bounds[axis] = bound + 16 * std::numeric_limits<AccReal>::epsilon() * (1 + bound);
        }
    }
};

struct LondonInteraction {
    double attraction, gradient;
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline LondonInteraction london_interaction(LondonD2::Pair pair, double distance2) {
    const double scaled = pair.slope * std::sqrt(distance2);
    const double tail = scaled >= 60 ? 0 : std::exp(20 - scaled);
    const double damping = 1 / (1 + tail);
    const double inverse2 = 1 / distance2;
    const double attraction = pair.strength * damping * inverse2 * inverse2 * inverse2;
    return {attraction, attraction * inverse2 * (6 - scaled * tail * damping)};
}

} // namespace ATV::electronic::internal
