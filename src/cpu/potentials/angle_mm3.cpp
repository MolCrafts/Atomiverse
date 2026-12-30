#include "atomiverse/cpu/potentials/angle_mm3.h"
#include "atomiverse/core/internal/angle_harmonic.h"
#include "atomiverse/cpu/device/team.h"
#include <algorithm>
#include <cmath>
#include <utility>

// Round products separately in the polynomial and projection. Fusing
// either changes the small residual when Cartesian terms cancel.
#ifdef __clang__
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "atomiverse/cpu/potentials/internal/angle_loop.h"

namespace ATV::cpu
{
AngleMM3::AngleMM3(std::vector<double> K, std::vector<double> theta0) : K_(std::move(K)), theta0_(std::move(theta0))
{
    ATV::internal::validate_angle_harmonic(K_, theta0_, "AngleMM3");
}

void AngleMM3::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleMM3::compute(const LaunchContext& ctx)
{
    // MM3 bend (Allinger, Yuh & Lii, JACS 111, 8551, 1989). In this radian
    // convention the angular force has its own polynomial. Differentiating
    // the energy would change its linear and cubic coefficients.
    internal::angle_loop(ctx, cache_, K_.size(), "AngleMM3", [this]<bool Gradient>(int type, double cosine) {
        const double d = std::acos(cosine) - theta0_[type];
        const double kd = K_[type] * d;
        const double d2 = d * d;
        const double d3 = d2 * d;
        const double d4 = d3 * d;
        const double energy = kd * d * (1 - 0.802141 * d + 0.183837 * d2 - 0.131664 * d3 + 0.237090 * d4);
        if constexpr (!Gradient)
            return std::pair{energy, 0.0};

        const double q = -2 * kd * (1 - 1.203211 * d + 0.367674 * d2 - 0.3239159 * d3 + 0.711270 * d4);
        // Limit the angular-to-Cartesian force conversion near collinearity.
        const double sine = std::max(0.001, std::sqrt(1 - cosine * cosine));
        return std::pair{energy, q / sine};
    });
}

void AngleMM3::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
