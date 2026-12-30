#include "atomiverse/cpu/potentials/angle_cosine_squared_restricted.h"
#include "atomiverse/core/internal/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
AngleCosineSquaredRestricted::AngleCosineSquaredRestricted(std::vector<double> K, std::vector<double> theta0)
    : K_(std::move(K)), theta0_(std::move(theta0)), cos0_(theta0_)
{
    ATV::internal::validate_angle_cosine_squared(K_, theta0_, "AngleCosineSquaredRestricted");
    for (auto& value : cos0_)
        value = std::cos(value);
}

void AngleCosineSquaredRestricted::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleCosineSquaredRestricted::compute(const LaunchContext& ctx)
{
    // Bulacu et al., JCTC 9, 3282 (2013). Share 1/sin² θ between E and dE/dcos θ.
    internal::angle_loop<true>(
        ctx, cache_, K_.size(), "AngleCosineSquaredRestricted", [this]<bool Gradient, class T>(auto type, T c) {
            auto coefficient = [&](const std::vector<double>& table) {
                if constexpr (std::is_same_v<T, double>)
                {
                    return table[type];
                }
                else
                {
                    return T::gather(table.data(), xsimd::batch<std::int64_t>::load_unaligned(type));
                }
            };
            const T p = coefficient(cos0_);
            const T d = c - p;
            const T inv = 1. / (1. - c * c);
            const T h = coefficient(K_) * d * inv;
            return std::pair{h * d, Gradient ? 2. * h * (1. - c * p) * inv : T(0.)};
        });
}

void AngleCosineSquaredRestricted::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
