#include "atomiverse/cpu/potentials/angle_cross.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
AngleCross::AngleCross(std::vector<double> Kss, std::vector<double> Kbs0, std::vector<double> Kbs1,
                       std::vector<double> r00, std::vector<double> r01, std::vector<double> theta0)
    : Kss_(std::move(Kss)), Kbs0_(std::move(Kbs0)), Kbs1_(std::move(Kbs1)), r00_(std::move(r00)), r01_(std::move(r01)),
      theta0_(std::move(theta0))
{
    for (const auto* table : {&Kss_, &Kbs0_, &Kbs1_, &r00_, &r01_, &theta0_})
    {
        if (table->empty() || table->size() != Kss_.size())
            throw std::invalid_argument("AngleCross: supply six nonempty tables of equal length");
        if (!std::ranges::all_of(*table, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("AngleCross: coefficients must be finite");
    }
}

void AngleCross::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleCross::compute(const LaunchContext& ctx)
{
    // One pass over ordered triplets. Differentiate in (r,s,theta) and
    // combine both bend terms before projecting onto the Cartesian legs.
    internal::angle_loop(
        ctx, cache_, Kss_.size(), "AngleCross", [this]<bool Gradient, class T>(auto type, T c, T r, T s) {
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
            using std::acos;
            const T cross = coefficient(Kss_);
            const T left = coefficient(Kbs0_);
            const T right = coefficient(Kbs1_);
            const T p = r - coefficient(r00_);
            const T q = s - coefficient(r01_);
            const T d = acos(c) - coefficient(theta0_);
            const T bend = left * p + right * q;
            const T energy = cross * p * q + bend * d;
            if constexpr (!Gradient)
                return std::array{energy, T(0.), T(0.), T(0.)};
            using std::max;
            using std::sqrt;
            const T h = max(sqrt(T(1.) - c * c), T(0.001));
            return std::array{energy, -bend / h, -(cross * q + left * d) / r, -(cross * p + right * d) / s};
        });
}

void AngleCross::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
