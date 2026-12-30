#include "atomiverse/cpu/potentials/angle_cosine_shift_exp.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
namespace
{
constexpr double weak_limit = 0.001;
}

AngleCosineShiftExp::AngleCosineShiftExp(std::vector<double> Umin, std::vector<double> theta0, std::vector<double> a)
    : umin_(std::move(Umin)), theta0_(std::move(theta0)), a_(std::move(a))
{
    if (umin_.empty() || umin_.size() != theta0_.size() || umin_.size() != a_.size())
        throw std::invalid_argument("AngleCosineShiftExp: supply nonempty Umin, theta0 and a tables of equal length");
    coeffs_.reserve(umin_.size());
    for (std::size_t i = 0; i < umin_.size(); ++i)
    {
        const double shape = a_[i];
        if (!std::isfinite(umin_[i]) || !std::isfinite(theta0_[i]) || !std::isfinite(shape))
            throw std::invalid_argument("AngleCosineShiftExp: Umin, theta0 and a must be finite");
        // For positive a divide numerator and denominator by exp(a) to avoid overflow.
        const bool weak = std::abs(shape) < weak_limit;
        const double scale = weak ? umin_[i] / 8 : umin_[i] / -std::expm1(-std::abs(shape));
        const double base = !weak && shape > 0 ? std::exp(-shape) : 1.;
        coeffs_.push_back({std::cos(theta0_[i]), std::sin(theta0_[i]), shape, scale, base});
    }
}

void AngleCosineShiftExp::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleCosineShiftExp::compute(const LaunchContext& ctx)
{
    internal::angle_loop(
        ctx, cache_, coeffs_.size(), "AngleCosineShiftExp", [this]<bool Gradient, class T>(auto type, T c) {
            auto coefficient = [&](double Coefficients::* field) {
                if constexpr (std::is_same_v<T, double>)
                {
                    return coeffs_[type].*field;
                }
                else
                {
                    alignas(T) double values[T::size];
                    for (std::size_t l = 0; l < T::size; ++l)
                        values[l] = coeffs_[type[l]].*field;
                    return T::load_aligned(values);
                }
            };
            const T cos0 = coefficient(&Coefficients::cos0);
            const T sin0 = coefficient(&Coefficients::sin0);
            const T shape = coefficient(&Coefficients::shape);
            const T scale = coefficient(&Coefficients::scale);
            const T h = xsimd::max(xsimd::sqrt(1. - c * c), T(0.001));
            const T p = c * cos0 + h * sin0;
            const T slope = Gradient ? scale * (c * sin0 - h * cos0) / h : T(0.);
            const auto weak = xsimd::abs(shape) < weak_limit;
            const T polynomial = -scale * (1. + p) * (4. + shape * (p - 1.));
            const T gradient = 2. * slope * (2. + shape * p);
            if (xsimd::all(weak))
                return std::pair{polynomial, gradient};

            // w = base * exp(x), x = a(1+p)/2. Use the bounded exponent directly
            // and retain the small energy difference near p = -1 with expm1.
            const T base = coefficient(&Coefficients::base);
            const T sign = xsimd::select(shape > 0., T(1.), T(-1.));
            const T w = xsimd::exp(0.5 * shape * (p - sign));
            T delta = w - base;
            const T x = xsimd::select(weak, T(1.), 0.5 * shape * (1. + p));
            const auto small = xsimd::abs(x) < 0.01;
            if (xsimd::any(small))
                delta = xsimd::select(small, base * xsimd::expm1(xsimd::select(small, x, T(0.))), delta);
            return std::pair{xsimd::select(weak, polynomial, -sign * scale * delta),
                             xsimd::select(weak, gradient, 0.5 * slope * xsimd::abs(shape) * w)};
        });
}

void AngleCosineShiftExp::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
