/// @brief Periodic cosine energy and derivative from one Chebyshev recurrence.
#include "atomiverse/cpu/potentials/angle_cosine_periodic.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
AngleCosinePeriodic::AngleCosinePeriodic(std::vector<double> C, std::vector<int> B, std::vector<int> n)
    : scale_(std::move(C)), sign_(std::move(B)), order_(std::move(n))
{
    if (scale_.empty() || scale_.size() != sign_.size() || scale_.size() != order_.size())
        throw std::invalid_argument("AngleCosinePeriodic: supply nonempty C, B and n tables of equal length");
    coeffs_.reserve(scale_.size());
    for (std::size_t i = 0; i < scale_.size(); ++i)
    {
        if (!std::isfinite(scale_[i]) || (sign_[i] != 1 && sign_[i] != -1) || order_[i] < 1)
            throw std::invalid_argument("AngleCosinePeriodic: C must be finite, B must be +1 or -1 and n positive");
        const double order = order_[i];
        const double parity = order_[i] % 2 ? -sign_[i] : sign_[i];
        coeffs_.push_back({2. * scale_[i] / (order * order), parity, order});
    }
}

void AngleCosinePeriodic::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleCosinePeriodic::compute(const LaunchContext& ctx)
{
    internal::angle_loop(ctx, cache_, coeffs_.size(), "AngleCosinePeriodic",
                         [&]<bool Gradient, class T>(auto type, T c) {
                             auto coefficient = [&](double Coefficients::* field) {
                                 if constexpr (std::is_same_v<T, double>)
                                 {
                                     return coeffs_[type].*field;
                                 }
                                 else
                                 {
                                     alignas(T) double values[T::size];
                                     for (std::size_t lane = 0; lane < T::size; ++lane)
                                         values[lane] = coeffs_[type[lane]].*field;
                                     return T::load_aligned(values);
                                 }
                             };
                             const T amplitude = coefficient(&Coefficients::amplitude);
                             const T parity = coefficient(&Coefficients::parity);
                             const T order = coefficient(&Coefficients::order);
                             // U_{-1}=0, U_0=1. Freeze each lane at U_{n-1} after n-1 steps.
                             // T_n = c U_{n-1} - U_{n-2} and T'_n = n U_{n-1} also hold at c = ±1.
                             T previous(0.);
                             T current(1.);
                             for (int m = 1; xsimd::any(order > T(m)); ++m)
                             {
                                 const T next = 2. * c * current - previous;
                                 previous = xsimd::select(order > T(m), current, previous);
                                 current = xsimd::select(order > T(m), next, current);
                             }
                             const T energy = amplitude * (1. - parity * (c * current - previous));
                             const T g = Gradient ? -amplitude * parity * order * current : T(0.);
                             return std::pair{energy, g};
                         });
}

void AngleCosinePeriodic::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
