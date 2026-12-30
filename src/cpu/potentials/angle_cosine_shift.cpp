/// @brief Displaced cosine bending without inverse trigonometry per angle.
#include "atomiverse/cpu/potentials/angle_cosine_shift.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
AngleCosineShift::AngleCosineShift(std::vector<double> scale, std::vector<double> theta0, Convention convention)
    : scale_(std::move(scale)), theta0_(std::move(theta0)), convention_(convention)
{
    if (convention != Convention::shift && convention != Convention::delta)
        throw std::invalid_argument("AngleCosineShift: choose shift or delta");
    if (scale_.empty() || scale_.size() != theta0_.size())
        throw std::invalid_argument("AngleCosineShift: supply nonempty scale and theta0 tables of equal length");
    coeffs_.reserve(scale_.size());
    for (std::size_t i = 0; i < scale_.size(); ++i)
    {
        if (!std::isfinite(scale_[i]) || !std::isfinite(theta0_[i]))
            throw std::invalid_argument("AngleCosineShift: scale and theta0 must be finite");
        const double amplitude = convention == Convention::shift ? 0.5 * scale_[i] : scale_[i];
        coeffs_.push_back({amplitude, std::cos(theta0_[i]), std::sin(theta0_[i])});
    }
}

void AngleCosineShift::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleCosineShift::compute(const LaunchContext& ctx)
{
    auto evaluate = [&]<Convention Mode> {
        internal::angle_loop(ctx, cache_, coeffs_.size(), "AngleCosineShift",
                             [&]<bool Gradient, class T>(auto type, T c) {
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
                                 const T amplitude = coefficient(&Coefficients::amplitude);
                                 const T cos0 = coefficient(&Coefficients::cos0);
                                 const T sin0 = coefficient(&Coefficients::sin0);
                                 using std::max;
                                 using std::sqrt;
                                 const T s = sqrt(1.0 - c * c);
                                 const T h = max(s, T(0.001));
                                 // dE/dc from cos(θ − θ₀) = c cos θ₀ + s sin θ₀, regularized at collinearity.
                                 const T g = Gradient ? amplitude * (sin0 * c / h - cos0) : T(0.);
                                 if constexpr (Mode == Convention::shift)
                                 {
                                     return std::pair{-amplitude * (1.0 + c * cos0 + h * sin0), g};
                                 }
                                 else
                                 {
                                     // Half the squared chord is 1 − cos(θ − θ₀) without cancellation at the minimum.
                                     const T dc = c - cos0;
                                     const T ds = s - sin0;
                                     return std::pair{0.5 * amplitude * (dc * dc + ds * ds), g};
                                 }
                             });
    };
    if (convention_ == Convention::shift)
    {
        evaluate.template operator()<Convention::shift>();
    }
    else
    {
        evaluate.template operator()<Convention::delta>();
    }
}

void AngleCosineShift::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
