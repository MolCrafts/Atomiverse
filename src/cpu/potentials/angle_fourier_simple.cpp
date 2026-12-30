/// @brief Single-mode angle energy and its derivative in cos θ.
#include "atomiverse/cpu/potentials/angle_fourier_simple.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
namespace
{
// T_m(x) = cos(mθ), x = cos θ. Each order bit selects one of the two adjacent
// pairs formed by T_2m = 2 T_m² - 1 and T_(2m+1) = 2 T_m T_(m+1) - x.
// Differentiate alongside the values, so even at ±1 there is no sine divisor.
// Reading the exact binary fraction avoids narrowing large orders to integers.
template <bool Gradient, class T>
std::pair<T, T> harmonic(double order, T x)
{
    int bits = 0;
    double digits = 2 * std::frexp(order, &bits) - 1.;
    T a = x;
    T b = 2. * x * x - 1.;
    T da(1.);
    T db = 4. * x;
    while (--bits > 0)
    {
        digits *= 2;
        const bool odd = digits >= 1;
        digits -= static_cast<double>(odd);
        const T middle = 2. * a * b - x;
        const T outer = odd ? b : a;
        const T even = 2. * outer * outer - 1.;
        if constexpr (Gradient)
        {
            const T d_middle = 2. * (da * b + a * db) - 1.;
            const T d_even = 4. * outer * (odd ? db : da);
            da = odd ? d_middle : d_even;
            db = odd ? d_even : d_middle;
        }
        a = odd ? middle : even;
        b = odd ? even : middle;
    }
    return {a, Gradient ? da : T(0.)};
}
} // namespace

AngleFourierSimple::AngleFourierSimple(const std::vector<double>& K, const std::vector<double>& C,
                                       const std::vector<double>& n)
{
    if (K.empty() || C.size() != K.size() || n.size() != K.size())
        throw std::invalid_argument("AngleFourierSimple: supply equal nonempty K, C and n tables");
    rows_.reserve(K.size());
    for (std::size_t t = 0; t < K.size(); ++t)
    {
        if (!std::isfinite(K[t]) || !std::isfinite(C[t]) || !std::isfinite(n[t]))
            throw std::invalid_argument("AngleFourierSimple: K, C and n must be finite");
        rows_.push_back({K[t], C[t], n[t]});
    }
}

void AngleFourierSimple::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleFourierSimple::compute(const LaunchContext& ctx)
{
    std::atomic<bool> singular{false};
    auto mode = [&]<bool Gradient, class T>(int type, T x, std::optional<double> endpoint_sine = {}) {
        const auto [scale, amplitude, n] = rows_[type];
        const double order = std::abs(n);
        if (scale == 0 || amplitude == 0 || order == 0)
            return std::pair{T(scale * (1 + amplitude)), T(0.)};
        if (order == std::trunc(order))
        {
            const auto [value, slope] = harmonic<Gradient>(order, x);
            return std::pair{scale * (1. + amplitude * value), scale * amplitude * slope};
        }
        using std::acos;
        using std::atan2;
        using std::cos;
        using std::sin;
        using std::sqrt;
        const T phase = order * (endpoint_sine ? atan2(T(*endpoint_sine), x) : acos(x));
        T slope(0.);
        if constexpr (Gradient)
        {
            // At exact collinearity the loop skips the projection. Only π is singular.
            if (endpoint_sine != 0.)
            {
                const T sine = endpoint_sine ? T(*endpoint_sine) : sqrt((1. - x) * (1. + x));
                slope = order * sin(phase) / sine;
            }
            else if constexpr (std::is_same_v<T, double>)
            {
                if (x < 0)
                    singular.store(true, std::memory_order_relaxed);
            }
        }
        return std::pair{scale * (1. + amplitude * cos(phase)), scale * amplitude * slope};
    };
    auto law = [&]<bool Gradient, class T>(auto type, T x, std::optional<double> endpoint_sine = {}) {
        if constexpr (std::is_same_v<T, double>)
        {
            return mode.template operator()<Gradient>(type, x, endpoint_sine);
        }
        else
        {
            // Equal types share the entire binary walk. For mixed batches
            // keep vector geometry and evaluate each lane's own order.
            if (std::all_of(type + 1, type + T::size, [type](int t) { return t == type[0]; }))
                return mode.template operator()<Gradient>(type[0], x);
            alignas(T) double values[T::size];
            alignas(T) double slopes[T::size];
            x.store_aligned(values);
            for (std::size_t lane = 0; lane < T::size; ++lane)
            {
                const auto [e, a] = mode.template operator()<Gradient>(type[lane], values[lane]);
                values[lane] = e;
                slopes[lane] = a;
            }
            return std::pair{T::load_aligned(values), T::load_aligned(slopes)};
        }
    };
    internal::angle_loop(ctx, cache_, rows_.size(), "AngleFourierSimple", law);
    if (singular.load(std::memory_order_relaxed))
    {
        throw std::runtime_error(
            "AngleFourierSimple: a noninteger mode has no gradient at pi, bend the angle or use an integer order");
    }
}

void AngleFourierSimple::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
