/// @brief Single-mode angle energy and its derivative in cos θ.
#include "atomiverse/cpu/potentials/angle_fourier_simple.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
namespace
{
// T_m(x) = cos(mθ), x = cos θ. Each order bit selects one of the two adjacent
// pairs formed by T_2m = 2 T_m² - 1 and T_(2m+1) = 2 T_m T_(m+1) - x.
// Differentiate alongside the values, so even at ±1 there is no sine divisor.
// Reading the exact binary fraction avoids narrowing large orders to integers.
template <bool Gradient>
std::pair<double, double> harmonic(double order, double x)
{
    int bits = 0;
    double digits = 2 * std::frexp(order, &bits) - 1;
    double a = x, b = 2 * x * x - 1;
    double da = 1, db = 4 * x;
    while (--bits > 0)
    {
        digits *= 2;
        const bool odd = digits >= 1;
        digits -= static_cast<double>(odd);
        const double middle = 2 * a * b - x;
        const double outer = odd ? b : a;
        const double even = 2 * outer * outer - 1;
        if constexpr (Gradient)
        {
            const double d_middle = 2 * (da * b + a * db) - 1;
            const double d_even = 4 * outer * (odd ? db : da);
            da = odd ? d_middle : d_even;
            db = odd ? d_even : d_middle;
        }
        a = odd ? middle : even;
        b = odd ? even : middle;
    }
    return {a, Gradient ? da : 0.};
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
    internal::angle_loop(ctx, cache_, rows_.size(), "AngleFourierSimple", [&]<bool Gradient>(int type, double x) {
        const auto [scale, amplitude, n] = rows_[type];
        const double order = std::abs(n);
        if (scale == 0 || amplitude == 0 || order == 0)
            return std::pair{scale * (1 + amplitude), 0.};
        if (order == std::trunc(order))
        {
            const auto [value, slope] = harmonic<Gradient>(order, x);
            return std::pair{scale * (1 + amplitude * value), scale * amplitude * slope};
        }
        const double phase = order * std::acos(x);
        double slope = 0;
        if constexpr (Gradient)
        {
            if (x == -1)
                singular.store(true, std::memory_order_relaxed);
            else
                slope = order * (x == 1 ? order : std::sin(phase) / std::sqrt((1 - x) * (1 + x)));
        }
        return std::pair{scale * (1 + amplitude * std::cos(phase)), scale * amplitude * slope};
    });
    if (singular.load(std::memory_order_relaxed))
        throw std::runtime_error(
            "AngleFourierSimple: a noninteger mode has no gradient at pi, bend the angle or use an integer order");
}

void AngleFourierSimple::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
