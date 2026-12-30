/// @file cpu/potentials/tersoff.cpp
/// @brief Tersoff potential: full-list traversal with Newton accumulation.
#include "atomiverse/cpu/potentials/tersoff.h"
#include "internal/tersoff_walk.h"
#include <numbers>

namespace ATV::cpu
{

Tersoff::Tersoff(const std::string& text, const std::map<int, std::string>& mapping, double shift) : shift_(shift)
{
    internal::read_tersoff<14>(
        text, mapping, shift, index_, count_, table_, cutoff_,
        [](Triple& p, const double (&a)[14], const std::string& i, const std::string& j, const std::string& k) {
            auto [m, gamma, l3, c, d, h, n, beta, l2, B, R, D, l1, A] = a;
            if ((m != 1 && m != 3) || gamma < 0 || c < 0 || d <= 0 || n < 0 || (j == k && n == 0) || beta < 0 ||
                l2 < 0 || B < 0 || D <= 0 || R < D || l1 < 0 || A < 0)
                throw std::invalid_argument(std::format("Tersoff: invalid parameters for {} {} {}", i, j, k));
            p = {m,
                 gamma,
                 l3,
                 c * c,
                 d * d,
                 h,
                 n,
                 beta,
                 l2,
                 B,
                 R,
                 D,
                 l1,
                 A,
                 R + D,
                 std::numbers::pi / (2 * D),
                 1 + c * c / (d * d),
                 0,
                 0};
            if (j == k)
            {
                p.high = std::pow(2 * n * 1e-16, -1 / n);
                p.low = std::pow(2 * n * 1e-8, -1 / n);
            }
        });
}

template <bool Derivatives>
std::pair<double, double> Tersoff::Triple::cutoff(double r) const
{
    if (r <= R - D)
        return {1, 0};
    const double phase = width * (r - R);
    return {0.5 * (1 - std::sin(phase)), Derivatives ? -0.5 * width * std::cos(phase) : 0};
}

// Both tails of the bond order and of its derivative use matched expansions.
template <bool Derivatives>
std::pair<double, double> Tersoff::Triple::order(double zeta) const
{
    const double x = beta * zeta;
    if (x == 0 || x < 1 / high)
        return {1, 0};
    if (x > low)
    {
        const double root = 1 / std::sqrt(x);
        const double correction = x > high ? 0 : std::pow(x, -n);
        return {root * (1 - correction / (2 * n)),
                Derivatives ? -0.5 * root * (1 - (1 + 1 / (2 * n)) * correction) / zeta : 0};
    }
    const double power = std::pow(x, n);
    if (x < 1 / low)
        return {1 - power / (2 * n), Derivatives ? -0.5 * power / zeta : 0};
    const double b = std::pow(1 + power, -1 / (2 * n));
    return {b, Derivatives ? -0.5 * b * power / ((1 + power) * zeta) : 0};
}

template <bool Derivatives>
std::pair<double, double> Tersoff::Triple::angle(double cosine) const
{
    const double diff = h - cosine;
    const double denom = d2 + diff * diff;
    const double ratio = c2 / denom;
    return {gamma * (angular - ratio), Derivatives ? -2 * gamma * ratio * diff / denom : 0};
}

void Tersoff::build(const BuildContext& ctx) { internal::prepare_tersoff(ctx); }

void Tersoff::launch(const LaunchContext& ctx)
{
    internal::TersoffWalk{index_, count_, table_, shift_, cutoff_}.launch(ctx);
}
} // namespace ATV::cpu
