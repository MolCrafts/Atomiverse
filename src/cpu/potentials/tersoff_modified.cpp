/// @brief Modified bond order of Kumagai, Izumi, Hara and Sakai, Comput. Mater. Sci. 39, 457 (2007).
#include "atomiverse/cpu/potentials/tersoff_modified.h"
#include "internal/tersoff_walk.h"
#include <numbers>

namespace ATV::cpu
{

TersoffModified::TersoffModified(const std::string& text, const std::map<int, std::string>& mapping, double shift)
    : shift_(shift)
{
    internal::read_tersoff<18, 17>(
        text, mapping, shift, index_, count_, table_, cutoff_,
        [](Triple& p, const double (&a)[18], const std::string& i, const std::string& j, const std::string& k) {
            const auto [m, alpha, h, eta, beta, l2, B, R, D, l1, A, n, c1, c2, c3, c4, c5, c0] = a;
            if ((m != 1 && m != 3) || eta < 0 || n < 0 || (j == k && (eta == 0 || n == 0)) || beta < 0 || l2 < 0 ||
                B < 0 || D <= 0 || R < D || l1 < 0 || A < 0 || c1 < 0 || c2 < 0 || c3 <= 0 || c4 < 0 || c5 < 0)
                throw std::invalid_argument(std::format("TersoffModified: invalid parameters for {} {} {}", i, j, k));
            p = {m,
                 alpha,
                 h,
                 eta,
                 beta,
                 l2,
                 B,
                 R,
                 D,
                 l1,
                 A,
                 n,
                 c1,
                 c2,
                 c3,
                 c4,
                 c5,
                 c0,
                 R + D,
                 std::numbers::pi / (2 * D),
                 j == k ? std::pow(2 * n * 1e-16, -1 / eta) : 0};
        });
}

template <bool Derivatives>
std::pair<double, double> TersoffModified::Triple::cutoff(double r) const
{
    if (r <= R - D)
        return {1, 0};
    // Factor the third harmonic to avoid cancellation near the outer edge.
    const double phase = width * (r - R);
    const double s = std::sin(phase);
    const double c = Derivatives ? std::cos(phase) : 0;
    return {0.25 * (1 - s) * (1 - s) * (2 + s), -0.75 * width * c * c * c};
}

template <bool Derivatives>
std::pair<double, double> TersoffModified::Triple::angle(double cosine) const
{
    const double diff = cosine - h;
    const double t = diff * diff;
    const double inv = 1 / (c3 + t);
    const double correction = c4 * std::exp(-c5 * t);
    const double factor = c2 * inv;
    return {c1 + factor * t * (1 + correction),
            Derivatives ? 2 * diff * factor * (c3 * inv * (1 + correction) - t * c5 * correction) : 0};
}

template <bool Derivatives>
std::pair<double, double> TersoffModified::Triple::order(double zeta) const
{
    const double x = beta * zeta;
    if (x == 0 || x < 1 / high)
        return {1, 0};
    const double exponent = -eta / (2 * n);
    if (x > high)
    {
        const double b = std::pow(x, exponent);
        return {b, Derivatives ? exponent * b / zeta : 0};
    }
    const double y = eta == 1 ? x : std::pow(x, eta);
    const double b = std::pow(1 + y, -1 / (2 * n));
    return {b, Derivatives ? exponent * b * (y / (1 + y)) / zeta : 0};
}

void TersoffModified::build(const BuildContext& ctx) { internal::prepare_tersoff(ctx); }

void TersoffModified::launch(const LaunchContext& ctx)
{
    internal::TersoffWalk{index_, count_, table_, shift_, cutoff_}.launch(ctx);
}
} // namespace ATV::cpu
