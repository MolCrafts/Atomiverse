#pragma once
#include <array>
#include <numbers>

namespace ATV::cpu::semiempirical::internal
{
// Real solid harmonics relative to a normalized Cartesian square.
// Each d harmonic is D^T H D / 2. H is traceless, so Gaussian
// contractions within one harmonic vanish. H_i : H_j = 6 delta_ij.
struct SolidHarmonic
{
    using Vector = std::array<double, 3>;
    using Matrix = std::array<Vector, 3>;
    static constexpr double t = std::numbers::sqrt3;
    static constexpr Matrix hessian[] = {{{{t, 0, 0}, {0, -t, 0}, {0, 0, 0}}},
                                         {{{1, 0, 0}, {0, 1, 0}, {0, 0, -2}}},
                                         {{{0, t, 0}, {t, 0, 0}, {0, 0, 0}}},
                                         {{{0, 0, t}, {0, 0, 0}, {t, 0, 0}}},
                                         {{{0, 0, 0}, {0, 0, t}, {0, t, 0}}}};

    double value = 1;
    Vector gradient{};

    SolidHarmonic(int l, int component, const double d[3])
    {
        if (l == 1)
        {
            value = d[component];
            gradient[component] = 1;
        }
        else if (l == 2)
        {
            const auto& h = hessian[component];
            value = 0;
            for (int k = 0; k < 3; ++k)
            {
                gradient[k] = h[k][0] * d[0] + h[k][1] * d[1] + h[k][2] * d[2];
                value += 0.5 * d[k] * gradient[k];
            }
        }
    }
};
} // namespace ATV::cpu::semiempirical::internal
