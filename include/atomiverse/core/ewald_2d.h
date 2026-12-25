#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"

namespace ATV::longrange {

namespace internal {
inline void validate_split(double alpha, double cutoff, double accuracy) {
    if (!(alpha > 0 && std::isfinite(alpha) && cutoff > 0
          && std::isfinite(cutoff * cutoff) && accuracy > 0 && accuracy < 1))
        throw std::invalid_argument("Ewald2D: require positive finite alpha "
                                    "and cutoff, 0 < accuracy < 1");
}

inline void validate_slab(bool orthorhombic, int count, double lx, double ly,
                          double lz, double cutoff) {
    if (!orthorhombic || count <= 0
        || !(lx > 2 * cutoff && ly > 2 * cutoff && lz > 0
             && std::isfinite(lx + ly + lz)))
        throw std::invalid_argument(
            "Ewald2D: require occupied orthorhombic cell and planar periods "
            "> 2*cutoff");
}

template <class Position, class Normal, class Charge>
double occupied_span(int n, Position x, Position y, Normal z, Charge q) {
    double low = std::numeric_limits<double>::infinity(), high = -low;
    long double net = 0, magnitude = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i])
            || !std::isfinite(q[i]))
            throw std::invalid_argument(
                "Ewald2D: positions and charges must be finite");
        low = std::min(low, double(z[i]));
        high = std::max(high, double(z[i]));
        net += q[i];
        magnitude += std::abs(q[i]);
    }
    if (std::abs(net) > 16 * std::numeric_limits<double>::epsilon() * magnitude)
        throw std::invalid_argument("Ewald2D: neutral charges required");
    return high - low;
}
} // namespace internal

/// @brief A planar reciprocal vector and its Gaussian factor.
struct PlanarMode {
    double x, y, square, gaussian;

    /// @brief Multiplier of -G_a G_b in the planar virial per mode energy.
    /// @param inverse_s Reciprocal squared three-dimensional wave number [length²].
    /// @param beta Gaussian exponent coefficient 1/(4 alpha²) [length²].
    /// @return Logarithmic derivative factor [length²].
    static double strain_factor(double inverse_s, double beta) {
        return 2 * (inverse_s + beta);
    }
};

/// @brief Positive normal wave number and conjugate-folded Gaussian quadrature weight.
struct NormalNode {
    double t, weight;
};

/// @brief Host-side quadrature for a neutral xy-periodic slab.
struct SlabQuadrature {
    double beta;
    std::vector<PlanarMode> modes;
    std::vector<NormalNode> nodes;

    /// @brief Resolve the pole nearest the real axis and the fastest normal phase.
    /// @param lx,ly Planar periods [length].
    /// @param span Largest occupied z separation [length].
    /// @param alpha Screening parameter [inverse length].
    /// @param accuracy Dimensionless reciprocal Gaussian tail threshold.
    SlabQuadrature(double lx, double ly, double span, double alpha,
                   double accuracy)
        : beta(0.25 / alpha / alpha) {
        const double limit = 2 * alpha * std::sqrt(-std::log(accuracy));
        const double gx = 2 * units::pi / lx, gy = 2 * units::pi / ly;
        if (!(std::isfinite(limit) && limit > 0 && std::isfinite(beta)
              && beta > 0 && gx > 0 && gy > 0 && std::isfinite(gx + gy)
              && std::isfinite(span) && span >= 0
              && limit / std::min(gx, gy) < std::numeric_limits<int>::max()))
            throw std::invalid_argument("Ewald2D: invalid reciprocal grid");
        const int nx = limit / gx, ny = limit / gy;
        for (int h = -nx; h <= nx; ++h)
            for (int k = -ny; k <= ny; ++k) {
                const double x = h * gx, y = k * gy, g2 = x * x + y * y;
                if (g2 <= limit * limit)
                    modes.push_back({x, y, g2, std::exp(-beta * g2)});
            }

        // Positive roots of P16 and their Gauss-Legendre weights, reflected
        // about the midpoint of each panel. Only t>0 is needed for the full
        // planar disk since S(-G,-t) = conj(S(G,t)).
        constexpr double roots[] = {.09501250983763744, .2816035507792589,
                                    .4580167776572274,  .6178762444026438,
                                    .755404408355003,   .8656312023878318,
                                    .9445750230732326,  .9894009349916499};
        constexpr double weights[] = {.1894506104550685,  .1826034150449236,
                                      .16915651939500254, .14959598881657673,
                                      .12462897125553387, .09515851168249278,
                                      .06225352393864789, .027152459411754095};
        const double width =
            span > 0 ? std::min(2 * alpha, 8 / span) : 2 * alpha;
        for (double lo = 0; lo < limit;) {
            const double hi = std::min(
                limit, lo + std::min(width, std::max(lo, std::min(gx, gy))));
            if (!(hi > lo))
                throw std::invalid_argument(
                    "Ewald2D: unresolved normal interval");
            for (int j = 0; j < 8; ++j)
                for (int sign : {-1, 1}) {
                    const double t =
                        lo + 0.5 * (hi - lo) * (1 + sign * roots[j]);
                    nodes.push_back(
                        {t, (hi - lo) * weights[j] * std::exp(-beta * t * t)
                                / (lx * ly)});
                }
            lo = hi;
        }
    }
};
} // namespace ATV::longrange
