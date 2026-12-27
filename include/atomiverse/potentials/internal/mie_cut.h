#pragma once

#include "atomiverse/core/pair_kernel.h"
#include <array>
#include <cfloat>
#include <map>
#include <string>
#include <vector>

namespace ATV::potentials::internal {

struct MieCutTable {
    struct Entry {
        double n, m, gap, sigma, prefactor, rc2, offset;
        double a, b, na, mb;
        bool separated, interacting;

        // Factor out the larger power. The remaining exponential has a nonpositive
        // argument, and expm1 retains the difference even for adjacent exponents.
        // prefactor = C epsilon (n-m), so no large normalization enters the subtraction.
        ATV_PAIR_HD PairContribution<double> radial(double r,
                                                    double weight) const {
            if (prefactor == 0)
                return {};
            const double x = sigma / r;
            const bool repulsive = x > 1;
            const double exponent = repulsive ? n : m;
            const double log_x = ::log(x);
            const double power = ::pow(x, exponent);
            // The well depth can bring an out-of-range power back into range.
            const double base =
                (power >= DBL_MIN && power <= DBL_MAX)
                    ? prefactor * power
                    : av_exp(::fma(exponent, log_x, ::log(prefactor)));
            const double arg = -gap * ::fabs(log_x);
            const double delta = ::expm1(arg);
            const double energy = base * ((repulsive ? -delta : delta) / gap);
            // r F = prefactor x^n + m U. On the attractive side compute x^(n-m)
            // directly: adding one to expm1 can erase the repulsive term.
            const double force =
                (repulsive ? base : base * av_exp(arg)) + m * energy;
            return {weight * force / (r * r), weight * (energy - offset)};
        }
    };

    MieCutTable(double epsilon, double sigma, double n, double m, double cutoff,
                bool shift, std::array<double, 3> special);
    MieCutTable(
        const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
        double cutoff, const std::string& mix, bool shift,
        std::array<double, 3> special);

    std::vector<Entry> entries;
    std::size_t width = 0; // Zero selects the uniform entry regardless of type.
    double max_cutoff = 0;
    bool lj = true;
    std::array<double, 3> weights;
};
} // namespace ATV::potentials::internal
