/// @file potentials/class2/lj_class2_table.cpp
/// @brief Class2 LJ mixing, prefactors and tail.

#include "atomiverse/potentials/class2/lj_class2_table.h"

#include <cmath>
#include <numbers>

namespace ATV {

void LJClass2TypeTable::build(int n_types) {
    resolve(
        n_types, false,
        [](const LJPairCoeff& a, const LJPairCoeff& b, LJPairCoeff& p) {
            const double a3 = std::pow(a.sigma, 3), b3 = std::pow(b.sigma, 3);
            const double sum = a3 * a3 + b3 * b3;
            p.sigma = std::pow(0.5 * sum, 1. / 6);
            p.epsilon = 2 * std::sqrt(a.epsilon * b.epsilon) * a3 * b3 / sum;
            p.cut_lj = std::pow(
                0.5 * (std::pow(a.cut_lj, 6) + std::pow(b.cut_lj, 6)), 1. / 6);
        },
        [](LJPairCoeff& p, bool) {
            const double e6 = p.epsilon * std::pow(p.sigma, 6);
            const double e9 = e6 * std::pow(p.sigma, 3);
            p.lj1 = 18 * e9;
            p.lj2 = 18 * e6;
            p.lj3 = 2 * e9;
            p.lj4 = 3 * e6;
        });
}

LJTail LJClass2TypeTable::tail(const std::vector<double>& counts) const {
    return sum_tail(
        counts,
        [](double e, double sigma, double rc, double ni, double nj) -> LJTail {
            if (e == 0)
                return {};
            const double s3 = std::pow(sigma, 3), c3 = std::pow(rc, 3);
            const double c =
                2 * std::numbers::pi * ni * nj * e * s3 * s3 / (c3 * c3);
            return {c * (s3 - 3 * c3) / 3, c * (s3 - 2 * c3)};
        });
}

} // namespace ATV
