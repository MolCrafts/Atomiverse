#pragma once
#include "atomiverse/cpu/xc/xc_functional.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace spin_grid {
#ifdef __CUDACC__
__host__ __device__
#endif
    inline void seed(double* data, int side, int n, int i) {
    const double x = (i % side + .5) / side;
    data[i] = x < .12 ? 1e-13 : .2 * x;
    data[i + n] = x < .4 ? 0 : .07 * x;
    for (int k = 2; k < 8; ++k)
        data[i + k * n] =
            ((i * k) % 37 - 18) * .01 * data[i + (k >= 5 ? n : 0)];
}

inline void cpu(const double* data, double* result, int n,
                ATV::electronic::PbeEndpoint endpoint) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        double aa = 0, ab = 0, bb = 0;
        for (int k = 2; k < 5; ++k) {
            double a = data[i + k * n], b = data[i + (k + 3) * n];
            aa += a * a;
            ab += a * b;
            bb += b * b;
        }
        double a = std::max(0., data[i]), b = std::max(0., data[i + n]);
        auto v = ATV::cpu::xc::evaluate_xc(ATV::cpu::xc::XCType::PBE, a, b, aa,
                                           ab, bb, false, endpoint);
        result[i] = v.energy_density / (a + b);
        result[i + n] = v.vrho_alpha;
        result[i + 2 * n] = b > 0 ? v.vrho_beta : 0;
        for (int k = 2; k < 5; ++k) {
            double ga = data[i + k * n], gb = data[i + (k + 3) * n];
            result[i + (k + 1) * n] = 2 * v.vsigma_aa * ga + v.vsigma_ab * gb;
            result[i + (k + 4) * n] = 2 * v.vsigma_bb * gb + v.vsigma_ab * ga;
        }
    }
}

inline void check(double value, double expected) {
    if (!(std::abs(value - expected) <= 1e-9 * std::abs(expected)))
        throw std::runtime_error("grid mismatch");
}
} // namespace spin_grid
