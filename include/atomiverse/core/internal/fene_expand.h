#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::internal {
struct FeneExpandCoeff {
    double k, inv_r02, spring, sigma2, cutoff2, four_eps, delta, max_extension;
};

inline void prepare_fene_expand(std::vector<FeneExpandCoeff>& rows,
                                const std::vector<double>& K,
                                const std::vector<double>& R0,
                                const std::vector<double>& epsilon,
                                const std::vector<double>& sigma,
                                const std::vector<double>& delta) {
    const auto n = K.size();
    if (!n || R0.size() != n || epsilon.size() != n || sigma.size() != n
        || delta.size() != n)
        throw std::invalid_argument(
            "BondFeneExpand: provide equal nonempty vectors by bond type");
    rows.reserve(n);
    for (std::size_t t = 0; t < n; ++t) {
        if (!(K[t] > 0 && R0[t] > 0 && epsilon[t] >= 0 && sigma[t] > 0)
            || !std::isfinite(K[t]) || !std::isfinite(R0[t])
            || !std::isfinite(epsilon[t]) || !std::isfinite(sigma[t])
            || !std::isfinite(delta[t]))
            throw std::invalid_argument(
                "BondFeneExpand: require finite coefficients, K, R0, sigma > 0 "
                "and epsilon >= 0");
        const double r02 = R0[t] * R0[t], sigma2 = sigma[t] * sigma[t];
        rows.push_back({K[t], 1 / r02, -0.5 * K[t] * r02, sigma2,
                        std::cbrt(2.0) * sigma2, 4 * epsilon[t], delta[t],
                        2 * R0[t]});
    }
}
} // namespace ATV::internal
