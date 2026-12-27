#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::internal {
struct BondMorseCoeff {
    double depth, alpha, r0, prefactor;
};

inline void prepare_bond_morse(std::vector<BondMorseCoeff>& rows,
                               const std::vector<double>& D0,
                               const std::vector<double>& alpha,
                               const std::vector<double>& r0) {
    if (D0.empty() || D0.size() != alpha.size() || D0.size() != r0.size())
        throw std::invalid_argument(
            "BondMorse: supply matching nonempty D0, alpha and r0 tables");
    rows.reserve(D0.size());
    for (std::size_t t = 0; t < D0.size(); ++t) {
        for (double value : {D0[t], alpha[t], r0[t]})
            if (!std::isfinite(value) || value <= 0)
                throw std::invalid_argument(
                    "BondMorse: D0, alpha and r0 must be finite and positive");
        rows.push_back({D0[t], alpha[t], r0[t], -2 * D0[t] * alpha[t]});
    }
}
} // namespace ATV::internal
