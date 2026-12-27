/// @brief Host validation shared by both Fourier angle evaluators.
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::internal {
struct FourierRow {
    double scale, c0, c1, c2;
    void validate() const {
        if (!std::isfinite(scale) || !std::isfinite(c0) || !std::isfinite(c1)
            || !std::isfinite(c2))
            throw std::invalid_argument(
                "AngleFourier: coefficients must be finite");
    }
};
inline std::vector<FourierRow> fourier_rows(const std::vector<double>& K,
                                            const std::vector<double>& C0,
                                            const std::vector<double>& C1,
                                            const std::vector<double>& C2) {
    if (K.empty() || C0.size() != K.size() || C1.size() != K.size()
        || C2.size() != K.size())
        throw std::invalid_argument(
            "AngleFourier: supply four nonempty tables of equal length");
    std::vector<FourierRow> rows;
    rows.reserve(K.size());
    for (std::size_t t = 0; t < K.size(); ++t) {
        rows.push_back({K[t], C0[t], C1[t], C2[t]});
        rows.back().validate();
    }
    return rows;
}
} // namespace ATV::internal
