#pragma once

#include <vector>

namespace ATV::cpu::internal {

/// Owned populations of the latest converged molecular determinant.
struct Mulliken {
    std::vector<double> charges;
    std::vector<double> spins;

    template <typename Method>
    explicit Mulliken(const Method& method);
};

} // namespace ATV::cpu::internal
