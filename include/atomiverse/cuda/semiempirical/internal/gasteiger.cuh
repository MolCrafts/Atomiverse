#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ATV::cuda::semiempirical::internal {
/// @brief Equalize GAS charges for a typed molecule in atom order.
/// @param labels GAS atom types.
/// @param first First atom rows of the unique bonds.
/// @param second Second atom rows in the same bond order.
/// @return Partial charges in e.
std::vector<double> equalize(const std::vector<std::string>& labels,
                             const std::vector<std::size_t>& first,
                             const std::vector<std::size_t>& second);
} // namespace ATV::cuda::semiempirical::internal
