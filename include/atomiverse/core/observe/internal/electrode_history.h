#pragma once
#include "atomiverse/core/precision.h"
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV::internal {
/// Reserve the maximum number of rows for any starting cadence phase.
inline std::size_t reserve_electrode_history(std::vector<BigInt>& labels,
                                             std::vector<double>& data,
                                             std::size_t groups, BigInt stride,
                                             BigInt steps, bool continued) {
    if (!stride)
        return 0;
    if (steps < 0)
        throw std::invalid_argument("negative MD step budget");
    const auto retained = continued ? labels.size() : 0;
    const auto limit = std::min(labels.max_size(), data.max_size() / groups);
    const auto extra = steps / stride + (steps % stride != 0);
    if (std::cmp_greater(extra, limit - retained))
        throw std::length_error("electrode history exceeds storage limit");
    const auto rows = retained + extra;
    if (rows > labels.capacity() || rows > data.capacity() / groups) {
        const auto capacity =
            std::max(rows, retained + std::min(retained, limit - retained));
        labels.reserve(capacity);
        data.reserve(capacity * groups);
    }
    if (!continued) {
        labels.clear();
        data.clear();
    }
    return rows;
}
} // namespace ATV::internal
