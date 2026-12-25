/// @file mesh.h
/// @brief A mesh as two Frame blocks, `nodes` and `elements`.
#pragma once

#include <array>
#include <type_traits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace fem_example {

using Real = ATV::StorageReal;
using Vec = std::array<double, 3>;

/// A column of the `nodes` block; T is `Real` or `int`.
template <typename T>
constexpr ATV::ColKey<T> node_column(const char* key) {
    return {"nodes", key, ATV::kDynamicFieldId,
            std::is_same_v<T, int> ? ATV::ColDType::Int
                                   : ATV::ColDType::Storage};
}

inline constexpr std::array kNodePosition{node_column<Real>("x"),
                                          node_column<Real>("y"),
                                          node_column<Real>("z")}; ///< [m]
/// Node rows of each element, in the order of `Element::nodes`.
inline constexpr ATV::ColKey<int> kElementNodes{
    "elements", "nodes", ATV::kDynamicFieldId, ATV::ColDType::Int};

} // namespace fem_example
