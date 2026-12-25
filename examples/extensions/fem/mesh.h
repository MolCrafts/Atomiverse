/// @file mesh.h
/// @brief A mesh as two Frame blocks, `nodes` and `elements`.
#pragma once

#include <array>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace fem_example {

using Real = ATV::StorageReal;
using Vec = std::array<double, 3>;

constexpr ATV::ColKey<Real> node_column(const char* key) {
    return {"nodes", key, ATV::kDynamicFieldId, ATV::ColDType::Storage};
}
constexpr ATV::ColKey<int> node_flag(const char* key) {
    return {"nodes", key, ATV::kDynamicFieldId, ATV::ColDType::Int};
}

inline constexpr std::array kPosition{node_column("x"), node_column("y"),
                                      node_column("z")}; ///< [m]
/// Node rows of each element, in the order of `Element::reference_nodes`.
inline constexpr ATV::ColKey<int> kElementNodes{
    "elements", "nodes", ATV::kDynamicFieldId, ATV::ColDType::Int};

} // namespace fem_example
