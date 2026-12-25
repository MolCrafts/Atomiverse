/// @file cpu/finite_element/mesh.h
/// @brief A mesh as two Frame blocks: `nodes` and `elements`.
///
/// | Block | Column | Content |
/// |---|---|---|
/// | `nodes` | `x`, `y`, `z` | position |
/// | | `X`, `X_load`, `X_held` | one unknown, see `Unknown` |
/// | `elements` | `nodes` | node rows, one column per element node |
///
/// Any consistent unit system works; the units named in this domain are SI.
#pragma once

#include <array>
#include <type_traits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/precision.h"

namespace ATV::cpu::fem {

/// @brief A column of the `nodes` block.
/// @tparam T AccReal or int.
/// @param key Column name.
/// @return The column key.
template <typename T>
constexpr ColKey<T> node_column(const char* key) {
    static_assert(std::is_same_v<T, AccReal> || std::is_same_v<T, int>);
    return {"nodes", key, kDynamicFieldId,
            std::is_same_v<T, int> ? ColDType::Int : ColDType::Acc};
}

/// Node position [m].
inline constexpr std::array kNodePosition{node_column<AccReal>("x"),
                                          node_column<AccReal>("y"),
                                          node_column<AccReal>("z")};

/// Node rows of each element, in the order of `Element::nodes`.
inline constexpr ColKey<int> kElementNodes{"elements", "nodes", kDynamicFieldId,
                                           ColDType::Int};

/// @brief One scalar unknown per node and the `nodes` columns that carry it:
///        `X`, `X_load` and `X_held`.
struct Unknown {
    ColKey<AccReal> value; ///< input where held, solution elsewhere
    ColKey<AccReal> load;  ///< applied force or heat flow
    ColKey<int> held;      ///< nonzero = keep `value`, 0 = solve for it
};

} // namespace ATV::cpu::fem
