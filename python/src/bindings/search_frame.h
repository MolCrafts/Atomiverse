#pragma once
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/frame/internal/search_axes.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace ATV::python
{

/// Import the Frame of a search over free coordinates, with its optional
/// `atoms.fixed` column and `fixed_axes` block.
inline cpu::Frame import_search_frame(const molrs::FrameRef& input)
{
    constexpr std::array<std::string_view, 1> extra{"fixed_axes"};
    auto frame = cpu::internal::materialize(input, cpu::internal::EmptyHost::reject, {}, std::nullopt, extra,
                                            cpu::internal::FixedAtoms::import_mask);
    if (!molrs::frame_has_block(input, "fixed_axes"))
        return frame;
    if (!has_molpy_column(input, "atoms", "tag"))
        throw std::invalid_argument("Supply atoms.tag when using fixed_axes");
    if (molrs::frame_block_columns(input, "fixed_axes").size() != cpu::internal::axis_columns.size())
        throw std::runtime_error("Supply only fixed_axes tag, fixed_x, fixed_y, fixed_z");
    const auto count = molrs::frame_block_n_rows(input, "fixed_axes");
    frame.blocks.emplace("fixed_axes", cpu::Block(static_cast<int>(count)));
    for (auto key : cpu::internal::axis_columns)
    {
        auto values = molrs::frame_column_i32(input, key.block, key.key);
        if (values.size() != static_cast<std::size_t>(count))
            throw std::invalid_argument("Supply scalar fixed_axes columns");
        frame.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
        std::ranges::copy(values, frame.span(key).data());
    }
    return frame;
}

} // namespace ATV::python
