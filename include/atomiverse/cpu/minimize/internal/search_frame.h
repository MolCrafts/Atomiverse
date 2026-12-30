#pragma once
#ifdef ATV_HAS_MOLPY
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/minimize/internal/search_axes.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ATV::cpu::minimizer::internal
{

/// Import the Frame of a search over free coordinates, with its optional
/// `atoms.fixed` column and `fixed_axes` block.
inline cpu::Frame import_search_frame(const molrs::FrameRef& input, TagIndex index = {},
                                      std::optional<std::string_view> profile = {}, bool qm_mask = false,
                                      const cpu::internal::AtomViews& views = {})
{
    constexpr std::array<std::string_view, 1> extra{"fixed_axes"};
    const bool axes = molrs::frame_has_block(input, "fixed_axes");
    auto frame = cpu::internal::materialize(
        input, cpu::internal::EmptyHost::reject, std::move(index), axes ? std::nullopt : profile, extra,
        cpu::internal::FixedAtoms::import_mask, cpu::internal::SpecialList::build, qm_mask, views);
    if (!axes)
        return frame;
    if (profile && units::frame_profile(frame) != *profile)
        throw std::invalid_argument("Match Frame and Minimize units when using fixed_axes");
    if (frame.block("atoms").unset("tag"))
        throw std::invalid_argument("Supply atoms.tag when using fixed_axes");
    const auto count = molrs::frame_block_n_rows(input, "fixed_axes");
    if (static_cast<std::size_t>(count) > static_cast<std::size_t>(frame.nlocal()))
        throw std::invalid_argument("Supply known, unique fixed_axes tags");
    frame.blocks.emplace("fixed_axes", cpu::Block(static_cast<int>(count)));
    for (auto key : axis_columns)
    {
        auto values = molrs::frame_column_i32(input, key.block, key.key);
        if (values.size() != static_cast<std::size_t>(count))
            throw std::invalid_argument("Supply scalar fixed_axes columns");
        frame.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
        std::ranges::copy(values, frame.span(key).data());
    }
    if (molrs::frame_block_columns(input, "fixed_axes").size() != axis_columns.size())
        throw std::invalid_argument("Supply only fixed_axes tag, fixed_x, fixed_y, fixed_z");
    return frame;
}

} // namespace ATV::cpu::minimizer::internal
#endif
