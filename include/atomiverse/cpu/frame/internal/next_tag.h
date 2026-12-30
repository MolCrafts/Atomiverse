/// @file cpu/frame/internal/next_tag.h
/// @brief Initialize the Frame's tag counter before its first population change.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::internal
{

// The counter starts at -1. Exhaustion must survive deletion of the last possible tag.
inline constexpr std::int64_t kTagsExhausted = -2;

inline std::int64_t tag_after(TagInt tag)
{
    return tag == std::numeric_limits<TagInt>::max() ? kTagsExhausted : tag + 1;
}

inline void seed_next_tag(Frame& frame)
{
    auto& next = frame.meta.get(kNextTag);
    if (next != -1)
        return;

    const auto tags = std::as_const(frame).span(kAtom_tag);
    TagInt top = -1;
    const int count = frame.n_total();
    for (int i = 0; i < count; ++i)
        top = std::max(top, tags[i]);
    next = tag_after(top);
}

} // namespace ATV::cpu::internal
