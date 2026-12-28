/// @file cpu/dynamics/internal/move_origins.h
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

#include <array>
#include <utility>

namespace ATV::cpu::md::internal {

inline Vec3 image_offset(const Box& box, Span<ImageInt> image, int i) {
    return box.to_cartesian({static_cast<double>(image(i, 0)),
                             static_cast<double>(image(i, 1)),
                             static_cast<double>(image(i, 2))});
}

// Both backends snapshot unwrapped positions before the first drift.
// CPU stores by tag, CUDA also needs the initial row for direct indexing.
template <class Store>
void for_each_move_origin(Frame& frame, int n, int type_id, Store store) {
    const auto type = frame.span(kAtom_type);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto image = frame.span(kAtom_image);
    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    for (int i = 0; i < n; ++i) {
        if (type[i] != type_id)
            continue;
        const auto shift = image_offset(frame.box, image, i);
        store(i, tags[i],
              std::array<double, 3>{x[i] + shift[0], y[i] + shift[1],
                                    z[i] + shift[2]});
    }
}

} // namespace ATV::cpu::md::internal
