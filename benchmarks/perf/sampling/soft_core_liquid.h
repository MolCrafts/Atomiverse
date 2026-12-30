/// @brief Periodic liquid configurations shared by soft-core sampling measurements.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace atv_perf::soft_core
{
inline constexpr int side = 37;
inline constexpr double spacing = 120.0 / side;
inline const double sigma = spacing * std::cbrt(0.8);

inline std::vector<ATV::cpu::Frame> liquid(int snapshots)
{
    using namespace ATV;
    constexpr int n = side * side * side;
    std::vector<cpu::Frame> frames;
    frames.reserve(snapshots);
    for (int id = 0; id < snapshots; ++id)
    {
        auto& frame = frames.emplace_back(n);
        frame.box = cpu::Box::cubic(side * spacing);
        for (int i = 0; i < n; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_mass)[i] = 12;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_charge)[i] = i == n - 1 ? 0 : (i % 2 ? .5 : -.5);
            // Reproducible jitter on a 1/2048 nm grid, exact in single precision.
            auto coordinate = [&](int axis, int cell) {
                auto h = static_cast<std::uint32_t>(i + 1 + n * (3 * id + axis)) * 2654435761U;
                h = (h ^ (h >> 16)) * 2246822519U;
                const double x = spacing * (cell + .5) + .15 * (h / 2147483648. - 1);
                return std::round(x * 204.8) / 204.8;
            };
            frame.span(kAtom_x)[i] = coordinate(0, i % side);
            frame.span(kAtom_y)[i] = coordinate(1, i / side % side);
            frame.span(kAtom_z)[i] = coordinate(2, i / side / side);
        }
    }
    return frames;
}
} // namespace atv_perf::soft_core
