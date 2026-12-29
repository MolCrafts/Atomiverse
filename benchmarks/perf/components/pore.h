/// @file benchmarks/perf/components/pore.h
/// @brief Reduced LJ fluid inside a cylindrical wall, periodic along z.
#pragma once

#include "host.h"
#include <limits>

namespace atv_perf::component
{
inline const double pore_spacing = std::cbrt(1.0 / 0.8);
inline const double pore_center = 24 * pore_spacing;

/// @brief Vary the number of axial layers while keeping the wall and density fixed.
inline cpu::Frame pore(int layers)
{
    if (layers < 6)
        throw UsageError("the pore needs --size >= 6 for the neighbor cutoff");
    std::vector<std::array<int, 2>> sites;
    for (int y = -19; y <= 19; ++y)
        for (int x = -19; x <= 19; ++x)
            if (x * x + y * y <= 19.75 * 19.75)
                sites.push_back({x, y});
    const int count = static_cast<int>(sites.size());
    if (layers > std::numeric_limits<int>::max() / count)
        throw UsageError("too many pore layers");
    cpu::Frame frame(count * layers);
    frame.box = cpu::Box::orthorhombic(2 * pore_center, 2 * pore_center, layers * pore_spacing);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const auto [x, y] = sites[i % count];
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = pore_center + x * pore_spacing;
        frame.span(kAtom_y)[i] = pore_center + y * pore_spacing;
        frame.span(kAtom_z)[i] = (i / count + 0.5) * pore_spacing;
    }
    std::mt19937_64 rng(37291); // NOLINT(bugprone-random-generator-seed): fixed thermal start
    std::normal_distribution<double> thermal(0, std::sqrt(0.1));
    for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        auto v = values(frame, key);
        std::ranges::generate(v, [&] { return thermal(rng); });
        const double mean = std::accumulate(v.begin(), v.end(), 0.) / static_cast<double>(v.size());
        for (auto& value : v)
            value -= mean;
    }
    return frame;
}

inline constexpr Workload kPore{pore, 40, 100, 0.001};
} // namespace atv_perf::component
