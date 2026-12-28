#pragma once
#include "../harness/perf.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>
#include <vector>

namespace atv_perf::minimize
{
using namespace ATV;
inline constexpr double kLjCutoff = 2.5;
inline constexpr double kLjSkin = 0.3;
inline const double kFccA = std::cbrt(4.0 / 0.8); // fcc at reduced density 0.8
inline constexpr double kFccBasis[4][3] = {{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};

inline cpu::Frame lj_frame(int side)
{
    const int n = 4 * side * side * side;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * kFccA);
    for (int i = 0; i < n; ++i)
    {
        const int cell = i / 4;
        const int b = i % 4;
        const int layer = cell / (side * side);
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_x)[i] = (layer + kFccBasis[b][0] + 0.25 + 0.04 * std::sin(i * 1.7)) * kFccA;
        f.span(kAtom_y)[i] = ((cell / side) % side + kFccBasis[b][1] + 0.25 + 0.04 * std::sin(i * 2.3)) * kFccA;
        f.span(kAtom_z)[i] = (cell % side + kFccBasis[b][2] + 0.25 + 0.04 * std::sin(i * 3.1)) * kFccA;
    }
    return f;
}

// Prepare fresh frames outside the timer and measure a complete relaxation.
template <class RunCell>
BigInt measure_cell(atv_perf::Session& s, RunCell run)
{
    const int side = s.size(23);
    if (side * kFccA < 2 * (kLjCutoff + kLjSkin))
        throw atv_perf::UsageError("cell below twice cutoff + skin");
    s.warmup([&] {
        auto frame = lj_frame(side);
        run(frame);
    });
    std::vector<cpu::Frame> frames;
    frames.reserve(s.repeats());
    for (int k = 0; k < s.repeats(); ++k)
        frames.push_back(lj_frame(side));
    std::size_t next = 0;
    BigInt done = 0;
    s.measure(1, "run", [&] { done = run(frames[next++]); });
    s.metric("atoms", frames.back().nlocal(), "count");
    s.metric("completed", done, "count");
    return done;
}
} // namespace atv_perf::minimize
