#pragma once

#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/minimize/global_reduce.h"

namespace ATV::cpu::minimizer::internal
{

// Feed the existing collective parameter check. A disconnected atom can have
// finite force and virial even when its coordinates cannot be remapped.
inline bool invalid_cell_state(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const int n = owned_count(ctx);
    int invalid = 0;
#pragma omp parallel for simd schedule(static) reduction(| : invalid) if (parallel : n >= kParallelMinElements)
    for (int i = 0; i < n; ++i)
    {
        invalid |= static_cast<int>(!std::isfinite(x[i])) | static_cast<int>(!std::isfinite(y[i])) |
                   static_cast<int>(!std::isfinite(z[i]));
    }
    const double volume = f.box.volume();
    return (invalid != 0) || !std::isfinite(f.meta.get(kEnergy)) || !(volume > 0) || !std::isfinite(volume);
}

} // namespace ATV::cpu::minimizer::internal
