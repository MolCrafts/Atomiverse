/// @file src/cpu/semiempirical/dftb2_workspace_forces.h
/// @brief Save probe coordinates and size 3ob force buffers.
#pragma once

#include "dftb2_workspace_state.h"

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{

inline void DFTB2::Workspace::copy_positions(const Frame& frame)
{
    const int n = frame.nlocal();
    for (auto& axis : probe_positions)
        axis.resize(n);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    for (int i = 0; i < n; ++i)
    {
        double a = x[i];
        double b = y[i];
        double c = z[i];
        if (owner->boundary_ == DftbBoundary::lattice)
            frame.box.wrap_into(a, b, c, nullptr);
        probe_positions[0][i] = static_cast<StorageReal>(a);
        probe_positions[1][i] = static_cast<StorageReal>(b);
        probe_positions[2][i] = static_cast<StorageReal>(c);
    }
}

inline void DFTB2::Workspace::prepare_force_3ob(const Frame& frame)
{
    if ((!lc && owner->sk_set_ == DftbSkSet::MioSketch) || frame.nlocal() == 0)
        return;
    const int orbitals = lc ? lc->offsets.back() : offsets_3ob.back();
    if (!force_3ob || !force_3ob->fits(orbitals, pairs))
        force_3ob.emplace(orbitals, pairs);
}

} // namespace ATV::cpu::semiempirical
