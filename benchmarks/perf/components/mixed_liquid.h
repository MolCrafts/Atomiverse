/// @brief Tagged mixture for cross-group soft-core interactions.
#pragma once

#include "atomiverse/cpu/frame/group_mask.h"
#include "host.h"

namespace atv_perf::component
{
inline cpu::Frame mixed_liquid(int side)
{
    cpu::Frame frame = crystal(side);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    const auto group = values(frame, cpu::kAtomGroupMask);
    const auto charge = values(frame, kAtom_charge);
    // A central 4 x 4 x 4 solute has 32 charges of either sign at every size.
    const auto central = [side](int k) { return k >= side / 2 - 2 && k < side / 2 + 2; };
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        group[i] = central(i % side) && central(i / side % side) && central(i / side / side) ? 1 : 2;
        charge[i] = i % 2 == 0 ? 0.75 : -0.75;
    }
    return frame;
}

inline constexpr Workload kMixedLiquid{mixed_liquid, 36, 10, 1e-5, true, 0.75};
} // namespace atv_perf::component
