#pragma once

#include <stdexcept>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"

namespace ATV::cpu::internal
{

// Membership follows the Frame through sorts and periodic borders. Resolve
// the pointer for one launch only. Without a selection every pair couples.
struct SoftCross
{
    const int* groups;

    SoftCross(const Frame& frame, bool cross_only) : groups(cross_only ? frame.span(kAtomGroupMask).data() : nullptr) {}

    [[nodiscard]] bool coupled(int i, int j) const { return groups == nullptr || groups[i] != groups[j]; }

    static void validate(const Frame& frame)
    {
        constexpr auto message =
            "cross_only requires one integer atoms.group_mask per atom: 1 for solute or 2 for solvent";
        const auto& columns = frame.block("atoms").columns();
        const auto column = columns.find(kAtomGroupMask.key);
        if (column == columns.end() || column->second.dtype() != kAtomGroupMask.dtype || column->second.cols() != 1)
            throw std::invalid_argument(message);
        if (!(column->second.flags() & kColMigrate))
        {
            throw std::invalid_argument("cross_only requires atoms.group_mask to follow atoms through sorting. "
                                        "Set kColMigrate in ColumnSpec::flags when inserting the column.");
        }
        const auto mask = frame.span(kAtomGroupMask);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            if (mask[i] != 1 && mask[i] != 2)
                throw std::invalid_argument(message);
        }
    }
};

} // namespace ATV::cpu::internal
