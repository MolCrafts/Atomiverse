#pragma once
#include "atomiverse/cpu/scf/internal/dhf_jk.h"
#include "rys_pair.h"

namespace ATV::cpu::scf::internal
{
// Each derivative of an s or p component is one raised function plus
// a lower s term only for a matching p axis. The original primitive
// normalization stays in both contractions.
inline int shifted(int l, int component, int axis, bool lower)
{
    if (lower)
        return component == axis ? 0 : -1;
    if (!l)
        return axis;
    constexpr int index[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    return index[component][axis];
}

// Each shift changes the primitive weights and angular momentum. Prepare
// its Gaussian products once for all kets, using its own Coulomb norm
// for the same roundoff screening as the undifferentiated pair.
struct DhfJK::Bra
{
    ShellBlockPair pair;
    std::vector<RysPair> shifts;
};

} // namespace ATV::cpu::scf::internal
