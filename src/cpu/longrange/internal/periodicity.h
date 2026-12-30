#pragma once

#include <stdexcept>

#include "atomiverse/cpu/frame/box.h"

namespace ATV::longrange::internal
{

// The real-space halo omits images across open faces. The reciprocal sum
// must use the same boundary conditions.
inline void require_periodicity(const cpu::Box& box, bool slab = false)
{
    const auto& p = box.periodic();
    if (!p[0] || !p[1] || p[2] == slab)
    {
        throw std::invalid_argument(slab ? "Slab reciprocal solver requires periodic x and y and open z"
                                         : "3D reciprocal solver requires periodic x, y and z");
    }
}

} // namespace ATV::longrange::internal
