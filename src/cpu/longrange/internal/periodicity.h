#pragma once

#include <stdexcept>

#include "atomiverse/cpu/frame/box.h"

namespace ATV::cpu::longrange::internal {

// The real-space halo omits images across open faces. The reciprocal sum
// must use the same boundary conditions.
inline void require_periodicity(const Box& box, bool slab = false) {
    const auto& p = box.periodic();
    if (!p[0] || !p[1] || (!slab && !p[2]))
        throw std::invalid_argument(
            slab ? "Slab Ewald requires periodic x and y"
                 : "3D reciprocal solver requires periodic x, y and z");
}

} // namespace ATV::cpu::longrange::internal
