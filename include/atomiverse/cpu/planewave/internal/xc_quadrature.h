#pragma once

#include "atomiverse/cpu/planewave/internal/g_vector.h"

namespace ATV::cpu::pw::internal {
// Shared CPU/CUDA private XC quadrature. The density/band FFT is unchanged.
inline int xc_quadrature_dimension(int n, bool gga,
                                   const GVectorList* modes = nullptr) {
    if (modes && modes->explicit_fft_grid)
        return n;
    return 2 * (((gga ? 6 : 3) * n + 3) / 4);
}
} // namespace ATV::cpu::pw::internal
