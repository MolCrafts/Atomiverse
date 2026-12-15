#pragma once

#include "atomiverse/cpu/planewave/internal/g_vector.h"

namespace ATV::cpu::pw::internal {
/// @brief Extent of the XC quadrature grid along one axis, shared by the CPU
///        and CUDA SCF, virial and stress paths.
///
/// An explicit `fft_grid` (`density_modes.explicit_fft_grid`) evaluates XC on
/// the density mesh itself, as QE's `v_xc` does on its dense grid. Automatic
/// grids oversample the non-polynomial functional: even extents of at least
/// 1.5x the base for LSDA and 3x for GGA. The density/band FFT is unchanged.
/// @param n Base density FFT extent along the axis (points).
/// @param gga Whether the functional depends on the density gradient.
/// @param density_modes The density G-sphere whose mesh @p n belongs to.
/// @return XC quadrature extent along the axis (points).
inline int xc_quadrature_dimension(int n, bool gga,
                                   const GVectorList& density_modes) {
    if (density_modes.explicit_fft_grid)
        return n;
    return 2 * (((gga ? 6 : 3) * n + 3) / 4);
}
} // namespace ATV::cpu::pw::internal
