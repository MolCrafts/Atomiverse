/// @file cpu/frame/box_simd.h
/// @brief SIMD batch overload for `cpu::Box::min_image_batch`.
///
/// Split out from `cpu/frame/box.h` so that other consumers can use Box without
/// pulling in the SIMD headers.
///
/// Uses the same nearest-integer reduction as scalar Box::min_image,
/// including displacements spanning multiple cell lengths.
#pragma once

#include <xsimd/xsimd.hpp>

#include "atomiverse/cpu/frame/box.h"

namespace ATV::cpu
{

template <class B>
inline void Box::min_image_batch(B& bdx, B& bdy, B& bdz) const noexcept
{
    assert(ortho_ && "min_image_batch is orthorhombic-only");
    const B v_lx(cell_(0, 0));
    const B v_ly(cell_(1, 1));
    const B v_lz(cell_(2, 2));
    // Use the same cached reciprocals as min_image, including at image ties.
    if (periodic_[0] && periodic_[1] && periodic_[2])
    {
        bdx -= v_lx * xsimd::nearbyint(bdx * inv_lx_);
        bdy -= v_ly * xsimd::nearbyint(bdy * inv_ly_);
        bdz -= v_lz * xsimd::nearbyint(bdz * inv_lz_);
        return;
    }
    if (periodic_[0])
        bdx -= v_lx * xsimd::nearbyint(bdx / v_lx);
    if (periodic_[1])
        bdy -= v_ly * xsimd::nearbyint(bdy / v_ly);
    if (periodic_[2])
        bdz -= v_lz * xsimd::nearbyint(bdz / v_lz);
}

} // namespace ATV::cpu
