/// @file cuda/frame/internal/open_positions.cuh
/// @brief Positions of a molecule in open space, read on the device.
///
/// The integrators put every atom back into the cell, which tears a molecule
/// that crosses a face apart. A term without lattice sums reads the molecule
/// whole through these functions into its own coordinates. The Frame columns
/// stay as they are, because other terms of the step read them.
///
/// @see cpu::internal::OpenPositions for the CPU guard with the same two rules
#pragma once

#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::internal {

/// @brief Lattice shift that the image flags of atom `i` stand for: the
///        caller's own geometry, continued. Right for any size of molecule.
/// @param box Resolved cell (`Box::current`); no cell gives no shift.
/// @param image Image flags, three per atom.
/// @param i Atom row.
/// @return Shift in the length unit of the cell.
__device__ __forceinline__ double3 image_offset(const Box& box,
                                                const ImageInt* image, int i) {
    const double n[3] = {double(image[3 * i]), double(image[3 * i + 1]),
                         double(image[3 * i + 2])};
    const auto row = [&](int d) {
        return box.cell[3 * d] * n[0] + box.cell[3 * d + 1] * n[1]
               + box.cell[3 * d + 2] * n[2];
    };
    return {row(0), row(1), row(2)};
}

/// @brief Position of atom `i` moved by `image_offset`.
/// @param a Atom columns.
/// @param box Resolved cell.
/// @param i Atom row.
/// @return Position in the length unit of the Frame.
__device__ __forceinline__ double3 open_position(const Frame::Atoms& a,
                                                 const Box& box, int i) {
    const auto shift = image_offset(box, a.image, i);
    return {load_position(a.x, a.x_corr, i) + shift.x,
            load_position(a.y, a.y_corr, i) + shift.y,
            load_position(a.z, a.z_corr, i) + shift.z};
}

/// @brief Periodic image of atom `i` nearest to atom 0. Also joins a molecule
///        that the caller gave torn, but is wrong for one wider than half the
///        cell.
/// @copydetails open_position
__device__ __forceinline__ double3 position_near_first(const Frame::Atoms& a,
                                                       const Box& box, int i) {
    const double3 r = {load_position(a.x, a.x_corr, i),
                       load_position(a.y, a.y_corr, i),
                       load_position(a.z, a.z_corr, i)};
    if (!(box.length(0) > 0 && box.length(1) > 0 && box.length(2) > 0))
        return r;
    const double dx = r.x - load_position(a.x, a.x_corr, 0),
                 dy = r.y - load_position(a.y, a.y_corr, 0),
                 dz = r.z - load_position(a.z, a.z_corr, 0);
    double sx = dx, sy = dy, sz = dz;
    box.min_image(sx, sy, sz);
    return {r.x + (sx - dx), r.y + (sy - dy), r.z + (sz - dz)};
}

} // namespace ATV::cuda::internal
