/// @file cpu/frame/pbc.h
/// @brief Periodic-boundary wrap for owned atoms.
///
/// Runtime calls `wrap_owned` before neighbor/communication rebuilds
/// so owned atoms lie in the primary fractional cell. Ghost rows are untouched;
/// `CommBrick` rebuilds them with the selected periodic image shifts.
#pragma once

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Wrap owned Cartesian positions into the primary periodic cell and
///        count each lattice translation into the image flags.
///
/// A row moved by \(-H\mathbf n\) gains \(\mathbf n\) in `kAtom_image`, so the
/// unwrapped position \(\mathbf r + H\,\mathrm{image}\) is unchanged by the
/// wrap (unwrapped-coordinate consumers: `FixEfield` energy, transport). The
/// bookkeeping is `Box::wrap_into`'s, exact for any cell shape. Ghost rows
/// retain their halo-selected images. Runtime invokes this only at a
/// communication/neighbor rebuild, never during ordinary integration.
/// @param frame   Frame whose owned rows are wrapped.
/// @param n_owned Owned row count.
inline void wrap_owned(cpu::Frame& frame, int n_owned) {
    StorageReal* __restrict sp_x = frame.span(kAtom_x);
    StorageReal* __restrict sp_y = frame.span(kAtom_y);
    StorageReal* __restrict sp_z = frame.span(kAtom_z);
    const bool no_images = frame.block("atoms").unset("image");
    ImageInt* __restrict image = frame.span(kAtom_image).data();
    // A row is one wrap: a thread needs thousands before the team pays for
    // its fork and join (`device::team_for`).
    constexpr int kRowsPerThread = 8192;
    [[maybe_unused]] const int team = device::team_for(n_owned, kRowsPerThread);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int i = 0; i < n_owned; ++i) {
        double x = sp_x[i], y = sp_y[i], z = sp_z[i];
        frame.box.wrap_into(x, y, z, image + 3 * static_cast<std::size_t>(i));
        sp_x[i] = x;
        sp_y[i] = y;
        sp_z[i] = z;
    }
    // Image flags the caller did not give are a result only once an atom
    // crossed a face.
    if (no_images
        && std::all_of(image, image + 3 * static_cast<std::size_t>(n_owned),
                       [](ImageInt n) { return n == 0; }))
        frame.block("atoms").mark_unset("image");
}

} // namespace md
} // namespace cpu
} // namespace ATV
