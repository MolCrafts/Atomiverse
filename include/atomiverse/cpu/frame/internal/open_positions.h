/// @file cpu/frame/internal/open_positions.h
/// @brief Positions of a molecule in open space, for one evaluation.
#pragma once

#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::internal {

/// @brief Lattice shift that the image flags of one atom stand for.
/// @param box Cell.
/// @param image Image flags, three per atom.
/// @param i Atom row.
/// @return Shift in the length unit of the cell.
inline Vec3 image_offset(const Box& box, Span<const ImageInt> image, int i) {
    return box.to_cartesian({static_cast<double>(image(i, 0)),
                             static_cast<double>(image(i, 1)),
                             static_cast<double>(image(i, 2))});
}

/// @brief Undoes the periodic wrap of the owned atoms while it lives.
///
/// A driver with a pair list puts every atom back into the cell, which tears a
/// molecule that crosses a face apart. A term without lattice sums needs the
/// molecule whole. The coordinates change in place, so spans held elsewhere
/// stay valid, and the destructor puts the wrapped ones back bit for bit.
class OpenPositions {
  public:
    /// @brief Where the whole molecule comes from.
    enum class From {
        /// The image flags of the atoms: the caller's own geometry, continued.
        /// Right for any size of molecule or cluster.
        images,
        /// The periodic image of each atom nearest to atom 0. Also joins a
        /// molecule that the caller gave torn, but is wrong for one wider than
        /// half the cell.
        first_atom,
    };

    /// @param frame Frame whose owned positions are rewritten.
    /// @param from Source of the shifts.
    OpenPositions(Frame& frame, From from) : frame_(frame) {
        const int n = frame.nlocal();
        const auto& box = frame.box;
        const bool flags = from == From::images && frame.has("atoms", "image")
                           && !frame.block("atoms").unset("image");
        const bool near = from == From::first_atom && n > 1 && box.length(0) > 0
                          && box.length(1) > 0 && box.length(2) > 0;
        if (!flags && !near)
            return;
        const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
                   z = frame.span(kAtom_z);
        const auto image = flags ? std::as_const(frame).span(kAtom_image)
                                 : Span<const ImageInt>{};
        for (int i = 0; i < n; ++i) {
            Vec3 shift{0, 0, 0};
            if (flags) {
                shift = image_offset(box, image, i);
            } else {
                const double rx = x[i] - x[0], ry = y[i] - y[0],
                             rz = z[i] - z[0];
                double sx = rx, sy = ry, sz = rz;
                box.min_image(sx, sy, sz);
                shift[0] = sx - rx;
                shift[1] = sy - ry;
                shift[2] = sz - rz;
            }
            if (shift[0] == 0 && shift[1] == 0 && shift[2] == 0)
                continue;
            moved_.push_back({i, {x[i], y[i], z[i]}});
            x[i] += shift[0];
            y[i] += shift[1];
            z[i] += shift[2];
        }
    }
    ~OpenPositions() {
        if (moved_.empty())
            return;
        const auto x = frame_.span(kAtom_x), y = frame_.span(kAtom_y),
                   z = frame_.span(kAtom_z);
        for (const auto& [i, r] : moved_) {
            x[i] = r[0];
            y[i] = r[1];
            z[i] = r[2];
        }
    }
    /// @brief Whether any atom stood in another periodic image.
    bool moved() const { return !moved_.empty(); }

    OpenPositions(const OpenPositions&) = delete;
    OpenPositions& operator=(const OpenPositions&) = delete;

  private:
    struct Moved {
        int row;
        StorageReal wrapped[3];
    };
    Frame& frame_;
    std::vector<Moved> moved_;
};

} // namespace ATV::cpu::internal
