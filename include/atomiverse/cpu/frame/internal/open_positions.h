/// @file cpu/frame/internal/open_positions.h
/// @brief Positions of a molecule in open space, for one evaluation.
#pragma once

#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::internal
{

/// @brief Lattice shift that the image flags of one atom stand for.
/// @param box Cell.
/// @param image Image flags, three per atom. A plain pointer, so a parallel loop may call this.
/// @param i Atom row.
/// @return Shift in the length unit of the cell.
inline Vec3 image_offset(const Box& box, const ImageInt* image, int i)
{
    const ImageInt* flags = image + 3 * static_cast<std::ptrdiff_t>(i);
    return box.to_cartesian(
        {static_cast<double>(flags[0]), static_cast<double>(flags[1]), static_cast<double>(flags[2])});
}

/// @brief Undoes the periodic wrap of the owned atoms while it lives.
///
/// A driver with a pair list puts every atom back into the cell, which tears a
/// molecule that crosses a face apart. A term without lattice sums needs the
/// molecule whole. The image flags of the atoms give the caller's own geometry
/// back, continued, for any size of molecule or cluster. The coordinates
/// change in place, so spans held elsewhere stay valid. The flags are zero
/// meanwhile, so a second guard or a copy of the Frame moves nothing again. The
/// destructor puts coordinates and flags back bit for bit.
class OpenPositions
{
  public:
    /// @param frame Frame whose owned positions are rewritten.
    explicit OpenPositions(Frame& frame) : frame_(frame)
    {
        if (!frame.has("atoms", "image") || frame.block("atoms").unset("image"))
            return;
        const auto& box = frame.box;
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto z = frame.span(kAtom_z);
        const auto image = frame.span(kAtom_image);
        const auto flags = std::as_const(frame).span(kAtom_image);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const Vec3 shift = image_offset(box, flags, i);
            if (shift[0] == 0 && shift[1] == 0 && shift[2] == 0)
                continue;
            moved_.push_back({i, {x[i], y[i], z[i]}, {image(i, 0), image(i, 1), image(i, 2)}});
            x[i] += shift[0];
            y[i] += shift[1];
            z[i] += shift[2];
            for (int d = 0; d < 3; ++d)
                image(i, d) = 0;
        }
    }
    // NOLINTNEXTLINE(bugprone-exception-escape): the columns were resolved in the constructor and are still there
    ~OpenPositions()
    {
        if (moved_.empty())
            return;
        const auto x = frame_.span(kAtom_x);
        const auto y = frame_.span(kAtom_y);
        const auto z = frame_.span(kAtom_z);
        const auto image = frame_.span(kAtom_image);
        for (const auto& [i, r, flags] : moved_)
        {
            x[i] = r[0];
            y[i] = r[1];
            z[i] = r[2];
            for (int d = 0; d < 3; ++d)
                image(i, d) = flags[d];
        }
    }
    /// @brief Whether any atom stood in another periodic image.
    [[nodiscard]] bool moved() const { return !moved_.empty(); }

    OpenPositions(const OpenPositions&) = delete;
    OpenPositions& operator=(const OpenPositions&) = delete;

  private:
    struct Moved
    {
        int row;
        StorageReal wrapped[3];
        ImageInt image[3];
    };
    Frame& frame_;
    std::vector<Moved> moved_;
};

} // namespace ATV::cpu::internal
