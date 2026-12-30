/// @file cpu/neighbor/nearest_pairs.h
/// @brief Partners of an atom from the published list, each at its nearest periodic image.
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu
{

/// @brief The published list for a model that couples two atoms once.
///
/// The list holds every periodic image of a partner within the cutoff. That is
/// what a pair potential sums. Charge equilibration, induced dipoles and QM/MM
/// couple two atoms through their nearest image only, and need the owned row of
/// the partner. The two sums differ when a periodic cell is not wider than
/// twice the cutoff.
class NearestPairs
{
  public:
    /// @param ctx Launch context with the published list.
    /// @param mode Half visits a pair from one of its atoms, Full from both.
    /// @param cutoff Inclusive cutoff [length], which the list must cover.
    /// @param style Component name for the error messages.
    /// @throws std::runtime_error without a list, with one that is too short, or
    ///         if a partner can belong to another process.
    NearestPairs(const LaunchContext& ctx, NeighborListMode mode, double cutoff, const char* style)
        : frame_(ctx.frame),
          list_(mode == NeighborListMode::Half ? ctx.runtime.md.pair_list : ctx.runtime.md.full_pair_list),
          owner_(ctx.runtime.md.image_owner), n_local_(ctx.frame.nlocal()), cutoff_sq_(cutoff * cutoff),
          x_(ctx.frame.span(kAtom_x)), y_(ctx.frame.span(kAtom_y)), z_(ctx.frame.span(kAtom_z))
    {
        if (!list_ || list_->cutoff < cutoff || list_->inum != n_local_)
            throw std::runtime_error(std::string(style) + " needs a NeighborList that covers its cutoff");
        if (frame_.nghost() > 0 && (!owner_ || ctx.runtime.md.image_owner_rows != frame_.n_total()))
            throw std::runtime_error(std::string(style) + " needs all atoms on one process");
        double shortest = 0;
        for (int d = 0; d < 3; ++d)
        {
            if (!frame_.box.periodic()[d])
                continue;
            const double height = frame_.box.face_height(d);
            several_images_ |= height <= 2 * cutoff;
            shortest = shortest > 0 ? std::min(shortest, height) : height;
        }
        // Two images of an atom are at least one face height apart.
        same_image_sq_ = 0.25 * shortest * shortest;
    }

    /// @return The published list.
    [[nodiscard]] const PairList& list() const { return *list_; }

    /// @brief Test the images once, for a loop that walks the pairs many times at the same positions.
    ///
    /// Does nothing in a cell wider than twice the cutoff, where each partner has one image.
    /// @param store Receives the pairs that `for_each` walks from now on. It must outlive this object.
    void keep_nearest(PairList& store)
    {
        if (!several_images_)
            return;
        store.numneigh.resize(n_local_);
        store.firstneigh.resize(n_local_);
        store.neighbors.resize(list_->neighbors.size());
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n_local_; ++i)
        {
            store.firstneigh[i] = list_->firstneigh[i];
            int count = 0;
            for_each_row_(i, [&](int row, int, double, double, double, double) {
                store.neighbors[store.firstneigh[i] + count++] = row;
            });
            store.numneigh[i] = count;
        }
        list_ = &store;
        several_images_ = false;
    }

    /// @brief Visit the partners of one owned atom within the cutoff.
    /// @param i Owned row.
    /// @param visit Called as `visit(j, dx, dy, dz, r2)` with the owned row j and the displacement from j to i.
    ///        A distance that is not a number is passed on.
    /// @param select Optional predicate on the owned partner row. It runs before
    ///        distance and image tests, so it may see several candidates per atom.
    template <class Visit, class Select = std::nullptr_t>
    void for_each(int i, Visit&& visit, Select select = nullptr) const
    {
        for_each_row_(
            i, [&](int, int j, double dx, double dy, double dz, double r2) { visit(j, dx, dy, dz, r2); }, select);
    }

  private:
    template <class Visit, class Select = std::nullptr_t>
    void for_each_row_(int i, Visit&& visit, Select select = nullptr) const
    {
        const int* rows = list_->neighbors.data() + list_->firstneigh[i];
        for (int k = 0; k < list_->numneigh[i]; ++k)
        {
            const int row = rows[k];
            const int j = row < n_local_ ? row : owner_[row];
            if constexpr (!std::is_same_v<Select, std::nullptr_t>)
            {
                if (!select(j))
                    continue;
            }
            const double dx = x_[i] - x_[row];
            const double dy = y_[i] - y_[row];
            const double dz = z_[i] - z_[row];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > cutoff_sq_)
                continue;
            // Nothing closer than half the shortest face height has a nearer image.
            if (several_images_ && !(r2 < same_image_sq_) && !nearest_(i, j, dx, dy, dz))
                continue;
            visit(row, j, dx, dy, dz, r2);
        }
    }

    [[nodiscard]] bool nearest_(int i, int j, double dx, double dy, double dz) const
    {
        if (i == j)
            return false;
        // Take the displacement in one order: at a tie both ends must name the same image.
        const int a = std::min(i, j);
        const int b = std::max(i, j);
        double nx = x_[a] - x_[b];
        double ny = y_[a] - y_[b];
        double nz = z_[a] - z_[b];
        frame_.box.min_image(nx, ny, nz);
        const double sign = i == a ? 1 : -1;
        const double ex = dx - sign * nx;
        const double ey = dy - sign * ny;
        const double ez = dz - sign * nz;
        return !(ex * ex + ey * ey + ez * ez > same_image_sq_);
    }

    const Frame& frame_;
    const PairList* list_;
    const int* owner_;
    int n_local_; ///< Kept here: the frame looks it up by name.
    double cutoff_sq_;
    double same_image_sq_ = 0;
    bool several_images_ = false;
    const StorageReal* x_;
    const StorageReal* y_;
    const StorageReal* z_;
};

} // namespace ATV::cpu
