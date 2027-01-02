#pragma once

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "dftb2_molecular_rows.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{
// The molecular Coulomb terms need every atom, even beyond the SK cutoffs.
// Share one full list on unwrapped positions, separate from periodic images.
class MolecularRows
{
  public:
    MolecularRows(bool needed, const Frame& frame, const LaunchContext* mounted, double minimum_reach = 0.)
        : context_(mounted)
    {
        if (!needed)
            return;
        const int n = frame.nlocal();
        if (mounted)
        {
            const auto& md = mounted->runtime.md;
            if (const auto* list = md.full_pair_list;
                list && (frame.nghost() > 0 || (md.image_owner && md.image_owner_rows > n)))
            {
                auto& rows = owned_.emplace();
                prepare(rows, n);
                resolve(*mounted, rows);
            }
            return;
        }
        Frame positions(n);
        positions.box = Box{};
        double diameter2 = 0.;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto* column = frame.span(key).data();
            if (!std::all_of(column, column + n, [](StorageReal value) { return std::isfinite(value); }))
                throw std::invalid_argument("DFTB: non-finite molecular coordinate");
            if (n == 0)
                continue;
            std::copy_n(column, n, positions.span(key).data());
            const auto [lo, hi] = std::minmax_element(column, column + n);
            const double span = static_cast<double>(*hi) - *lo;
            diameter2 += span * span;
        }
        // Open-shell DFTB3 can share these rows with a longer D3 cutoff in Frame units.
        provider_.emplace(std::max(std::sqrt(diameter2) * 1.001 + .01, minimum_reach), .01);
        snapshot_.emplace(positions, *provider_);
        context_ = &local_.emplace(snapshot_->context());
    }

    // A compact snapshot survives nested charge solves. Sorted owner rows
    // give reproducible contractions regardless of provider or image order.
    class Owners
    {
      public:
        void resize(std::size_t n)
        {
            seen_.resize(n);
            partners_.resize(n * (n - 1));
        }

        void read(const LaunchContext& ctx, const char* method)
        {
            dftb2::molecular_partners(ctx, partners_, seen_, method);
            const auto width = seen_.size() - 1;
            for (std::size_t a = 0; a < seen_.size(); ++a)
                std::ranges::sort(std::span{partners_}.subspan(a * width, width));
        }

        [[nodiscard]] std::span<const int> operator[](int a) const
        {
            const auto width = seen_.size() - 1;
            return std::span{partners_}.subspan(a * width, width);
        }

        // Complete coverage and absence of self imply exactly a lower owners.
        [[nodiscard]] std::span<const int> lower(int a) const { return (*this)[a].first(a); }
        [[nodiscard]] std::span<const int> upper(int a) const { return (*this)[a].subspan(a); }

      private:
        std::vector<int> partners_, seen_;
    };

    [[nodiscard]] const LaunchContext* context() const { return context_; }
    /// Rows of owned atoms. Each partner appears once, also when the list names it through a periodic image.
    [[nodiscard]] const PairList* list() const
    {
        if (owned_)
            return &*owned_;
        return context_ ? context_->runtime.md.full_pair_list : nullptr;
    }

    static void prepare(PairList& rows, int n)
    {
        rows.ilist.resize(n);
        rows.numneigh.resize(n);
        rows.firstneigh.resize(n);
        rows.neighbors.resize(static_cast<std::size_t>(n) * (n - 1));
    }

    // Collapse periodic images to their owners. The caller supplies storage
    // for n rows of n-1 partners. Reuse ilist for the per-row visit stamps.
    template <class Error = std::runtime_error>
    static void resolve(const LaunchContext& ctx, PairList& rows)
    {
        const int n = ctx.frame.nlocal();
        const auto& md = ctx.runtime.md;
        if (ctx.frame.nghost() > 0 && (!md.image_owner || md.image_owner_rows < ctx.frame.n_total()))
            throw std::runtime_error("DFTB needs all atoms of the molecule on one rank");
        // A converted Frame may contain only owned positions while the
        // original list still indexes the driver's periodic images.
        dftb2::molecular_partners<Error>(ctx, rows.neighbors, rows.ilist, "DFTB",
                                         ctx.frame.nghost() == 0 ? md.image_owner_rows : 0);
        rows.inum = rows.n_rows = n;
        rows.cutoff = md.full_pair_list->cutoff;
        rows.version = md.full_pair_list->version;
        std::iota(rows.ilist.begin(), rows.ilist.end(), 0);
        for (int i = 0; i < n; ++i)
        {
            rows.firstneigh[i] = i * (n - 1);
            rows.numneigh[i] = n - 1;
        }
        rows.total_pairs = static_cast<int>(rows.neighbors.size());
    }

  private:
    std::optional<PairList> owned_;
    std::optional<NeighborList<>> provider_;
    std::optional<FramePairs> snapshot_;
    std::optional<LaunchContext> local_;
    const LaunchContext* context_;
};
} // namespace ATV::cpu::semiempirical::internal
