/// @file cpu/dynamics/atom_sort.h
/// @brief Spatial reordering of **owned** atoms.
///
/// ## Placement
///
/// | Concern | Owns |
/// |---|---|
/// | **Which rank owns which atoms** | `DomainDecomposition` (MPI brick / RCB) |
/// | **Spatial sort within a rank** | **this module**, triggered at **reneighbor** |
/// | **Neighbor CSR construction** | `NeighborList` / `CellList` |
///
/// Runtime sorts between exchange and borders at the first reneighbor after
/// `nfreq` steps, for serial and MPI. Reordering owned rows rebuilds tag maps
/// and invalidates local-index caches before ghost creation.
#pragma once

#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/halo.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::md
{

// DomainDecomposition lives in md::mpi (see domain.h).
using mpi::DomainDecomposition;

/// @brief Runtime state of the spatial atom sort.
///
/// Owned by `NeighborList`, published non-owning as `ctx.md.atom_sort`.
/// Runtime applies it between exchange and borders for every topology.
/// The clock is the Driver's `LaunchContext::step`, not a
/// counter incremented on every communication opportunity — Minimize
/// line-search re-evaluates forces at a frozen step and must not walk
/// the cadence.
class AtomSortState
{
  public:
    /// @brief Choose the cadence and request a sort at the next reneighbor.
    /// @param nfreq Sort at the first reneighbor after this many steps, >= 1.
    ///        1 sorts at every rebuild.
    /// @param binsize Bin edge > 0 [Å]. Half the neighbor cutoff when absent.
    void configure(int nfreq, std::optional<double> binsize = {})
    {
        if (nfreq < 1)
            throw std::invalid_argument("AtomSortState: nfreq must be >= 1");
        if (binsize && (!(*binsize > 0.0) || !std::isfinite(*binsize)))
            throw std::invalid_argument("AtomSortState: binsize must be finite and > 0 [Å]");
        nfreq_ = nfreq;
        binsize_ = binsize;
        enabled_ = true;
        next_sort_ = 0;
    }

    /// @brief Never reorder rows.
    void disable() noexcept { enabled_ = false; }

    /// @brief Steps between sorts.
    [[nodiscard]] int nfreq() const noexcept { return nfreq_; }
    /// @brief Chosen bin edge [Å], if any.
    [[nodiscard]] std::optional<double> binsize() const noexcept { return binsize_; }
    /// @brief Whether rows may be reordered.
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    /// @brief Bin edge [Å] for a neighbor cutoff.
    /// @param neighbor_cutoff Reach of the neighbor list [Å].
    [[nodiscard]] double resolved_binsize(double neighbor_cutoff) const
    {
        return binsize_.value_or(0.5 * neighbor_cutoff);
    }

    /// @brief Stamp the step of the loop.
    /// @param step `LaunchContext::step`.
    void advance_to(BigInt step) noexcept { step_ = step; }

    /// @brief True when this opportunity should run a spatial sort.
    [[nodiscard]] bool due() const noexcept { return enabled_ && step_ >= next_sort_; }

    /// @brief Start the wait for the next sort at the stamped step.
    void mark_sorted() noexcept { next_sort_ = step_ + nfreq_; }

  private:
    int nfreq_ = 1000;
    std::optional<double> binsize_;
    bool enabled_ = true;
    BigInt step_ = 0;
    BigInt next_sort_ = 0; ///< Zero requests a sort during the initial setup.
};

/// @brief Spatially bin owned atoms `[0, n_local)` and reorder migrate columns.
///
/// Only touches `kColMigrate` columns via `Block::copy_row` cycles (same
/// migration discipline as halo/migrate). Ghost rows are left in place.
///
/// @param f        Frame (mutated).
/// @param n_local  Owner count (do not include ghosts).
/// @param binsize  Spatial bin edge [Å] (must be > 0).
/// @return true if any atom moved (false if already sorted / n_local < 2).
bool sort_owned_atoms(Frame& f, int n_local, double binsize);

/// @brief After a successful sort: rebuild owner tag map + bump generation.
///
/// Call only when ghosts are about to be rebuilt (CommBrick full borders) or
/// when there are no ghosts (serial). Zeroing `n_ghost` without invalidating
/// the swap table makes CommBrick layout checks fail.
///
/// A reorder invalidates every cached row index in the process, and the two
/// places that hold them are the DD's `tag_to_local` and the **Frame's own tag
/// index**. Those are not the same lifetime: the Frame index is published even
/// when no decomposition exists, and a component that resolves tags per step
/// (`FixSettle`) reads it, not the DD's. So the Frame side is republished
/// unconditionally — an early return on `dd == nullptr` left it naming the
/// pre-sort rows, which is silent corruption rather than a failure. (No
/// in-tree pipeline reaches here with a null `dd` today; that is exactly why
/// it would not have been noticed.)
///
/// Runtime invokes this after exchange and sorting, immediately before borders
/// reconstructs the communicator's send lists. A direct caller can supply its
/// Halo to invalidate stored row indices immediately.
///
/// @param dd Domain decomposition (may be null — the DD half is then skipped).
/// @param f  Frame after sort.
/// @param swaps Halo swap table whose stored row indices the reorder just
///        invalidated, or null when borders immediately rebuilds it.
/// @param clear_ghosts If true, drop ghost bookkeeping (pre-borders path).
inline void notify_sorted(DomainDecomposition* dd, Frame& f, comm::Halo* swaps, bool clear_ghosts = true)
{
    // Sendlists / ghost counts name rows that have just moved; the swap
    // geometry (faces, neighbours, pbc flags, slab bands) survives a
    // reorder untouched.
    if (clear_ghosts && swaps)
        swaps->invalidate();
    if (dd)
    {
        // Rebuild owner half of tag_to_local; drop the ghost half when borders
        // redo it.
        dd->tag_to_local.clear();
        if (clear_ghosts)
        {
            dd->ghost_tags.clear();
            f.set_nghost(0);
            ++dd->halo_generation; // ghost slots invalid
        }
        const int n = f.nlocal();
        // Always rebuild owner tag map after reorder (bonded + gather).
        dd->tag_to_local.reserve(static_cast<std::size_t>(n));
        const TagInt* tag = std::as_const(f).span(kAtom_tag);
        for (int i = 0; i < n; ++i)
            dd->tag_to_local.emplace(tag[i], i);
        // Invalidate BondedTupleCache and any other local-index caches.
        ++dd->neighbor_generation;
    }
    else if (clear_ghosts)
    {
        f.set_nghost(0);
    }
    const int n_owned = f.nlocal();
    f.clear_tag_index();
    f.rebuild_tag_index(0, n_owned);
}

} // namespace ATV::cpu::md
