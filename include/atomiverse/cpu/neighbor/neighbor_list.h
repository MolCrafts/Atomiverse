/// @file cpu/neighbor/neighbor_list.h
/// @brief NeighborList -- component wrapper for spatial index strategies.
///
/// @tparam Strategy Spatial indexing strategy (CellList, NSQ, etc.).
///
/// ## Rebuild cadence
///
/// | Argument | Default | Meaning |
/// |---|---|---|
/// | `skin` | unset | Verlet skin [length] |
/// | `every` | `1` | rebuild only when `ago % every == 0` |
/// | `delay` | `0` | rebuild only when `ago >= delay` |
/// | `check` | `true` | also require the displacement test |
///
/// An unset skin takes the default of the run's unit style: lj 0.3,
/// real/metal/electron 2.0, si 0.001, cgs/micro/nano 0.1. With `check` false
/// the list is rebuilt on every step that `every` and `delay` allow.
///
/// A delay is not safe for MD in general: a particle that moves more than half the skin inside the
/// delay window meets partners the list does not hold, and their force switches on mid-range. A DPD
/// fluid at dt = 0.04 τ heats up with `delay` 10 and holds its temperature with `delay` 0.
///
/// There is no neighbor-count limit: the CSR arena (`PairList::neighbors`)
/// grows on demand. The cell size is not exposed either: `CellList` derives it
/// from `cutoff + skin`.
///
/// A lattice-vector change larger than the skin, a halo-pad change, or a
/// subdomain change rebuilds immediately. A Berendsen rescaling smaller than
/// the skin does not — the affine coordinate change is visible to the
/// displacement test, whose trigger shrinks by the box-corner motion since the
/// last build (`core/neighbor_check.h`), and `CellList::build` still resizes
/// bins from the live box when a rebuild runs. The MD loop asks
/// `decide_reneighbor()` from `Runtime::step` and then either runs
/// `forward_comm` or `exchange+sort+borders+launch()` (build). `launch()`
/// always publishes a new version. At the start of a run it can reuse the
/// previous cell-list rows if every enumeration input still matches.
// Consumers request half or full lists; a half list can be derived from a full
// one.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/neighbor_check.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/neighbor/cell_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu
{

/// @brief Neighbor list component -- builds and maintains spatial index.
/// @tparam Strategy Spatial indexing strategy (CellList by default).
///
/// Rebuild cadence: with `check` on (default) the Verlet list is re-enumerated
/// only when `ago >= delay` *and* `ago % every == 0` *and* the max-displacement
/// skin check fires; with `check` off the displacement test is skipped and the
/// list rebuilds on *every* `every`/`delay`-eligible step. Between rebuilds the
/// stored CSR is reused verbatim. Runtime calls `decide_reneighbor` and invokes
/// `launch()` only when rebuilding; the decision scans owned positions only
/// when cadence permits. Defaults: `every=1`, `delay=0`, `check=true` (see the
/// table above).
template <typename Strategy = CellList>
class NeighborList : public cpu::Component, public cpu::NeighborProvider
{
  public:
    /// @brief Neighbor-list builds report under Neigh.
    /// @return `ProfileCategory::neigh`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::neigh; }
    [[nodiscard]] Role role() const override { return role_bit(RoleFlag::FrameImmutable); }

    /// @brief Positions and Newton ownership tags for every explicit image.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {
            GhostField::read_stable(kAtom_tag, "NeighborList"), GhostField::read_each_step(kAtom_x, "NeighborList"),
            GhostField::read_each_step(kAtom_y, "NeighborList"), GhostField::read_each_step(kAtom_z, "NeighborList")};
        return fields;
    }

    /// @param cutoff Interaction cutoff [Angstrom].
    /// @param skin Verlet skin width [length]; unset, the default of the run's
    ///        unit style (lj 0.3, real/metal 2.0, ...;
    ///        `units::UnitSystem::skin`), applied by the driver.
    /// @param every Attempt rebuild at most every N steps (default 1).
    /// @param delay Skip displacement check for this many steps after a rebuild
    ///        (default 0).
    /// @param check Displacement-gated rebuild (default `true`). `false` skips
    ///        the skin displacement test, so the list rebuilds on every
    ///        `every`/`delay`-eligible step.
    /// @throws std::invalid_argument for a skin that is negative or not finite,
    ///         `every` below 1 or a negative `delay`.
    explicit NeighborList(double cutoff, std::optional<double> skin = std::nullopt, int every = 1, int delay = 0,
                          bool check = true)
        : strategy_(cutoff, skin), skin_explicit_(skin.has_value()), cutoff_(cutoff), every_(every), delay_(delay),
          check_(check)
    {
        if (every < 1 || delay < 0)
            throw std::invalid_argument("NeighborList: `every` must be at least 1 and `delay` at least 0");
        pairs_.cutoff = cutoff;
        full_pairs_.cutoff = cutoff;
    }

    /// @brief Spatial reorder of owned atoms. Runtime applies it after exchange
    ///        and before borders. Default: enabled, nfreq=1000.
    /// @param nfreq Sort at the first reneighbor after this many MD steps.
    /// @param binsize Bin edge [Å]; unset, `0.5 * (cutoff + skin)`.
    /// @param enabled Master enable.
    void set_atom_sort(int nfreq, std::optional<double> binsize = std::nullopt, bool enabled = true)
    {
        if (enabled)
        {
            sort_state_.configure(nfreq, binsize);
        }
        else
        {
            sort_state_.disable();
        }
    }

    [[nodiscard]] std::string name() const override { return "neighbor_list"; }
    [[nodiscard]] bool verlet_engine() const override { return true; }

    /// @brief Supply side of the neighbor contract — the driver
    /// infrastructure scan probes this typed accessor, not `name()`.
    [[nodiscard]] const cpu::NeighborProvider* as_neighbor_provider() const override { return this; }

    /// @brief Mutable supply side, for a driver that configures the list.
    cpu::NeighborProvider* neighbor_provider() override { return this; }

    /// @brief Distance this list enumerates pairs out to [Angstrom]:
    /// `cutoff + skin`, exactly the radius `build()` hands the spatial index.
    ///
    /// The auto-injected MPI halo is sized from this, so the ghost shell covers
    /// the whole skin band rather than the interaction cutoff alone (see
    /// `NeighborProvider::neighbor_reach`).
    /// @return Enumeration radius [Angstrom].
    [[nodiscard]] AccReal supported_cutoff() const override { return cutoff_; }

    void apply_default_skin(double skin) override
    {
        if (!skin_explicit_ && skin != strategy_.skin())
        {
            lists_stale_ = true;
            strategy_.set_skin(skin);
        }
    }

    [[nodiscard]] AccReal neighbor_reach() const override { return static_cast<AccReal>(cutoff_ + strategy_.skin()); }

    void activate(cpu::Context& rt) override
    {
        rt.md.atom_sort = &sort_state_;
        rt.md.pair_list = want_half_ ? &pairs_ : nullptr;
        rt.md.full_pair_list = want_full_ ? &full_pairs_ : nullptr;
    }

    void configure_lists(bool half, bool full, bool ghost_rows = false) override
    {
        if (ghost_rows && !full)
            throw std::invalid_argument("ghost neighbour rows require a full list");
        if (half != want_half_ || full != want_full_ || ghost_rows != want_ghost_rows_)
        {
            want_half_ = half;
            want_full_ = full;
            want_ghost_rows_ = ghost_rows;
            lists_stale_ = true;
        }
    }

    /// @brief Decide whether this step rebuilds the list. Increments `ago_`.
    ///        Sort cadence is stamped from `LaunchContext::step` at the
    ///        sort site, not from this call.
    bool decide_reneighbor(cpu::Context& rt, cpu::Frame& frame, bool md_cadence) override
    {
        ++ago_;
        // `grid_stale()` is true on every NPT step (the cell matrix is
        // compared exactly). That must not bypass delay/check: a sub-skin
        // rescaling is absorbed by the Verlet list, and bin sizes are
        // refreshed inside `launch()` when a rebuild does happen.
        if (n_rebuilds_ == 0 || lists_stale_ || frame.nlocal() != saved_owned_ || frame.n_total() != saved_active_ ||
            strategy_.geometry_forces_rebuild(frame) ||
            (rt.md.dd && (rt.md.dd->partition_dirty || rt.md.dd->halo_generation != last_halo_generation_)))
            return true;
        // Minimization checks displacements on every step: every=1, delay=0,
        // check on.
        if (md_cadence && (ago_ < delay_ || ago_ % every_ != 0))
            return false;
        if (md_cadence && !check_)
            return true;
        const StorageReal* x = frame.span(kAtom_x);
        const StorageReal* y = frame.span(kAtom_y);
        const StorageReal* z = frame.span(kAtom_z);
        // The half-skin trigger shrinks by the motion of the box corners since
        // the last build.
        double cell_now[9];
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
                cell_now[3 * r + c] = frame.box.cell()(r, c);
        }
        const double limit = ATV::md::skin_trigger_sq(saved_cell_.data(), cell_now, strategy_.skin());
        if (limit < 0.0)
            return true;
        // Owners move continuously between rebuilds. Runtime wraps only before
        // exchange, never between checks.
        for (int i = 0; i < saved_owned_; ++i)
        {
            const double dx = x[i] - saved_positions_[i][0];
            const double dy = y[i] - saved_positions_[i][1];
            const double dz = z[i] - saved_positions_[i][2];
            if (dx * dx + dy * dy + dz * dz > limit)
                return true;
        }
        return false;
    }

    /// @brief Drop the spatial sort permanently (see `NeighborProvider`).
    void forbid_row_reordering() override { sort_state_.disable(); }

    void build(const cpu::BuildContext& ctx) override
    {
        reinit_strategy(ctx.runtime, ctx.frame);
        saved_positions_.reserve(ctx.frame.capacity());
        track_trials_ = std::is_same_v<Strategy, CellList> && ctx.runtime.mc.proposal != nullptr;
        if (track_trials_)
        {
            previous_.owned = -1;
            previous_.half.cutoff = previous_.full.cutoff = cutoff_;
            previous_.positions.reserve(ctx.frame.capacity());
            previous_.tags.reserve(ctx.frame.capacity());
        }
        if (track_trials_ || !ctx.frame.box.is_orthorhombic())
            saved_tags_.reserve(ctx.frame.capacity());
        ago_ = 0;
        n_rebuilds_ = 0;
        activate(ctx.runtime);
    }

    // Runtime is the sole caller that decides whether this rebuild operation
    // runs. Initial build happens after exchange/sort/borders, just like every
    // later rebuild; lifecycle allocation never publishes a pre-halo CSR.
    void launch(const cpu::LaunchContext& ctx) override
    {
        const bool changed_domain = strategy_dd_ != ctx.runtime.md.dd;
        if (changed_domain)
            reinit_strategy(ctx.runtime, ctx.frame);
        const int n_active = ctx.frame.n_total();
        if constexpr (std::is_same_v<Strategy, CellList>)
        {
            if (track_trials_ && (changed_domain || lists_stale_ || strategy_.grid_stale(ctx.frame)))
            {
                previous_.owned = -1;
                saved_owned_ = -1;
            }
        }
        strategy_.build(ctx.frame, n_active);
        // A fresh pass still bins the current Frame for strategy queries.
        // Only CellList defines its CSR entirely by these explicit rows.
        const bool initial =
            std::is_same_v<Strategy, CellList> && check_ && n_rebuilds_ == 0 && ctx.runtime.mpi_size == 1;
        const bool trial = track_trials_ && n_rebuilds_ != 0;
        if (trial)
            rotate_trial_lists_();
        if (!(initial || trial) || !same_rows_(ctx.frame))
        {
            // Do not reuse a partially written CSR after a failed rebuild.
            lists_stale_ = true;
            refresh_(ctx.frame, n_active);
            saved_owned_ = ctx.frame.nlocal();
            saved_active_ = n_active;
            const int count = (initial || track_trials_) ? n_active : saved_owned_;
            saved_positions_.resize(count);
            const StorageReal* x = ctx.frame.span(kAtom_x);
            const StorageReal* y = ctx.frame.span(kAtom_y);
            const StorageReal* z = ctx.frame.span(kAtom_z);
            for (int i = 0; i < count; ++i)
                saved_positions_[i] = Vec3{x[i], y[i], z[i]};
            for (int r = 0; r < 3; ++r)
            {
                for (int c = 0; c < 3; ++c)
                    saved_cell_[3 * r + c] = ctx.frame.box.cell()(r, c);
            }
            saved_tags_.clear();
            if (count > 0 && (track_trials_ || (initial && !ctx.frame.box.is_orthorhombic())))
            {
                const auto tags = std::as_const(ctx.frame).span(kAtom_tag);
                saved_tags_.assign(tags.data(), tags.data() + count);
            }
            lists_stale_ = false;
        }
        if (track_trials_ && n_rebuilds_ == 0)
        {
            // The setup list gives the halo size and the scratch
            // space used for speculative pair writes. Give the first trial
            // the same room without copying the accepted rows.
            const auto reserve_like = [](PairList& spare, const PairList& current) {
                spare.ilist.reserve(current.ilist.capacity());
                spare.numneigh.reserve(current.numneigh.capacity());
                spare.firstneigh.reserve(current.firstneigh.capacity());
                spare.neighbors.reserve(current.neighbors.capacity());
            };
            if (want_half_)
                reserve_like(previous_.half, pairs_);
            if (want_full_)
                reserve_like(previous_.full, full_pairs_);
            previous_.positions.reserve(n_active);
            previous_.tags.reserve(n_active);
        }
        // Consumers may also cache topology and coefficients by version.
        if (want_full_)
            ++full_pairs_.version;
        if (want_half_)
            ++pairs_.version;
        ago_ = 0;
        ++n_rebuilds_;
        last_halo_generation_ = ctx.runtime.md.dd ? ctx.runtime.md.dd->halo_generation : 0;
        activate(ctx.runtime);
    }

    void destroy(const cpu::DestroyContext& ctx) override
    {
        if (ctx.runtime.md.pair_list == &pairs_)
            ctx.runtime.md.pair_list = nullptr;
        if (ctx.runtime.md.full_pair_list == &full_pairs_)
            ctx.runtime.md.full_pair_list = nullptr;
        if (ctx.runtime.md.atom_sort == &sort_state_)
            ctx.runtime.md.atom_sort = nullptr;
    }

    /// @brief List publications since lifecycle build, including setup and restored trials.
    [[nodiscard]] int n_rebuilds() const { return n_rebuilds_; }

    /// @brief Displacement-check flag.
    [[nodiscard]] bool check() const { return check_; }

    /// @brief Verlet skin width [length] (unset, it resolves to the run
    /// style's default when the driver builds). Surfaced for the MD/Evaluate
    /// auto-injection path that extends the halo cutoff by the skin to keep
    /// ghosts stable across full-rebuild boundaries.
    [[nodiscard]] double skin() const { return strategy_.skin(); }

    /// @brief Access the current pair list (read-only).
    [[nodiscard]] const PairList& pairs() const { return pairs_; }

    /// @brief Access the underlying strategy.
    const Strategy& strategy() const { return strategy_; }

    /// @brief Resident heap bytes: the CSR neighbor list + the spatial index.
    /// Classified under the "Neighbor" category by the driver memory summary.
    [[nodiscard]] std::size_t memory_bytes() const override
    {
        return pairs_.bytes() + full_pairs_.bytes() + strategy_.bytes() + previous_.half.bytes() +
               previous_.full.bytes() + (saved_positions_.capacity() + previous_.positions.capacity()) * sizeof(Vec3) +
               (previous_.tags.capacity() + saved_tags_.capacity()) * sizeof(TagInt);
    }

  private:
    // A rejected trial normally returns to the geometry from two launches ago.
    // Rotate the CSR storage, keeping the version counters at their published
    // addresses. For a fixed grid the owner boundary, Cartesian rows (including
    // every image) and tags for Newton ownership determine both lists exactly.
    // Comparing them costs O(rows) instead of visiting every stencil candidate.
    void rotate_trial_lists_()
    {
        auto& old = previous_;
        std::swap(pairs_, old.half);
        std::swap(pairs_.version, old.half.version);
        std::swap(full_pairs_, old.full);
        std::swap(full_pairs_.version, old.full.version);
        saved_positions_.swap(old.positions);
        saved_tags_.swap(old.tags);
        std::swap(saved_owned_, old.owned);
        saved_active_ = static_cast<int>(saved_positions_.size());
    }

    // Exact equality, including the ordered halo, is stronger than the MD
    // displacement test. Triclinic half-list ownership also depends on tags.
    [[nodiscard]] bool same_rows_(const Frame& frame) const
    {
        if (lists_stale_ || frame.nlocal() != saved_owned_ || frame.n_total() != saved_active_ ||
            saved_positions_.size() != static_cast<std::size_t>(saved_active_))
            return false;
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                if (saved_cell_[3 * r + c] != frame.box.cell()(r, c))
                    return false;
            }
        }
        if ((track_trials_ || !frame.box.is_orthorhombic()) &&
            (saved_tags_.size() != saved_positions_.size() ||
             !std::ranges::equal(saved_tags_, std::span(frame.span(kAtom_tag).data(), saved_tags_.size()))))
            return false;
        const StorageReal* x = frame.span(kAtom_x);
        const StorageReal* y = frame.span(kAtom_y);
        const StorageReal* z = frame.span(kAtom_z);
        for (int i = 0; i < saved_active_; ++i)
        {
            const auto& p = saved_positions_[i];
            if (p[0] != x[i] || p[1] != y[i] || p[2] != z[i])
                return false;
        }
        return true;
    }

    /// Reuse one spatial index for the independently requested counting modes.
    void refresh_(cpu::Frame& f, int n_active)
    {
        const int n_local = f.nlocal();
        if (want_full_)
        {
            const int n_rows = n_local >= 0 && !want_ghost_rows_ ? n_local : n_active;
            strategy_.refresh_full(f, n_active, full_pairs_, n_rows);
            full_pairs_.inum = n_local;
        }
        if (want_half_)
        {
            if (want_full_)
            {
                strategy_.derive_half(f, n_active, full_pairs_, pairs_, n_local);
            }
            else
            {
                strategy_.refresh_half(f, n_active, pairs_, n_local);
            }
            pairs_.n_rows = n_active;
            pairs_.inum = n_local;
        }
    }

    /// @brief (Re-)initialise the underlying spatial-index strategy from
    /// the current frame.box.  Called from `build()` (one-time setup)
    /// and from `launch()` whenever `frame.box` has drifted enough that
    /// the cell-grid sizing is stale.
    void reinit_strategy(const cpu::Context& rt, cpu::Frame& f)
    {
        // The strategy is sized and filtered by the VERLET reach, not the
        // bare cutoff: a list built to `cutoff` alone drops every pair in
        // the skin band and stops being reusable between rebuilds.
        // (`skin()` is already resolved: explicit, or the style default the
        // driver applied, so this is exactly what the strategy derives.)
        const double cutoff_skin = cutoff_ + strategy_.skin();
        strategy_dd_ = rt.md.dd;
        if (strategy_dd_)
        {
            strategy_.init_extended(f, cutoff_skin, rt.md.dd, f.capacity());
        }
        else
        {
            strategy_.init(f, cutoff_skin);
        }
    }

    Strategy strategy_;
    bool skin_explicit_ = false;
    const md::mpi::DomainDecomposition* strategy_dd_ = nullptr;
    std::vector<Vec3> saved_positions_;
    std::vector<TagInt> saved_tags_;
    /// Cell at the last enumeration.
    std::array<double, 9> saved_cell_{};
    int saved_owned_ = -1;
    int saved_active_ = -1;
    PairList pairs_;
    PairList full_pairs_;
    struct TrialLists
    {
        PairList half;
        PairList full;
        std::vector<Vec3> positions;
        std::vector<TagInt> tags;
        int owned = -1;
    };
    TrialLists previous_;
    bool track_trials_ = false;
    md::AtomSortState sort_state_{}; ///< spatial sort (at reneighbor)
    bool want_half_ = true;
    bool want_full_ = false;
    bool want_ghost_rows_ = false;
    bool lists_stale_ = false;
    double cutoff_;
    int every_ = 1;
    int delay_ = 0;
    /// @brief Displacement-check flag. `true`: displacement-gated rebuild.
    /// `false`: rebuild on every `every`/`delay`-eligible step regardless of
    /// displacement.
    bool check_ = true;
    /// @brief Steps since the last enumeration, incremented by each decision.
    int ago_ = 0;
    /// @brief Completed list publications, including the initial setup launch.
    int n_rebuilds_ = 0;
    /// @brief Halo generation at the last enumeration, including self images.
    std::uint64_t last_halo_generation_ = 0;
};

} // namespace ATV::cpu
