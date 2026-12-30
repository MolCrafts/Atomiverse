/// @file cpu/potentials/bonded_cache.h
/// @brief `BondedTupleCache` — resolved-tuple cache shared by the bonded
///        force kernels (BondHarmonic / AngleHarmonic / DihedralMultiHarmonic).
///
/// The topology stores partner atoms as **global tags**. Local row indices are stable between
/// topology-relevant events, so each kernel keeps one cache of resolved local-index tuples and
/// resolves the tags again only when the cache goes stale.
///
/// **Staleness contract:** `Frame::row_revision()` changes whenever a row
/// may hold a different atom — migration (`CommBrick::exchange`), ghost
/// rebuilds (`borders`), spatial sort, MC insert/delete, rebinding — and
/// stays put across position-only halo refreshes. Frame identity and the
/// atom-block generation catch rebinding and topology/schema changes. The
/// check is O(1).
///
/// Missing partners are recorded while rebuilding; require_complete() checks
/// every rank before the partial tuple set can be used for a force evaluation.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/owned_range.h"

#include "atomiverse/cpu/potentials/internal/bonded_types.h"

namespace ATV::cpu::md
{

/// @brief Resolved bonded tuples (flat int array, fixed stride).
///
/// Layout: `stride` ints per tuple, kernel-defined (e.g. bond: `{i, j,
/// type}`; angle: `{i, j, k, type}`; dihedral: `{i, j, k, l, type}`).
struct BondedTuples
{
    /// @brief Flattened resolved tuples (local row indices + type).
    std::vector<int> flat;

    /// @brief Force rows the tuples write, 1 + their largest atom row. A
    ///        kernel that records it zeroes and reduces only these rows of
    ///        its chunk buffers (one rank resolves to owned rows, not the
    ///        ghost shell).
    int rows = 0;

    /// @brief Tuples dropped at the last rebuild (partner outside halo).
    std::uint64_t dropped_at_build = 0;
};

/// @brief `BondedTuples` with the Frame state they were resolved from.
struct BondedTupleCache : BondedTuples
{
    /// @brief Return the local key, or no key for another style's tuple.
    [[nodiscard]] std::optional<int> coefficient(int id) const
    {
        return types_ ? types_->coefficient(id, style_) : std::optional<int>{id};
    }

    /// @brief Invalidate resolved rows while retaining coefficients and storage.
    void invalidate() { built_ = false; }

    /// @brief True when the cache must be rebuilt before use.
    /// @param ctx Launch context (reads `dd` generation counters).
    [[nodiscard]] bool stale(const cpu::LaunchContext& ctx) const
    {
        return !built_ || frame_ != &ctx.frame || row_revision_ != ctx.frame.row_revision() ||
               block_generation_ != ctx.frame.block("atoms").generation();
    }

    /// @brief Record the Frame and row identity used to resolve these tuples.
    void mark_built(const cpu::LaunchContext& ctx)
    {
        built_ = true;
        frame_ = &ctx.frame;
        row_revision_ = ctx.frame.row_revision();
        block_generation_ = ctx.frame.block("atoms").generation();
    }

    /// @brief Fail together before any rank computes an incomplete force field.
    /// Called by every rank even when its cache has no local tuples.
    void require_complete([[maybe_unused]] const cpu::LaunchContext& ctx, const char* kernel,
                          std::string_view invalid = {}) const
    {
        // Give malformed topology priority over missing partners in the same reduction.
        constexpr int complete = 0;
        constexpr int missing_partner = 1;
        constexpr int invalid_topology = 2;
        int failure = dropped_at_build ? missing_partner : complete;
        if (!invalid.empty())
            failure = invalid_topology;
#ifdef ATV_HAS_MPI
        if (multi_rank_dd(ctx.runtime))
            MPI_Allreduce(MPI_IN_PLACE, &failure, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
        if (failure == invalid_topology)
        {
            throw std::runtime_error(std::string(kernel) + ": " +
                                     (invalid.empty() ? "invalid topology on another rank" : std::string(invalid)));
        }
        if (failure == missing_partner)
        {
            throw std::runtime_error(std::string(kernel) + ": bonded partner is absent from owned/ghost rows; "
                                                           "check topology tags and increase the communication halo");
        }
    }

    /// @brief Drop contents and force a rebuild on next use.
    void clear()
    {
        flat.clear();
        flat.shrink_to_fit();
        rows = 0;
        dropped_at_build = 0;
        built_ = false;
        frame_ = nullptr;
    }

  private:
    friend class ATV::cpu::internal::BondedTypes;
    void assign(std::shared_ptr<const ATV::cpu::internal::BondedTypes> types, int style)
    {
        if (types_ || built_)
            throw std::logic_error("bonded types may only be assigned once before building");
        types_ = std::move(types);
        style_ = style;
    }
    std::shared_ptr<const ATV::cpu::internal::BondedTypes> types_;
    int style_ = 0;
    const cpu::Frame* frame_ = nullptr;
    std::uint64_t row_revision_ = 0;
    std::uint64_t block_generation_ = 0;
    bool built_ = false;
};

} // namespace ATV::cpu::md
