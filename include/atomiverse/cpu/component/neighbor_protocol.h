/// @file cpu/component/neighbor_protocol.h
/// @brief NeighborConsumer / NeighborProvider — opt-in protocols for the
///        neighbor-list contract. CUDA-free header.
///
/// Kept out of `Component`: the consumer side
/// (pair styles, real-space electrostatics) and the supply side
/// (`cpu::NeighborList`) are disjoint populations, so they get two
/// independent protocols — mirroring the halo protocol's send/recv split.
/// A component that participates inherits the protocol alongside
/// `Component` and overrides the matching `as_*` accessor to return
/// `this`; the driver infrastructure scan probes those typed accessors —
/// no `dynamic_cast`, no `name()` matching.
// Consumers request half or full lists.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/unit_system.h"

namespace ATV::cpu
{

class Frame;
struct Context;

/// Each consumer selects its counting convention independently.
enum class NeighborListMode
{
    Half,
    Full
};

/// @brief Consumer side of the neighbor-list contract: a component that
///        requires a neighbor structure covering its interaction cutoff.
///
/// The category drivers throw at `build()` when a consumer is registered
/// without a neighbor structure. `Runtime` sizes `ctx.md.comm` from
/// `NeighborProvider::neighbor_reach()`.
class NeighborConsumer
{
  public:
    virtual ~NeighborConsumer() = default;

    /// @brief Interaction cutoff the neighbor list must cover [Å].
    ///
    /// Return `0` to declare "consumer without a cutoff" — the missing-NL
    /// gate still applies, but halo sizing skips this component (the pre-protocol
    /// zero-hint semantics).
    /// @return Cutoff radius [Å]; `0` = no cutoff declared.
    [[nodiscard]] virtual AccReal neighbor_cutoff() const = 0;

    /// @brief Convert interaction and halo radii to the provider's length unit.
    /// @param run Unit system of the driver that owns the list.
    /// @return Identity for consumers already parameterized in run units.
    [[nodiscard]] virtual units::Conversion cutoff_conversion(const units::UnitSystem& /*run*/) const { return {}; }

    /// @brief Record continuous molecular coordinates before periodic wrapping and sorting.
    /// @param frame Owned rows in the driver's length unit.
    virtual void before_neighbor_wrap(const Frame& /*frame*/) const {}

    /// @brief Prepare cell-dependent storage before halo refresh or rebuild.
    /// @param frame Current geometry, including any deformation since the last force.
    virtual void prepare_neighbor_cell(const Frame& /*unused*/) const {}

    [[nodiscard]] virtual NeighborListMode neighbor_list_mode() const { return NeighborListMode::Half; }

    /// @brief Require neighbour rows centred on ghosts as well as owners.
    /// Independent of full/half pair counting; ordinary full lists (e.g. SW)
    /// only need owned centres. Supported for full lists.
    [[nodiscard]] virtual bool requires_ghost_neighbor_rows() const { return false; }

    /// @brief How far the MPI halo must reach for this component [Å].
    ///
    /// Defaults to the interaction cutoff, which is right for any style whose atoms
    /// only ever need their OWN neighbours: a pair style touches `j` within `r_c` of
    /// an owned `i`, and a ghost shell of `r_c` supplies every such `j`.
    ///
    /// A consumer may require a wider coordinate dependency independently of
    /// pair counting or ghost-centred rows. EAM exchanges density/derivatives
    /// and SW enumerates triplets at owned centres; both need only r_c.
    ///
    /// @return Halo radius [Å]; `0` = no halo requirement declared.
    [[nodiscard]] virtual AccReal halo_cutoff() const { return neighbor_cutoff(); }
};

/// @brief Supply side of the neighbor-list contract: a component that
///        builds and publishes the neighbor structure.
///
/// Publishes independent half/full views in Context. Providers receive the
/// current consumer requirements and the driver's row-order constraints.
class NeighborProvider
{
  public:
    virtual ~NeighborProvider() = default;

    /// Publish this provider's borrowed views/cadence for the active Plan.
    virtual void activate(Context& /*unused*/) {}

    /// Compile the union of current consumers; replacement, not sticky opt-in.
    /// A provider supporting only half lists must reject a full-list request.
    virtual void configure_lists(bool half, bool full, bool ghost_rows = false)
    {
        (void)half;
        if (full || ghost_rows)
            throw std::runtime_error("neighbor provider does not support full lists");
    }

    /// @brief Forbid the spatial reorder of owned rows for the rest of this
    ///        provider's life.
    ///
    /// **Monte Carlo requires this.** An MC trial move is a transaction whose
    /// changeset is a set of frame ROWS (`mc::Transaction` records "row `r`
    /// looked like this"), and the neighbour rebuild runs *inside* the trial —
    /// the list is bound at `sampling::Phase::energy`, ahead of the evaluator
    /// that scores the proposal. A reorder landing between `record_touch` and
    /// `rollback` therefore splices a saved row over a completely unrelated
    /// atom. Two atoms end up on top of each other, the sampler's bookkeeping
    /// energy stops describing the configuration it actually holds, and every
    /// later trial is rejected against an overlap it cannot see: the Markov
    /// chain freezes at whatever state it was in, with no error and no NaN.
    ///
    /// A spatial sort is a cache optimisation; correctness of the sampler is
    /// not negotiable against it.
    virtual void forbid_row_reordering() = 0;

    /// @brief Largest interaction cutoff safely supported during list reuse.
    /// @return Interaction radius [Å], excluding the displacement skin.
    [[nodiscard]] virtual AccReal supported_cutoff() const = 0;

    /// @brief Total pair enumeration distance, including the displacement skin.
    /// Runtime also includes this distance in the communication halo.
    /// @return Enumeration radius [Å], at least supported_cutoff().
    [[nodiscard]] virtual AccReal neighbor_reach() const = 0;

    /// @brief The skin follows the unit style: the driver hands the style's
    ///        default skin [length] before it validates or builds. A provider
    ///        constructed with an explicit skin (or without a skin of its own)
    ///        keeps what it has.
    virtual void apply_default_skin(double skin) { (void)skin; }

    /// @brief Validate the radii and return the allowed relative displacement.
    [[nodiscard]] double validated_skin() const
    {
        const double cutoff = supported_cutoff();
        const double reach = neighbor_reach();
        if (!std::isfinite(cutoff) || cutoff < 0 || !std::isfinite(reach) || reach < cutoff)
        {
            throw std::runtime_error("neighbor provider requires finite nonnegative interaction "
                                     "cutoff "
                                     "and enumeration reach >= interaction cutoff");
        }
        return reach - cutoff;
    }

    /// @brief Reject a consumer whose interaction radius consumes the skin.
    void validate_coverage(const NeighborConsumer& consumer, const std::string& provider_name,
                           const std::string& consumer_name, const units::UnitSystem& run) const
    {
        (void)validated_skin();
        const double supported = supported_cutoff();
        const double required = consumer.cutoff_conversion(run)(consumer.neighbor_cutoff());
        if (!std::isfinite(required) || required < 0 || required > supported)
        {
            throw std::runtime_error("neighbor provider '" + provider_name + "' supports interaction cutoff " +
                                     std::to_string(supported) + ", but consumer '" + consumer_name + "' requires " +
                                     std::to_string(required) + "; the Verlet skin is not interaction coverage");
        }
    }

    /// @brief Reneighbor decision — one `nflag` for the whole step.
    ///
    /// Verlet calls this *before* exchange/borders so migrate, halo full
    /// rebuild, and the neighbor CSR rebuild share one gate. Default `true`
    /// (always reneighbor) is conservative for providers that have no
    /// Verlet cadence. `NeighborList` overrides with delay/every/check.
    ///
    /// @param rt Runtime context; the implementation writes nothing here
    ///        (the caller stores the bool on `rt.md.reneighbor`).
    /// @param frame Positions for the optional skin displacement test.
    /// @param md_cadence `true` under MD, where `delay` / `every` / `check`
    ///        apply. `false` for linear workflows: a minimization checks
    ///        displacements on every pass, so a large line-search step cannot
    ///        hide inside the delay window.
    /// @return `true` if this step should exchange + borders + rebuild.
    virtual bool decide_reneighbor(Context& rt, Frame& frame, bool md_cadence)
    {
        (void)rt;
        (void)frame;
        (void)md_cadence;
        return true;
    }
};

} // namespace ATV::cpu
