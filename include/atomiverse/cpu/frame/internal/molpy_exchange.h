#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>

#include "atomiverse/cpu/frame/molpy_exchange.h"

namespace ATV::cpu::internal
{

/// Empty snapshots are meaningful for test-particle insertion.
enum class EmptyHost
{
    reject,
    allow
};

// A geometry-only plan can reuse column storage. Metadata always starts
// from the pristine schema for this atom count.
struct GeometryStorage
{
    std::optional<Frame> frame;
    MetaMap defaults;
    bool reusable = false;
};

// Read-only contiguous views held by the binding during materialization.
// A missing entry uses the owned molcxx reader.
struct AtomViews
{
    // Local direct bonded passes only read positions and topology. Existing
    // spectator columns can stay on the caller's Frame in the same units.
    bool qm_intermediate = false;
    // A wall or slab evaluator can permit a nonperiodic cell axis.
    std::array<bool, 3> allowed_open_axes{};
    bool direct_bonded = false;
    // A topology-free evaluation may need only proof of tag uniqueness.
    bool defer_tag_index = false;
    // An open solute may use a finite nonperiodic cell for neighbor bins.
    bool open_solute = false;
    GeometryStorage* storage = nullptr;
    std::unordered_map<std::string_view, std::span<const std::uint64_t>> bonds;
    std::unordered_map<std::string_view, std::span<const double>> real;
    std::unordered_map<std::string_view, std::span<const std::int32_t>> integer;
};

/// Convert once for all exported fields, including immutable columns of replaced rows.
/// An empty result means the source already has the destination units.
std::optional<Frame> converted_for_export(const Frame& src, const molrs::FrameRef& dst);

/// Export to the same Frame from which the validated input views came.
void write_back(const Frame& src, molrs::FrameRef& dst, bool restore_original_units, const AtomViews& views);

/// Only a minimization run can consume a Cartesian fixed mask.
enum class FixedAtoms
{
    reject,
    import_mask
};

/// Bonded forces need endpoints but no nonbonded exclusion shells.
enum class SpecialList
{
    build,
    omit
};

/// Import through the same schema checks even for a zero-row snapshot.
/// A previous run may donate its index. Check every tag against this input
/// before using it. When supplied, indexed_tags is the exact row order
/// used to build the donated index. A run profile requests conversion after validation.
/// `elsewhere` names the blocks another importer reads from the same frame.
Frame materialize(const molrs::FrameRef& src, EmptyHost empty_host, TagIndex index = {},
                  std::optional<std::string_view> run_profile = std::nullopt,
                  std::span<const std::string_view> elsewhere = {}, FixedAtoms fixed = FixedAtoms::reject,
                  SpecialList special = SpecialList::build, bool qm_mask = false, const AtomViews& views = {},
                  std::span<const TagInt> indexed_tags = {}, std::array<bool, 3> reflecting = {},
                  const ColKey<int>* binary_mask = nullptr);

/// Refresh geometry after the caller has verified identical atom identities
/// and bonded tables. Only coordinates and box are consumed by endpoint work.
/// A supplied staging span receives the three coordinate columns instead of
/// the frame so a device consumer can import directly into pinned memory.
void refresh_geometry(const molrs::FrameRef& src, Frame& frame, std::span<StorageReal> staging = {});

} // namespace ATV::cpu::internal
