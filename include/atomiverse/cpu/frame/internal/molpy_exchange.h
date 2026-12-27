#pragma once

#include <array>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>

#include "atomiverse/cpu/frame/molpy_exchange.h"

namespace ATV::cpu::internal {

/// Empty snapshots are meaningful for test-particle insertion.
enum class EmptyHost { reject, allow };

// Read-only contiguous views held by the binding during materialization.
// A missing entry uses the owned molcxx reader.
using AtomViews = std::unordered_map<std::string_view, std::span<const double>>;

/// Only a minimization run can consume a Cartesian fixed mask.
enum class FixedAtoms { reject, import_mask };

/// Bonded forces need endpoints but no nonbonded exclusion shells.
enum class SpecialList { build, omit };

/// Import through the same schema checks even for a zero-row snapshot.
/// A previous run may donate its index. Check every tag against this input
/// before using it. A run profile requests conversion after validation.
/// `elsewhere` names the blocks another importer reads from the same frame.
Frame materialize(const molrs::FrameRef& src, EmptyHost empty_host,
                  TagIndex index = {},
                  std::optional<std::string_view> run_profile = std::nullopt,
                  std::span<const std::string_view> elsewhere = {},
                  FixedAtoms fixed = FixedAtoms::reject,
                  SpecialList special = SpecialList::build,
                  bool qm_mask = false, const AtomViews& views = {},
                  std::array<bool, 3> reflecting = {});

/// Refresh geometry after the caller has verified identical atom identities
/// and bonded tables. Only coordinates and box are consumed by endpoint work.
/// A supplied staging span receives the three coordinate columns instead of
/// the frame so a device consumer can import directly into pinned memory.
void refresh_geometry(const molrs::FrameRef& src, Frame& frame,
                      std::span<StorageReal> staging = {});

} // namespace ATV::cpu::internal
