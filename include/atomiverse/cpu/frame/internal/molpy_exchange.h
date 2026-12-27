#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"

namespace ATV::cpu::internal {

/// Empty snapshots are meaningful for test-particle insertion.
enum class EmptyHost { reject, allow };

/// Import through the same schema checks even for a zero-row snapshot.
Frame materialize(const molrs::FrameRef& src, EmptyHost empty_host,
                  bool build_special = true);

/// Refresh geometry after the caller has verified identical atom identities
/// and bonded tables. Only coordinates and box are consumed by endpoint work.
void refresh_geometry(const molrs::FrameRef& src, Frame& frame);

} // namespace ATV::cpu::internal
