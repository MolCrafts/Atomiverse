#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"

namespace ATV::cpu::internal {

/// Empty snapshots are meaningful for test-particle insertion.
enum class EmptyHost { reject, allow };

/// Import through the same schema checks even for a zero-row snapshot.
Frame materialize(const molrs::FrameRef& src, EmptyHost empty_host,
                  bool qm_mask = false);

} // namespace ATV::cpu::internal
