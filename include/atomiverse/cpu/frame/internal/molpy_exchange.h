#pragma once

#include <optional>

#include "atomiverse/cpu/frame/molpy_exchange.h"

namespace ATV::cpu::internal {

/// Empty snapshots are meaningful for test-particle insertion.
enum class EmptyHost { reject, allow };

/// Import through the same schema checks even for a zero-row snapshot.
Frame materialize(const molrs::FrameRef& src, EmptyHost empty_host,
                  std::optional<std::string_view> target_profile = std::nullopt,
                  TagIndex* previous_index = nullptr);

} // namespace ATV::cpu::internal
