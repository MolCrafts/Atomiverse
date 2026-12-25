/// @file core/internal/force_argument_revision.h
#pragma once

#include <array>
#include <bit>
#include <cstdint>

namespace ATV::internal {

/// Track host-side edits to a constant vector and its optional type selector.
/// A hash can lose simultaneous sign changes. Compare each argument exactly
/// and expose only the generation to the force and graph caches.
class ForceArgumentRevision {
  public:
    std::uint64_t observe(double x, double y, double z, int type = 0) noexcept {
        const std::array bits{std::bit_cast<std::uint64_t>(x),
                              std::bit_cast<std::uint64_t>(y),
                              std::bit_cast<std::uint64_t>(z)};
        if (!valid_ || bits != bits_ || type != type_) {
            bits_ = bits;
            type_ = type;
            valid_ = true;
            ++generation_;
        }
        return generation_;
    }

  private:
    std::array<std::uint64_t, 3> bits_{};
    std::uint64_t generation_ = 0;
    int type_ = 0;
    bool valid_ = false;
};

} // namespace ATV::internal
