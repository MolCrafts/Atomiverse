#pragma once

#include <array>
#include <bit>
#include <cstdint>

namespace ATV::internal {
/// Track the exact inputs to the first Verlet kick and captured field kernels.
/// Comparing the tuple avoids collisions when multiple signs change together.
class DfieldRevision {
  public:
    std::uint64_t update(double x, double y, double z, bool feedback) noexcept {
        const std::array<std::uint64_t, 4> parameters{
            std::bit_cast<std::uint64_t>(x), std::bit_cast<std::uint64_t>(y),
            std::bit_cast<std::uint64_t>(z), feedback};
        if (parameters != last_) {
            last_ = parameters;
            ++revision_;
        }
        return revision_;
    }

  private:
    std::array<std::uint64_t, 4> last_{};
    std::uint64_t revision_ = 0;
};
} // namespace ATV::internal
