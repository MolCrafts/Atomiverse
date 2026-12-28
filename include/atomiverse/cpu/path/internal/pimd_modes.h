#pragma once

#include <cstdint>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::path::internal {

/// Real cyclic modes, with contiguous x, y, z atom batches in each row.
/// The modal state persists between observations to avoid forward transforms.
class PimdModes {
  public:
    PimdModes(const Frame& initial, int beads, double mass,
              double thermal_energy, double spring, double trap,
              std::uint64_t seed);
    static double link(int mode, int beads);
    void advance(double time);
    double basis(int bead, int mode) const;
    static double basis(int bead, int mode, int beads);

    // Internal numerical boundary for deterministic mode tests.
    std::vector<double> q, v;
    const int beads_;

  private:
    std::size_t width_;
    std::vector<double> frequency_;
};

} // namespace ATV::cpu::path::internal
