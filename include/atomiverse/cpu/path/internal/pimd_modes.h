#pragma once

#include <cstdint>
#include <vector>

#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV::cpu::path::internal {

/// Real cyclic modes, with contiguous x, y, z atom batches in each row.
/// The modal state persists between observations to avoid forward transforms.
class PimdModes {
  public:
    PimdModes(const Frame& initial, int beads, double mass,
              double thermal_energy, double spring, double trap,
              std::uint64_t seed);
    void advance(double time);
    void reconstruct(ReplicaSet& band);

    // Internal numerical boundary for deterministic mode tests.
    std::vector<double> q, v;
    std::vector<double> basis;

  private:
    int beads_;
    std::size_t width_;
    std::vector<double> frequency_, position_, velocity_;
};

} // namespace ATV::cpu::path::internal
