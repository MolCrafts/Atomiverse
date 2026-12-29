#pragma once

#include <cstdint>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::path::internal
{

/// Real cyclic modes, with contiguous x, y, z atom batches in each row.
/// The modal state persists between observations to avoid forward transforms.
class PimdModes
{
  public:
    PimdModes(const Frame& initial, int beads, double mass, double thermal_energy, double spring, double trap,
              std::uint64_t seed);
    static double link(int mode, int beads);
    void advance(double time);
    [[nodiscard]] double basis(int bead, int mode) const;
    static double basis(int bead, int mode, int beads);

    // One row per mode with the x, y, z atom batches. A thermostat acts on the velocities.
    [[nodiscard]] std::span<double> positions() { return q_; }
    [[nodiscard]] std::span<const double> positions() const { return q_; }
    [[nodiscard]] std::span<double> velocities() { return v_; }
    [[nodiscard]] std::span<const double> velocities() const { return v_; }

  private:
    std::vector<double> q_, v_;
    int beads_;
    std::size_t width_;
    std::vector<double> frequency_;
};

} // namespace ATV::cpu::path::internal
