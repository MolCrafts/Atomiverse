#pragma once

#include "atomiverse/cpu/replica/replica_expansion.h"
#include <span>

namespace ATV::cpu::internal
{
/// Cartesian geometries in the initial Frame's tag order. The caller retains
/// the aligned interiors and final image, unchanged, through the run.
class PrescribedBand final : public ReplicaExpansion
{
  public:
    PrescribedBand(const Frame& initial, std::span<const Frame> tail);
    [[nodiscard]] int n_replicas() const override { return static_cast<int>(tail_.size()) + 1; }
    [[nodiscard]] std::vector<Replica> expand(const Frame& initial) const override;
    void collapse(const std::vector<Replica>& replicas, Frame& out) const override;

  private:
    std::span<const Frame> tail_;
};
} // namespace ATV::cpu::internal
