#pragma once

#include "atomiverse/cpu/replica/replica_set.h"
#include <array>
#include <span>

namespace ATV::cpu::path::internal {

// The driver owns the validated, tag-aligned physical ring for our lifetime.
class RpmdContraction {
  public:
    static void validate(int physical, int contracted);
    RpmdContraction(ReplicaSet& ring, int contracted);
    void project();
    Frame& copy(int a) { return copies_.at(a); }
    const Frame& copy(int a) const { return copies_.at(a); }
    // Combine with freshly evaluated fast forces, or replace stale forces.
    void expand(bool add_fast);
    std::span<const double> slow_force(int bead, int axis) const;

  private:
    ReplicaSet& ring_;
    int p_, m_, n_;
    // IdentityReplication requires two replicas. A centroid needs only one.
    std::vector<Frame> copies_;
    // Refresh these pointers serially after evaluator setup or column changes.
    std::vector<std::array<StorageReal*, 3>> physical_q_, contracted_q_;
    std::vector<std::array<AccReal*, 3>> physical_f_, contracted_f_;
    std::vector<double> projection_, expansion_, slow_;
};

} // namespace ATV::cpu::path::internal
