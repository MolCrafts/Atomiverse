#pragma once
#include "atomiverse/cpu/path/internal/local_pile.h"
#include "atomiverse/cpu/replica/replica_set.h"
#include <optional>

namespace ATV::cpu::path::internal
{
// The exact free propagator is circulant. Store one row for free motion or
// one per atom in a trap, shared across all three Cartesian directions.
class RpmdModes
{
  public:
    RpmdModes(ReplicaSet& band, double omega, double time, double trap, double mass_scale,
              std::optional<LocalPile> pile = std::nullopt);
    void pile_half_step();
    void kick(double half_dt);
    /// Kick, unless half_dt is zero, then rotate the free or trapped ring.
    void advance(double half_dt);

  private:
    struct Rotation
    {
        double c = 0, d = 0, k = 0;
    };
    struct Axis
    {
        StorageReal *q, *v;
        AccReal* f;
    };
    std::vector<Rotation> rows_;
    std::vector<Axis> axes_;
    std::vector<double> q_, v_, inverse_mass_;
    std::optional<LocalPile> pile_;
    std::vector<double> basis_, root_mass_, inverse_root_mass_;
    int n_, p_;
    bool trapped_;
};
} // namespace ATV::cpu::path::internal
