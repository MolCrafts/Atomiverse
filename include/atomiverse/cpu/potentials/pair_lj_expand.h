#pragma once

#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu {

/// @brief Single-type Lennard-Jones evaluated at signed distance r − delta.
/// Excludes r >= cutoff + delta. Coincident sites and r = delta are singular.
class PairLJExpand final : public Pair {
  public:
    /// @brief Construct a LAMMPS lj/expand interaction in run units.
    /// @param epsilon Positive well depth [energy].
    /// @param sigma Positive LJ scale [length].
    /// @param delta Signed displacement [length], greater than −cutoff.
    /// @param cutoff Positive nominal cutoff [length].
    /// @param energy_shift Subtract ordinary LJ at cutoff + delta. This can
    /// leave an energy discontinuity for nonzero delta.
    PairLJExpand(double epsilon, double sigma, double delta, double cutoff,
                 bool energy_shift = true);

    /// @brief Identify this interaction.
    /// @return The pair style name.
    std::string name() const override { return "lj/expand"; }

    /// @brief Allow minimum-image evaluation without a list.
    /// @return Null because the list is optional on a single rank.
    const NeighborConsumer* as_neighbor_consumer() const override {
        return nullptr;
    }

    /// @brief Reserve pair scratch and reset the row partition.
    /// @param ctx Build context containing frame capacity.
    void build(const BuildContext& ctx) override { loop_.build(ctx); }

  private:
    void compute(const LaunchContext& ctx) override;
    double epsilon_, sigma_sq_, delta_, shift_ = 0;
    md::PairLoop loop_;
};

} // namespace ATV::cpu
