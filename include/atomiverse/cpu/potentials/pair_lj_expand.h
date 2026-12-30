#pragma once

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu
{

/// @brief Single-type Lennard-Jones evaluated at signed distance r − delta.
/// Excludes r >= cutoff + delta. Coincident sites and r = delta are singular.
class PairLJExpand final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Construct an expanded (radially shifted) LJ interaction in run
    ///        units.
    /// @param epsilon Positive well depth [energy].
    /// @param sigma Positive LJ scale [length].
    /// @param delta Signed displacement [length], greater than −cutoff.
    /// @param cutoff Positive nominal cutoff [length].
    /// @param energy_shift Subtract ordinary LJ at cutoff + delta. This can
    /// leave an energy discontinuity for nonzero delta.
    PairLJExpand(double epsilon, double sigma, double delta, double cutoff, bool energy_shift = true);

    /// @brief Identify this interaction.
    /// @return The pair style name.
    [[nodiscard]] std::string name() const override { return "lj/expand"; }

    /// @brief Physical pair cutoff.
    /// @return Nominal cutoff plus delta [length].
    [[nodiscard]] AccReal pair_cutoff() const { return cutoff_; }

    /// @brief Ask the driver for a neighbor list.
    /// @return This interaction.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }

    /// @brief Radius the neighbor list has to cover.
    /// @return Physical cutoff [length].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }

    /// @brief Assign this force to the pair level of rRESPA.
    /// @return Pair force term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }

    /// @brief Reserve pair scratch and reset the row partition.
    /// @param ctx Build context containing frame capacity.
    void build(const BuildContext& ctx) override { loop_.build(ctx); }

    /// @brief Accumulate expanded LJ energy, forces and virial.
    /// @param ctx Current frame and neighbor views.
    void launch(const LaunchContext& ctx) override;

  private:
    AccReal cutoff_;
    double delta_;
    potentials::LJKernel lj_;
    md::PairLoop loop_;
};

} // namespace ATV::cpu
