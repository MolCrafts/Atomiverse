/// @file cpu/component/pair_evaluator.h
/// @brief PairPotential — Potential + NeighborConsumer (depth ≤ 2).
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{

/// @brief Non-bonded pair Potential (PairLJCut → PairPotential → Component).
class PairPotential : public Potential, public NeighborConsumer
{
  public:
    /// @brief rRESPA: computes on the `pair` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }

    [[nodiscard]] AccReal pair_cutoff() const { return cutoff_; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return pair_cutoff(); }

    void launch(const LaunchContext& ctx) final { compute(ctx); }

  protected:
    explicit PairPotential(AccReal cutoff) : cutoff_(cutoff) {}

    virtual void compute(const LaunchContext& ctx) = 0;

    /// @brief Set the reach that the neighbor list has to cover.
    /// @param cutoff Largest cutoff of the style [length].
    void set_pair_cutoff_(AccReal cutoff) { cutoff_ = cutoff; }

  private:
    AccReal cutoff_;
};

using PairEvaluator = PairPotential;
using Pair = PairPotential;

} // namespace ATV::cpu
