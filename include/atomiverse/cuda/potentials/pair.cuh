/// @file cuda/potentials/pair.cuh
/// @brief Abstract base for non-bonded pair styles (CUDA).
///
/// Mirror of `cpu::Pair`. Independent hierarchy — no shared ancestor
/// between CPU and CUDA potential layers; only the names match.
#pragma once

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/potential.cuh"

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"

namespace ATV::cuda
{

/// @brief Abstract base for non-bonded pair styles (CUDA backend).
class Pair : public cuda::Potential, public NeighborConsumer
{
  public:
    /// @brief rRESPA: computes on the `pair` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }
    [[nodiscard]] Role role() const override { return 0; }
    ~Pair() override = default;

    /* role via Potential/kind base */
    /// @brief Pair styles depend on a neighbor list — used by
    ///        `cuda::md::MD::install_infra_` to detect a missing
    ///        `cuda::NeighborList` registration without `dynamic_cast`.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const final { return this; }

    /// @brief The neighbor list must cover the pair interaction cutoff —
    ///        the CUDA side now reports it through the protocol like the
    ///        CPU `PairEvaluator` (closes the historical hint gap).
    /// @return `pair_cutoff()` [Å].
    [[nodiscard]] double neighbor_cutoff() const final { return pair_cutoff(); }

    /// @brief Framework dispatch — `final`, calls `compute()`.
    void launch(const LaunchContext& ctx) final { compute(ctx); }

    /// @brief Per-type pair cutoff [Å]. Reports the value stored at
    /// construction; derived classes can override to compute from
    /// per-type tables.
    [[nodiscard]] double pair_cutoff() const { return cutoff_; }

    /// @brief Engine-facing hook: enable full 1-2/1-3/1-4 special-bonds
    ///        exclusions (s12=s13=s14=0). Default no-op so the force engine
    ///        (`cuda::md::MultiGpu`) can request exclusions on any `Pair`
    ///        without knowing its concrete type. A distinct name from the
    ///        derived ref-qualified `set_special_bonds(…)` setters (which a
    ///        non-ref-qualified base virtual could not override).
    virtual void enable_full_exclusions() {}

  protected:
    explicit Pair(double cutoff) : cutoff_(cutoff) {}

    /// @brief Hot-path override — derived class launches its CUDA kernel.
    virtual void compute(const LaunchContext& ctx) = 0;

    /// @brief Publish a new range, for styles whose type table sets it.
    /// @param cutoff Largest pair cutoff of the table [Å].
    void set_pair_cutoff(double cutoff) { cutoff_ = cutoff; }

  private:
    double cutoff_ = 0.0;
};

} // namespace ATV::cuda
