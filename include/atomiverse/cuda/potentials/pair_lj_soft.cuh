/// @file cuda/potentials/pair_lj_soft.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda {

/// @brief Beutler soft-core Lennard-Jones on the neighbor list's cluster tiles.
class PairLJSoft : public Pair {
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param epsilon Well depth [eV].
    /// @param sigma   Length scale [Å].
    /// @param cutoff  Interaction cutoff on raw r [Å].
    /// @param alpha   Soft-core strength (dimensionless, default 0.5).
    /// @param p       Soft-core λ power (dimensionless, default 1).
    /// @throws std::invalid_argument if any length/energy/α/p is non-positive.
    PairLJSoft(double epsilon, double sigma, double cutoff, double alpha = 0.5,
               double p = 1.0);
    ~PairLJSoft() override;
    PairLJSoft(PairLJSoft&&) noexcept;
    PairLJSoft& operator=(PairLJSoft&&) noexcept;

    std::string name() const override { return "lj/soft"; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext&) override;

    /// @brief Dimensionless coupling, clamped to [0,1] at launch.
    double lambda = 1.0;
    /// @brief Last retrieved derivative with respect to coupling.
    /// @return Extensive derivative in run energy units.
    double dU_dlambda() const { return derivative_; }
    std::uint64_t graph_epoch() const override;
    void on_retrieve(const BuildContext&) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    double alpha_sigma6_, p_, derivative_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
