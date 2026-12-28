/// @file cuda/potentials/pair_lj_soft.cuh
#pragma once

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda
{

/// @brief Beutler soft-core Lennard-Jones on the neighbor list's cluster tiles.
class PairLJSoft : public Pair
{
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param epsilon Well depth [eV].
    /// @param sigma   Length scale [Å].
    /// @param cutoff  Interaction cutoff on raw r [Å].
    /// @param alpha   Soft-core strength (dimensionless, default 0.5).
    /// @param p       Soft-core λ power (dimensionless, default 1).
    /// @throws std::invalid_argument if any length/energy/α/p is non-positive.
    PairLJSoft(double epsilon, double sigma, double cutoff, double alpha = 0.5, double p = 1.0);
    ~PairLJSoft() override;
    PairLJSoft(const PairLJSoft&) = delete;
    PairLJSoft& operator=(const PairLJSoft&) = delete;
    PairLJSoft(PairLJSoft&&) noexcept;
    PairLJSoft& operator=(PairLJSoft&&) noexcept;

    [[nodiscard]] std::string name() const override { return "lj/soft"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

    /// @brief Set the alchemical coupling, used from the next launch on.
    /// @param lambda Dimensionless, in [0, 1]; below 1 when the soft-core power p < 1.
    /// @throws std::invalid_argument outside that range.
    void set_lambda(double lambda) { lambda_ = potentials::internal::checked_coupling("PairLJSoft", lambda, p_); }
    /// @return The alchemical coupling; 1, the default, is the hard limit.
    [[nodiscard]] double lambda() const { return lambda_; }
    /// @brief Last retrieved derivative with respect to coupling.
    /// @return Extensive derivative in run energy units.
    [[nodiscard]] double dU_dlambda() const { return derivative_; }
    [[nodiscard]] std::uint64_t graph_epoch() const override;
    void on_retrieve(const BuildContext& /*ctx*/) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    double alpha_sigma6_, p_, lambda_ = 1, derivative_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
