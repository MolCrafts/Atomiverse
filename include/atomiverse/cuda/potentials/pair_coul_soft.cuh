/// @file cuda/potentials/pair_coul_soft.cuh
#pragma once

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda
{

/// @brief Beutler soft-core Coulomb on the neighbor list's cluster tiles.
class PairCoulSoft : public Pair
{
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param cutoff  Interaction cutoff on raw r [Å].
    /// @param sigma_c Soft-core length parameter [Å] (> 0).
    /// @param alpha   Soft-core strength (dimensionless, default 0.5).
    /// @param p       Soft-core λ power (dimensionless, default 1).
    /// @throws std::invalid_argument if any length/α/p is non-positive.
    PairCoulSoft(double cutoff, double sigma_c, double alpha = 0.5, double p = 1.0);
    ~PairCoulSoft() override;
    PairCoulSoft(const PairCoulSoft&) = delete;
    PairCoulSoft& operator=(const PairCoulSoft&) = delete;
    PairCoulSoft(PairCoulSoft&&) noexcept;
    PairCoulSoft& operator=(PairCoulSoft&&) noexcept;

    [[nodiscard]] std::string name() const override { return "coul/soft"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

    /// @brief Set the alchemical coupling, used from the next launch on.
    /// @param lambda Dimensionless, in [0, 1]; below 1 when the soft-core power p < 1.
    /// @throws std::invalid_argument outside that range.
    void set_lambda(double lambda) { lambda_ = potentials::internal::checked_coupling("PairCoulSoft", lambda, p_); }
    /// @return The alchemical coupling; 1, the default, is the hard limit.
    [[nodiscard]] double lambda() const { return lambda_; }
    /// @brief Last retrieved derivative with respect to coupling.
    /// @return Extensive derivative in run energy units.
    [[nodiscard]] double dU_dlambda() const { return derivative_; }
    [[nodiscard]] std::uint64_t graph_epoch() const override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    double alpha_sigma6_, p_, lambda_ = 1, derivative_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
