/// @file cuda/potentials/pair_yukawa.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda
{

/// @brief Shifted Yukawa on the neighbor list's cluster tiles.
class PairYukawa : public Pair
{
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param A Amplitude [eV·Å] (prefactor of exp(−κr)/r).
    /// @param kappa Screening wavenumber [Å⁻¹] (≥ 0).
    /// @param cutoff Pair cutoff [Å] (> 0).
    PairYukawa(double A, double kappa, double cutoff);
    ~PairYukawa() override;
    PairYukawa(const PairYukawa&) = delete;
    PairYukawa& operator=(const PairYukawa&) = delete;
    PairYukawa(PairYukawa&&) noexcept;
    PairYukawa& operator=(PairYukawa&&) noexcept;

    [[nodiscard]] std::string name() const override { return "yukawa"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
