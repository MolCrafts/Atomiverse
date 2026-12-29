/// @file cuda/potentials/pair_buck.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda
{

/// @brief Shifted Buckingham on the neighbor list's cluster tiles.
class PairBuck : public Pair
{
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param A      Born–Mayer prefactor [eV] (must be ≥ 0).
    /// @param rho    Softness length [Å] (must be > 0).
    /// @param C      Dispersion coefficient [eV·Å⁶] (must be ≥ 0).
    /// @param cutoff Pair cutoff [Å] (must be > 0).
    PairBuck(double A, double rho, double C, double cutoff);
    ~PairBuck() override;
    PairBuck(const PairBuck&) = delete;
    PairBuck& operator=(const PairBuck&) = delete;
    PairBuck(PairBuck&&) noexcept;
    PairBuck& operator=(PairBuck&&) noexcept;

    [[nodiscard]] std::string name() const override { return "buck"; }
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
