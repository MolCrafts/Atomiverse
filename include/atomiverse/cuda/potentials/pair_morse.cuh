/// @file cuda/potentials/pair_morse.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda
{

/// @brief Shifted Morse on the neighbor list's cluster tiles.
class PairMorse : public Pair
{
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param D       Well depth [eV].
    /// @param alpha   Width parameter [Å⁻¹].
    /// @param r0      Equilibrium bond length [Å].
    /// @param cutoff  Pair cutoff [Å].
    PairMorse(double D, double alpha, double r0, double cutoff);
    ~PairMorse() override;
    PairMorse(const PairMorse&) = delete;
    PairMorse& operator=(const PairMorse&) = delete;
    PairMorse(PairMorse&&) noexcept;
    PairMorse& operator=(PairMorse&&) noexcept;

    [[nodiscard]] std::string name() const override { return "morse"; }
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
