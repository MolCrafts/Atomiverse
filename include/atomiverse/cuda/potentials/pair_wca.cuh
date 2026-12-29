/// @file cuda/potentials/pair_wca.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda
{

/// @brief Weeks–Chandler–Andersen repulsion on the neighbor list's cluster tiles.
class PairWCA : public Pair
{
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param epsilon Well depth of the parent LJ [eV].
    /// @param sigma   Length scale [Å].
    PairWCA(double epsilon, double sigma);
    ~PairWCA() override;
    PairWCA(const PairWCA&) = delete;
    PairWCA& operator=(const PairWCA&) = delete;
    PairWCA(PairWCA&&) noexcept;
    PairWCA& operator=(PairWCA&&) noexcept;

    [[nodiscard]] std::string name() const override { return "wca"; }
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
