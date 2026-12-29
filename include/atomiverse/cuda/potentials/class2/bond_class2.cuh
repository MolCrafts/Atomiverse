/// @file cuda/potentials/class2/bond_class2.cuh
/// @brief Class2 bond on CUDA (single GPU): the law of
///        `potentials/class2/terms.h`, one thread per tuple.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/potentials/bond.cuh"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cuda
{

/// @brief Evaluate the class2 bond energy, forces and virial.
class BondClass2 final : public Bond
{
  public:
    /// @brief Construct the evaluator from topology-type coefficients.
    /// @param rows Coefficients in run units keyed by the original topology
    ///        type ID (the CPU `BondClass2` rows).
    explicit BondClass2(std::vector<BondClass2Coeff> rows);
    ~BondClass2() override;
    BondClass2(const BondClass2&) = delete;
    BondClass2& operator=(const BondClass2&) = delete;
    BondClass2(BondClass2&&) noexcept;
    BondClass2& operator=(BondClass2&&) noexcept;

    [[nodiscard]] std::string name() const override { return "bond/class2"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    std::vector<BondClass2Coeff> rows_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
