/// @file cuda/potentials/class2/angle_class2.cuh
/// @brief Class2 angle on CUDA (single GPU): the law of
///        `potentials/class2/terms.h`, one thread per tuple.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/potentials/angle.cuh"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cuda
{

/// @brief Evaluate the class2 angle energy, forces and virial.
class AngleClass2 final : public Angle
{
  public:
    /// @brief Construct the evaluator from topology-type coefficients.
    /// @param rows Coefficients in run units keyed by the original topology
    ///        type ID (the CPU `AngleClass2` rows).
    explicit AngleClass2(std::vector<AngleClass2Coeff> rows);
    ~AngleClass2() override;
    AngleClass2(const AngleClass2&) = delete;
    AngleClass2& operator=(const AngleClass2&) = delete;
    AngleClass2(AngleClass2&&) noexcept;
    AngleClass2& operator=(AngleClass2&&) noexcept;

    [[nodiscard]] std::string name() const override { return "angle/class2"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    std::vector<AngleClass2Coeff> rows_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
