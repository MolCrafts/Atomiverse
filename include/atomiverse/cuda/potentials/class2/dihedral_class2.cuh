/// @file cuda/potentials/class2/dihedral_class2.cuh
/// @brief Class2 dihedral on CUDA (single GPU): the law of
///        `potentials/class2/terms.h`, one thread per tuple.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/potentials/dihedral.cuh"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cuda
{

/// @brief Evaluate the class2 dihedral energy, forces and virial.
class DihedralClass2 final : public Dihedral
{
  public:
    /// @brief Construct the evaluator from topology-type coefficients.
    /// @param rows Coefficients in run units keyed by the original topology
    ///        type ID (the CPU `DihedralClass2` rows).
    explicit DihedralClass2(std::vector<DihedralClass2Coeff> rows);
    ~DihedralClass2() override;
    DihedralClass2(const DihedralClass2&) = delete;
    DihedralClass2& operator=(const DihedralClass2&) = delete;
    DihedralClass2(DihedralClass2&&) noexcept;
    DihedralClass2& operator=(DihedralClass2&&) noexcept;

    [[nodiscard]] std::string name() const override { return "dihedral/class2"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    std::vector<DihedralClass2Coeff> rows_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
