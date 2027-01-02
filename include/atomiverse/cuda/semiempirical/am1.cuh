/// @file cuda/semiempirical/am1.cuh
/// @brief CUDA AM1: `NddoMethod` with the AM1 parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"
#include <string_view>

namespace ATV::cuda::semiempirical
{
/// @brief AM1 for isolated CHNO molecules in FP64, without a periodic cell.
///
/// Standalone ions support at most 32 orbitals. Positive charge removes electrons.
/// Standalone multiplicity > 1 selects UHF (at most 32 AOs). Both spin
/// projectors must converge to at most 1e-13 before history is reusable.
class AM1 : public NddoMethod
{
  public:
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1.
    explicit AM1(int charge = 0, int multiplicity = 1)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::AM1, charge, multiplicity)
    {
    }
    [[nodiscard]] std::string_view name() const { return "am1"; }
};
} // namespace ATV::cuda::semiempirical
