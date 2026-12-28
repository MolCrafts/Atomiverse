/// @file cuda/semiempirical/rm1.cuh
/// @brief CUDA RM1: `NddoMethod` with the RM1 parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"
#include <string_view>

namespace ATV::cuda::semiempirical
{
/// @brief RM1 for neutral closed-shell CHNO molecules in FP64, without a
///        periodic cell.
class RM1 : public NddoMethod
{
  public:
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1.
    explicit RM1(int charge = 0, int multiplicity = 1)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::RM1, charge, multiplicity)
    {
    }
    [[nodiscard]] std::string_view name() const { return "rm1"; }
};
} // namespace ATV::cuda::semiempirical
