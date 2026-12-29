/// @file cuda/semiempirical/mndo.cuh
/// @brief CUDA MNDO: `NddoMethod` with the MNDO parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"
#include <string_view>

namespace ATV::cuda::semiempirical
{
/// @brief MNDO for neutral closed-shell CHNO molecules in FP64, without a
///        periodic cell.
class MNDO : public NddoMethod
{
  public:
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1.
    explicit MNDO(int charge = 0, int multiplicity = 1)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::MNDO, charge, multiplicity)
    {
    }
    [[nodiscard]] std::string_view name() const { return "mndo"; }
};
} // namespace ATV::cuda::semiempirical
