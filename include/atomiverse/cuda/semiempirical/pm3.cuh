/// @file cuda/semiempirical/pm3.cuh
/// @brief CUDA PM3: `NddoMethod` with the PM3 parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"
#include <string_view>

namespace ATV::cuda::semiempirical
{
/// @brief PM3 for neutral closed-shell CHNO molecules in FP64, without a
///        periodic cell.
class PM3 : public NddoMethod
{
  public:
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1.
    explicit PM3(int charge = 0, int multiplicity = 1)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::PM3, charge, multiplicity)
    {
    }
    [[nodiscard]] std::string_view name() const { return "pm3"; }
};
} // namespace ATV::cuda::semiempirical
