/// @file cuda/semiempirical/pm3.cuh
/// @brief CUDA PM3: `NddoMethod` with the PM3 parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"

namespace ATV::cuda::semiempirical
{
/// @brief PM3 for neutral closed-shell CHNO molecules in FP64, without a
///        periodic cell.
class PM3 : public NddoMethod
{
  public:
    explicit PM3(int charge = 0, int multiplicity = 1, int max_iter = 200, double density_tol = 1e-8,
                 double energy_tol = 1e-10)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::PM3, charge, multiplicity, max_iter, density_tol,
                     energy_tol)
    {
    }
    std::string name() const { return "pm3"; }
};
} // namespace ATV::cuda::semiempirical
