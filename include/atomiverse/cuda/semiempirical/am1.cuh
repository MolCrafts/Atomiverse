/// @file cuda/semiempirical/am1.cuh
/// @brief CUDA AM1: `NddoMethod` with the AM1 parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"

namespace ATV::cuda::semiempirical
{
/// @brief AM1 for neutral CHNO molecules in FP64, without a periodic cell.
///
/// Standalone multiplicity > 1 selects UHF (at most 32 AOs). Both spin
/// projectors must converge to at most 1e-13 before history is reusable.
class AM1 : public NddoMethod
{
  public:
    explicit AM1(int charge = 0, int multiplicity = 1, int max_iter = 200, double density_tol = 1e-8,
                 double energy_tol = 1e-10)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::AM1, charge, multiplicity, max_iter, density_tol,
                     energy_tol)
    {
    }
    std::string name() const { return "am1"; }
};
} // namespace ATV::cuda::semiempirical
