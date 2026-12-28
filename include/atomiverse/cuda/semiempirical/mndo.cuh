/// @file cuda/semiempirical/mndo.cuh
/// @brief CUDA MNDO: `NddoMethod` with the MNDO parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"

namespace ATV::cuda::semiempirical
{
/// @brief MNDO for neutral closed-shell CHNO molecules in FP64, without a
///        periodic cell.
class MNDO : public NddoMethod
{
  public:
    explicit MNDO(int charge = 0, int multiplicity = 1, int max_iter = 200, double density_tol = 1e-8,
                  double energy_tol = 1e-10)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::MNDO, charge, multiplicity, max_iter, density_tol,
                     energy_tol)
    {
    }
    std::string name() const { return "mndo"; }
};
} // namespace ATV::cuda::semiempirical
