/// @file cuda/semiempirical/rm1.cuh
/// @brief CUDA RM1: `NddoMethod` with the RM1 parameters.
#pragma once
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"

namespace ATV::cuda::semiempirical
{
/// @brief RM1 for neutral closed-shell CHNO molecules in FP64, without a
///        periodic cell.
class RM1 : public NddoMethod
{
  public:
    explicit RM1(int charge = 0, int multiplicity = 1, int max_iter = 200, double density_tol = 1e-8,
                 double energy_tol = 1e-10)
        : NddoMethod(ATV::semiempirical::SemiEmpiricalMethod::RM1, charge, multiplicity, max_iter, density_tol,
                     energy_tol)
    {
    }
    std::string name() const { return "rm1"; }
};
} // namespace ATV::cuda::semiempirical
