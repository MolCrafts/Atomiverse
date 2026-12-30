#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/mp2_density.h"

namespace ATV::cpu::scf::internal
{
/// Solve the singlet orbital response and contract Cartesian skeleton derivatives.
/// dm1mo holds the correlation oo and vv blocks, Gamma the nonseparable
/// spin-summed AO density averaged over the eight integral permutations.
GradientResult restricted_gradient(const Frame& frame, const IntegralView& pack, const SlaterDeterminant& det,
                                   const SpinOrbitals& o, RealMatrix dm1mo, const xt::xtensor<double, 4>& Gamma,
                                   double total_ha);
} // namespace ATV::cpu::scf::internal
