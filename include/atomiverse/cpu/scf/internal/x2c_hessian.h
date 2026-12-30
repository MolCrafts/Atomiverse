/// @file cpu/scf/internal/x2c_hessian.h
/// @brief Per-geometry second-order spin-free decoupling workspace.
#pragma once
#include "atomiverse/cpu/scf/internal/x2c.h"
#include <vector>

namespace ATV::cpu::scf
{
struct IntegralSecondDerivPack;

namespace internal
{
/// Cached by x2c_hcore_gradient only for Hessian requests.
class X2cHessian
{
  public:
    /// @brief Mixed AO core derivative [Hartree/Bohr²] for two atom-major coordinates.
    [[nodiscard]] RealMatrix block(const IntegralSecondDerivPack& second, int x, int y) const;

  private:
    friend xt::xtensor<double, 4> x2c_hcore_gradient(const xt::xtensor<double, 2>& S, const xt::xtensor<double, 2>& T,
                                                     const xt::xtensor<double, 2>& V, const xt::xtensor<double, 2>& W,
                                                     const xt::xtensor<double, 4>& dS, const xt::xtensor<double, 4>& dT,
                                                     const xt::xtensor<double, 4>& dV, const xt::xtensor<double, 4>& dW,
                                                     double c, X2cHessian* hessian);
    struct Direction
    {
        RealMatrix amplitude, energy, large, projected_h, projected_m, metric;
        RealMatrix dx, ds, dz, dr, dt_x, dtx, df, dh_f, h_df;
    };
    std::vector<Direction> first_;
    RealVector energies_, roots_;
    RealMatrix positive_, negative_, coupling_, gap_, large_lu_;
    std::vector<int> pivots_;
    RealMatrix x_, r_, z_, tx_, inverse_s_, right_, left_, f_, hf_;
    double scale_ = 0;
    [[nodiscard]] RealMatrix solve_large(const RealMatrix& rhs) const;
};
} // namespace internal
} // namespace ATV::cpu::scf
