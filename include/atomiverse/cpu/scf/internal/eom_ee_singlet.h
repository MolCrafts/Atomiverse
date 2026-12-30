#pragma once

#include "atomiverse/cpu/scf/eom_ee_ccsd.h"
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
/// Restricted right Jacobian. The CCSD doubles must outlive this solve.
class EomEeSinglet
{
    using Tensor = xt::xtensor<double, 4>;
    using Matrix = xt::xtensor<double, 2>;
    using Vector = std::vector<double>;

  public:
    static int dimension(int occupied, int virtuals);
    EomEeSinglet(const Tensor& eri, const Matrix& singles, const Tensor& doubles, const xt::xtensor<double, 1>& eps);
    [[nodiscard]] Vector apply(const Vector& x);
    [[nodiscard]] EOMEECCSDResult solve(int roots);

  private:
    int o, v, p;
    const Tensor& t;
    Vector diagonal;
    Matrix loo, lvv, direct, exchange, hole_rows;
    Tensor particles, q, up, down, g, h, particle_response;

    // Reused between Davidson images. Pair matrices use (ia,jb), tensors (ij,ab).
    Matrix r, crossed, theta, ring, swap_ring, doo, dvv;
    Tensor r2, half;
    Matrix ladder; // (ij,ab) with i >= j
};
} // namespace ATV::cpu::scf::internal
