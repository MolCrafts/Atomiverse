#pragma once
#include "atomiverse/cpu/scf/xc_grid_engine.h"
#include <xsimd/xsimd.hpp>

namespace ATV::cpu::scf::internal {
/// Molecular WB97M-V, in atomic units. Both spins see the same derivative.
class VV10 {
  public:
    void prepare(size_t points, int nao);
    double add(const XCGridBasis&, const MolecularGrid&,
               const RealMatrix& alpha, const RealMatrix& beta,
               RealMatrix& potential);

  private:
    using Buffer = std::vector<double, xsimd::aligned_allocator<double, 64>>;
    Buffer x, y, z, q, omega, kappa, n, s, density, grad, vn, vs;
    std::vector<size_t> index;
    struct Scratch {
        Buffer p, t, block, local;
        Buffer f, u, w;
    };
    std::vector<Scratch> scratch;
};
} // namespace ATV::cpu::scf::internal
