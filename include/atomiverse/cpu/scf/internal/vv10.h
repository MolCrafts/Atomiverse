/// @file cpu/scf/internal/vv10.h
/// @brief VV10 nonlocal correlation of ωB97M-V on the molecular grid.
#pragma once

#include <cstddef>
#include <vector>

#include <xsimd/xsimd.hpp>

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"

namespace ATV::cpu::scf::internal
{

/// @brief Energy and potential of the VV10 density functional
///        E = ∫n(r) [β + ½ ∫n(r') Φ(r, r') dr'] dr
///        (Vydrov & Van Voorhis, J. Chem. Phys. 133, 244103 (2010)) with the
///        parameters b = 6.0 and C = 0.01 of ωB97M-V (Mardirossian &
///        Head-Gordon, J. Chem. Phys. 144, 214110 (2016)). Atomic units.
///
/// The double integral runs over pairs of grid points: quadratic time in the points
/// that carry density, linear memory.
class VV10
{
  public:
    /// @brief Size the scratch arrays.
    /// @param points Grid points.
    /// @param nao Cartesian AO functions.
    void prepare(std::size_t points, int nao);

    /// @brief Evaluate the functional of the total density.
    /// @param basis AO values and gradients on `grid`.
    /// @param grid Molecular quadrature grid.
    /// @param alpha α density matrix. @param beta β density matrix.
    /// @param potential The matrix of ∂E/∂P [Hartree], the same for both spins, is added here.
    /// @return E [Hartree].
    double add(const XCGridBasis& basis, const MolecularGrid& grid, const RealMatrix& alpha, const RealMatrix& beta,
               RealMatrix& potential);

  private:
    using Buffer = std::vector<double, xsimd::aligned_allocator<double, 64>>;
    struct Scratch
    {
        Buffer p, t, block, local; ///< Density and potential matrices of an AO block and of the thread.
        Buffer f, u, w;            ///< Pair sums of the thread.
    };

    void total_density_(const XCGridBasis& basis, const RealMatrix& alpha, const RealMatrix& beta);
    void gather_points_(const XCGridBasis& basis, const MolecularGrid& grid);
    void sum_pairs_();
    double derivatives_();
    void add_potential_(const XCGridBasis& basis, const MolecularGrid& grid, RealMatrix& potential);

    // On every grid point.
    Buffer density_, grad_; ///< n and ∇n; the gradient is direction-major in each block.
    Buffer vn_, vs_;        ///< ∂E/∂n and ∂E/∂|∇n|² per quadrature weight.

    // On the `count_` points that carry density, padded to a SIMD batch.
    std::size_t count_ = 0;
    std::vector<std::size_t> index_; ///< Grid point of each entry.
    Buffer x_, y_, z_, q_;           ///< Position and weight·n.
    Buffer n_, s_, omega_, kappa_;   ///< n, |∇n|², ω0 and κ.

    std::vector<Scratch> scratch_; ///< One per thread.
};

} // namespace ATV::cpu::scf::internal
