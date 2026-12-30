/// @file cpu/scf/internal/x2c_hessian.cpp
/// @brief Mixed derivatives of the contracted spin-free one-electron Hamiltonian.
/// See JCP 135, 084114 (2011) and DOI 10.1021/ct300127e.
#include "atomiverse/cpu/scf/internal/x2c_hessian.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "x2c_matrix.h"
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
using namespace x2c;

RealMatrix X2cHessian::solve_large(const RealMatrix& rhs) const
{
    const int n = static_cast<int>(energies_.size());
    RealMatrix result = xt::transpose(rhs);
    if (cxxlapack::getrs('N', n, n, large_lu_.data(), n, pivots_.data(), result.data(), n) != 0)
        throw std::runtime_error("X2cHessian: large component solve failed");
    return xt::transpose(result);
}

// O(n³) time and O(n²) scratch per coordinate pair after caching first derivatives.
RealMatrix X2cHessian::block(const IntegralSecondDerivPack& second, int x, int y) const
{
    const int n = static_cast<int>(energies_.size());
    if (n == 0 || second.n_basis != n || 3 * second.n_atoms != static_cast<int>(first_.size()))
        throw std::invalid_argument("X2cHessian: inconsistent derivative dimensions");
    const auto& a = first_.at(x);
    const auto& b = first_.at(y);
    const auto slice = [&](const auto& tensor) -> RealMatrix {
        const std::size_t m = first_.size() / 3;
        const std::size_t k = energies_.size();
        if (tensor.shape() != std::array<std::size_t, 6>{m, 3, m, 3, k, k})
            throw std::invalid_argument("X2cHessian: expected S, T, V and pVp curvatures");
        return xt::view(tensor, x / 3, x % 3, y / 3, y % 3, xt::all(), xt::all());
    };
    const RealMatrix s2 = slice(second.d2S);
    const RealMatrix t2 = slice(second.d2T);
    RealMatrix h2 = xt::zeros<double>({2 * n, 2 * n});
    RealMatrix m2 = xt::zeros<double>({2 * n, 2 * n});
    fill_modified_dirac(h2, m2, slice(second.d2V), t2, slice(second.d2W), s2, 0.5 * scale_, scale_);

    // Project (HC=MCE)_xy onto N. NᵀMC=0 eliminates E_xy. Only
    // negative-to-electronic gaps enter, even for degenerate roots.
    RealMatrix rhs = product(negative_, product(h2, positive_), 'T');
    RealMatrix mass = product(negative_, product(m2, positive_), 'T');
    const auto add_order = [&](const Direction& p, const Direction& q) {
        rhs += product(p.projected_h, q.amplitude);
        rhs -= product(p.metric, q.energy);
        mass += product(p.projected_m, q.amplitude);
    };
    add_order(a, b);
    add_order(b, a);
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
            rhs(i, j) = (rhs(i, j) - mass(i, j) * energies_(j)) * gap_(i, j);
    }
    const RealMatrix dx = solve_large(product(coupling_, rhs) - product(a.dx, b.large) - product(b.dx, a.large));

    // S Z = S + Xᵀ T X/(2c²). dtx differentiates both factors,
    // dt_x just T, so the cross term X_xᵀ T X_y occurs once per order.
    const RealMatrix half = product(dx, tx_, 'T') + product(a.dx, b.dtx, 'T') + product(b.dx, a.dt_x, 'T');
    const RealMatrix ds_tilde = s2 + half + xt::transpose(half) + scale_ * product(x_, product(t2, x_), 'T');
    const RealMatrix dz = product(inverse_s_, ds_tilde - product(s2, z_) - product(a.ds, b.dz) - product(b.ds, a.dz));

    // R Z R = I. Solve D R_xy + R_xy D = -remaining terms in
    // the biorthogonal eigenbasis of D = Z R, with positive root sums.
    const auto cross = [&](const Direction& p, const Direction& q) -> RealMatrix {
        return product(p.dr, product(q.dz, r_) + product(z_, q.dr)) + product(r_, product(p.dz, q.dr));
    };
    const RealMatrix residual = product(r_, product(dz, r_)) + cross(a, b) + cross(b, a);
    RealMatrix mid = product(left_, product(residual, right_));
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
            mid(i, j) /= -(roots_(i) + roots_(j));
    }
    const RealMatrix dr = product(right_, product(mid, left_));
    RealMatrix df = xt::zeros<double>({2 * n, n});
    write_fw(df, dr, product(dx, r_) + product(x_, dr) + product(a.dx, b.dr) + product(b.dx, a.dr));

    // Both orders in the second derivative of Fᵀ H F.
    const RealMatrix terms =
        product(df, hf_, 'T') + product(a.df, b.dh_f, 'T') + product(b.df, a.dh_f, 'T') + product(a.df, b.h_df, 'T');
    const RealMatrix direct = product(f_, product(h2, f_), 'T');
    return terms + xt::transpose(terms) + 0.5 * (direct + xt::transpose(direct));
}
} // namespace ATV::cpu::scf::internal
