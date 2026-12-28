/// @file cpu/scf/internal/xc_response_kernel.cpp
/// @brief Closed-shell adiabatic f^xc kernel (see internal/xc_response_kernel.h).

#include "atomiverse/cpu/scf/internal/xc_response_kernel.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/electronic/vwn5_endpoint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{

namespace
{
/// Central-difference step on the unit transition density [a.u.]; 1e-4 gives
/// kernel elements good to ~1e-9 Ha on H2/STO-3G.
constexpr double kStep = 1e-4;
// Derivative of the alpha energy integrand with respect to (rho, grad rho).
// Perturb the two spins together for singlets and oppositely for triplets.
using Fields = std::array<double, 4>;
Fields potential(const xc::BuiltinXc& functional, const Fields& ref, int axis, double step, double spin)
{
    Fields alpha = ref;
    Fields beta = ref;
    alpha[axis] += step;
    beta[axis] += spin * step;
    double aa = 0;
    double ab = 0;
    double bb = 0;
    for (int d = 1; d < 4; ++d)
    {
        aa += alpha[d] * alpha[d];
        ab += alpha[d] * beta[d];
        bb += beta[d] * beta[d];
    }
    // Differentiate the molecular functional used by apply(). The scalar
    // GPW evaluator uses a different PW92 fit for optB88.
    electronic::XcBatch in;
    in.rho_alpha = {alpha.data(), 1};
    in.rho_beta = {beta.data(), 1};
    in.sigma_aa = {&aa, 1};
    in.sigma_ab = {&ab, 1};
    in.sigma_bb = {&bb, 1};
    xc::XCOutput v{};
    electronic::XcOutput out{{&v.energy_density, 1}, {&v.vrho_alpha, 1}, {&v.vrho_beta, 1},
                             {&v.vsigma_aa, 1},      {&v.vsigma_ab, 1},  {&v.vsigma_bb, 1}};
    functional.evaluate(in, electronic::XcOrder::First, out);
    Fields result{v.vrho_alpha};
    for (int d = 1; d < 4; ++d)
        result[d] = 2 * v.vsigma_aa * alpha[d] + v.vsigma_ab * beta[d];
    return result;
}

// Q(g,ia) = O(g,i) V(g,a). The two block products apply Q^T H Q without
// forming Q: contract O X first, then back-project the weighted density.

/// @brief Add Q^T H Q x of one block of a gradient functional to `out`.
/// @param mo  Orbitals on the grid, occupied before virtual; three derivatives stacked below each value.
/// @param tmp Scratch of 4 * ng * nv.
void add_gga_block(const double* mo, const double* hessian, int ng, int no, int nv, const double* x, double* tmp,
                   double* out)
{
    using linalg::internal::gemm;
    const int rows = 4 * ng;
    const double* virt = mo + static_cast<std::ptrdiff_t>(rows) * no;
    // U = O X. QX = sum_a U_a V_a and its product-rule derivatives.
    gemm('N', 'N', rows, nv, no, 1, mo, rows, x, no, 0, tmp, rows);
    // Keep grid points contiguous through the product rule and its adjoint.
    using Column = std::array<double, XCGridBasis::kBlockSize>;
    std::array<Column, 4> q{};
    std::array<Column, 4> w{};
    for (int a = 0; a < nv; ++a)
    {
        const auto* u = tmp + static_cast<std::ptrdiff_t>(a) * rows;
        const auto* y = virt + static_cast<std::ptrdiff_t>(a) * rows;
        for (int g = 0; g < ng; ++g)
        {
            q[0][g] += u[g] * y[g];
            for (int d = 1; d < 4; ++d)
                q[d][g] += u[g] * y[d * ng + g] + u[d * ng + g] * y[g];
        }
    }
    for (int c = 0; c < 4; ++c)
    {
        for (int d = 0; d < 4; ++d)
        {
            for (int g = 0; g < ng; ++g)
                w[c][g] += hessian[(4 * c + d) * ng + g] * q[d][g];
        }
    }
    for (int a = 0; a < nv; ++a)
    {
        auto* u = tmp + static_cast<std::ptrdiff_t>(a) * rows;
        const auto* y = virt + static_cast<std::ptrdiff_t>(a) * rows;
        for (int g = 0; g < ng; ++g)
        {
            u[g] = w[0][g] * y[g];
            for (int d = 1; d < 4; ++d)
            {
                u[g] += w[d][g] * y[d * ng + g];
                u[d * ng + g] = w[d][g] * y[g];
            }
        }
    }
    gemm('T', 'N', no, nv, rows, 1, mo, rows, tmp, rows, 1, out, no);
}

/// @brief Add Q^T H Q x of one block of a density-only functional to `out`.
/// @param tmp Scratch of ng * nv.
void add_lda_block(const double* mo, const double* hessian, int ng, int no, int nv, const double* x, double* tmp,
                   double* out)
{
    using linalg::internal::gemm;
    const double* virt = mo + static_cast<std::ptrdiff_t>(ng) * no;
    gemm('N', 'N', ng, nv, no, 1, mo, ng, x, no, 0, tmp, ng);
    std::array<double, XCGridBasis::kBlockSize> rho;
    std::fill_n(rho.data(), ng, 0.0);
    for (int a = 0; a < nv; ++a)
    {
        for (int g = 0; g < ng; ++g)
            rho[g] += tmp[a * ng + g] * virt[a * ng + g];
    }
    for (int g = 0; g < ng; ++g)
        rho[g] *= hessian[g];
    for (int a = 0; a < nv; ++a)
    {
        for (int g = 0; g < ng; ++g)
            tmp[a * ng + g] = rho[g] * virt[a * ng + g];
    }
    gemm('T', 'N', no, nv, ng, 1, mo, ng, tmp, ng, 1, out, no);
}

/// @brief Column of Q and of w H Q for one rotation.
/// @param fields 1 for the density, 4 with its gradient, stacked every ng points.
void weighted_pair(const double* occ, const double* virt, const double* hessian, int ng, int fields, double* q,
                   double* weighted)
{
    for (int g = 0; g < ng; ++g)
        q[g] = occ[g] * virt[g];
    for (int d = 1; d < fields; ++d)
    {
        for (int g = 0; g < ng; ++g)
            q[d * ng + g] = occ[d * ng + g] * virt[g] + occ[g] * virt[d * ng + g];
    }
    for (int c = 0; c < fields; ++c)
    {
        const double* hc = hessian + static_cast<std::ptrdiff_t>(c) * ng * fields;
        double* w = weighted + static_cast<std::ptrdiff_t>(c) * ng;
        for (int g = 0; g < ng; ++g)
            w[g] = hc[g] * q[g];
        for (int d = 1; d < fields; ++d)
        {
            for (int g = 0; g < ng; ++g)
                w[g] += hc[d * ng + g] * q[d * ng + g];
        }
    }
}

void add_to(double* sum, const double* part, std::size_t count)
{
    for (std::size_t i = 0; i < count; ++i)
        sum[i] += part[i];
}
} // namespace

XcResponseKernel::XcResponseKernel(const SlaterDeterminant& det, const IntegralView& pack, xc::XCType xc,
                                   MolecularGrid grid, Channel ch)
    : functional_(xc), grid_(std::move(grid)), ch_(ch)
{
    if (!det.restricted())
    {
        throw std::invalid_argument("XcResponseKernel: closed-shell restricted determinant required "
                                    "(no fallback)");
    }
    if (pack.shells.empty())
        throw std::invalid_argument("XcResponseKernel: integral view has no shells (no fallback)");
    using Spin = SlaterDeterminant::Spin;
    const RealMatrix& C = det.coefficients(Spin::alpha);
    const RealVector& f = det.occupations(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    std::vector<int> occ;
    std::vector<int> virt;
    for (int p = 0; p < n_mo; ++p)
        (f(p) > 0.0 ? occ : virt).push_back(p);
    no_ = static_cast<int>(occ.size());
    nv_ = static_cast<int>(virt.size());

    const RealMatrix C_eng = pack.spherical() ? RealMatrix(xt::linalg::dot(pack.c2s, C)) : C;
    const std::size_t n = C_eng.shape()[0];
    Co_ = xt::zeros<double>({n, static_cast<std::size_t>(no_)});
    Cv_ = xt::zeros<double>({n, static_cast<std::size_t>(nv_)});
    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (int i = 0; i < no_; ++i)
            Co_(mu, static_cast<std::size_t>(i)) = C_eng(mu, static_cast<std::size_t>(occ[i]));
        for (int a = 0; a < nv_; ++a)
            Cv_(mu, static_cast<std::size_t>(a)) = C_eng(mu, static_cast<std::size_t>(virt[a]));
    }
    basis_.build(grid_, pack.shells, static_cast<int>(n), (static_cast<unsigned>(functional_.ingredients()) & 2u) != 0);
    // Cache Q's orbital factors and the weighted local Hessian for
    // repeated Davidson products. Tau-dependent kernels use AO differences.
    if ((static_cast<unsigned>(functional_.ingredients()) & 4u) == 0)
    {
        local_.resize(basis_.blocks.size());
#pragma omp parallel
        {
            std::vector<double> coeff;
#pragma omp for
            for (std::size_t b = 0; b < local_.size(); ++b)
            // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
            {
                auto& block = basis_.blocks[b];
                if (!block.ao.empty() && block.ng)
                    linearize(block, coeff, local_[b]);
                block.phi = RealMatrix{}; // Replaced by the cached orbitals.
                block.dx = RealMatrix{};
                block.dy = RealMatrix{};
                block.dz = RealMatrix{};
            }
        }
    }
    else
    {
        P0_ = xt::linalg::dot(Co_, xt::transpose(Co_));
    }
}

void XcResponseKernel::linearize(const XCGridBasis::Block& block, std::vector<double>& coeff,
                                 GridResponse& response) const
{
    using linalg::internal::gemm;
    const int orbitals = no_ + nv_;
    const int fields = basis_.gga ? 4 : 1;
    const double spin = ch_ == Channel::singlet ? 1.0 : -1.0;
    const int m = static_cast<int>(block.ao.size());
    const int ng = block.ng;
    const int rows = ng * fields;
    auto& mo = response.mo;
    auto& hessian = response.hessian;
    coeff.resize(static_cast<std::size_t>(m) * orbitals);
    mo.resize(static_cast<std::size_t>(rows) * orbitals);
    for (int j = 0; j < orbitals; ++j)
    {
        for (int k = 0; k < m; ++k)
            coeff[j * m + k] = j < no_ ? Co_(block.ao[k], j) : Cv_(block.ao[k], j - no_);
    }
    const RealMatrix* ao[] = {&block.phi, &block.dx, &block.dy, &block.dz};
    for (int d = 0; d < fields; ++d)
        gemm('N', 'N', ng, orbitals, m, 1, ao[d]->data(), ng, coeff.data(), m, 0,
             mo.data() + static_cast<std::ptrdiff_t>(d) * ng, rows);

    // Differentiate locally once per point, independent of pair count.
    // Scale the central step with density (atomic units) to keep both
    // spin densities positive and the vacuum cutoff on the same side.
    hessian.assign(static_cast<std::size_t>(rows) * fields, 0);
    for (int g = 0; g < ng; ++g)
    {
        Fields ref{};
        for (int i = 0; i < no_; ++i)
        {
            const double* occupied = mo.data() + static_cast<std::ptrdiff_t>(i) * rows + g;
            ref[0] += occupied[0] * occupied[0];
            for (int d = 1; d < fields; ++d)
                ref[d] += 2 * occupied[0] * occupied[static_cast<std::ptrdiff_t>(d) * ng];
        }
        constexpr double floor = electronic::internal::kXcVacuumDensity / 2;
        if (ref[0] <= floor)
            continue;
        const double h = 1e-5 * (ref[0] - floor);
        const double scale = grid_.points[block.g0 + g].weight / (2 * h);
        for (int d = 0; d < fields; ++d)
        {
            const auto plus = potential(functional_, ref, d, h, spin);
            const auto minus = potential(functional_, ref, d, -h, spin);
            for (int c = 0; c < fields; ++c)
                hessian[(c * fields + d) * ng + g] = scale * (plus[c] - minus[c]);
        }
    }

    // Symmetrize the local finite differences before contraction:
    // Q^T sym(H) Q = sym(Q^T H Q). Only one triangle is needed.
    for (int c = 0; c < fields; ++c)
    {
        for (int d = 0; d < c; ++d)
        {
            for (int g = 0; g < ng; ++g)
            {
                auto& x = hessian[(c * fields + d) * ng + g];
                auto& y = hessian[(d * fields + c) * ng + g];
                x = y = 0.5 * (x + y);
            }
        }
    }
}

RealVector XcResponseKernel::apply(const RealVector& v) const
{
    const auto nov = static_cast<std::size_t>(n_ov());
    if (v.size() != nov)
    {
        throw std::invalid_argument("XcResponseKernel::apply: v.size() = " + std::to_string(v.size()) +
                                    " != n_ov = " + std::to_string(nov));
    }
    RealVector out = xt::zeros<double>({nov});
    double norm = 0.0;
    for (double x : v)
        norm += x * x;
    norm = std::sqrt(norm);
    if (!(norm > 0.0))
        return out;

    if (!local_.empty())
    {
#pragma omp parallel
        // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
        {
            RealVector partial = xt::zeros<double>({nov});
            const int fields = basis_.gga ? 4 : 1;
            std::vector<double> tmp(static_cast<std::size_t>(fields) * XCGridBasis::kBlockSize * nv_);
#pragma omp for
            for (const auto& block : local_)
            {
                const int ng = static_cast<int>(block.hessian.size()) / (fields * fields);
                if (!ng)
                    continue;
                if (basis_.gga)
                    add_gga_block(block.mo.data(), block.hessian.data(), ng, no_, nv_, v.data(), tmp.data(),
                                  partial.data());
                else
                    add_lda_block(block.mo.data(), block.hessian.data(), ng, no_, nv_, v.data(), tmp.data(),
                                  partial.data());
            }
#pragma omp critical(xc_response_sum)
            add_to(out.data(), partial.data(), nov);
        }
        return out;
    }

    // Transition density D = Co X Cvᵀ (X(i,a) = v(a·no + i)), hermitized.
    RealMatrix X = xt::zeros<double>({static_cast<std::size_t>(no_), static_cast<std::size_t>(nv_)});
    for (int a = 0; a < nv_; ++a)
    {
        for (int i = 0; i < no_; ++i)
            X(i, a) = v(static_cast<std::size_t>(a) * no_ + i) / norm;
    }
    const RealMatrix D = xt::linalg::dot(Co_, RealMatrix(xt::linalg::dot(X, xt::transpose(Cv_))));
    const RealMatrix Ds = 0.5 * (D + xt::transpose(D));

    // δP_β = +δP_α (singlet) or −δP_α (triplet).
    const double sb = (ch_ == Channel::singlet) ? 1.0 : -1.0;
    // The optB88 gradient enhancement gives appreciable truncation error
    // in the low-density tail at 1e-4. Use the dense stencil's scale.
    const double step = functional_.type() == xc::XCType::OptB88VdW ? 1e-5 : kStep;
    const RealMatrix Pa_p = P0_ + step * Ds;
    const RealMatrix Pa_m = P0_ - step * Ds;
    const RealMatrix Pb_p = P0_ + sb * step * Ds;
    const RealMatrix Pb_m = P0_ - sb * step * Ds;
    const XCGridResult xp = evaluate_xc_batched(basis_, grid_, Pa_p, Pb_p, functional_);
    const XCGridResult xm = evaluate_xc_batched(basis_, grid_, Pa_m, Pb_m, functional_);
    const RealMatrix dV = (xp.Vxc_alpha - xm.Vxc_alpha) * (norm / (2 * step));

    // (K v)_jb = Co_jᵀ dV Cv_b.
    const RealMatrix Kmo = xt::linalg::dot(xt::transpose(Co_), RealMatrix(xt::linalg::dot(dV, Cv_)));
    for (int b = 0; b < nv_; ++b)
    {
        for (int j = 0; j < no_; ++j)
            out(static_cast<std::size_t>(b) * no_ + j) = Kmo(j, b);
    }
    return out;
}

RealMatrix XcResponseKernel::dense(std::span<const Transition> pairs) const
{
    const std::size_t nov = pairs.empty() ? static_cast<std::size_t>(n_ov()) : pairs.size();
    RealMatrix K = xt::zeros<double>({nov, nov});
    if (!nov)
        return K;
    if ((static_cast<unsigned>(functional_.ingredients()) & 4u) != 0)
        throw std::invalid_argument("Dense XC response requires LDA or GGA");
    const int fields = basis_.gga ? 4 : 1;
    const int size = static_cast<int>(nov);
    using linalg::internal::gemm;
#pragma omp parallel
    // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
    {
        RealMatrix partial = xt::zeros<double>({nov, nov});
        GridResponse scratch;
        std::vector<double> coeff;
        std::vector<double> products;
        std::vector<double> weighted;
#pragma omp for schedule(dynamic)
        for (std::size_t index = 0; index < basis_.blocks.size(); ++index)
        // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
        {
            const auto& block = basis_.blocks[index];
            const int m = static_cast<int>(block.ao.size());
            const int ng = block.ng;
            if (!m || !ng)
                continue;
            const int rows = ng * fields;
            if (local_.empty())
                linearize(block, coeff, scratch);
            const auto& response = local_.empty() ? scratch : local_[index];
            const auto& mo = response.mo;
            const auto& hessian = response.hessian;

            // Q[(d,g),a*no+i] contains phi_i phi_a and its gradient.
            // Accumulate Q^T (w H Q) without storing the full grid.
            products.resize(rows * nov);
            weighted.resize(rows * nov);
            for (std::size_t p = 0; p < nov; ++p)
            {
                const int a = pairs.empty() ? static_cast<int>(p / no_) : pairs[p].a;
                const int i = pairs.empty() ? static_cast<int>(p % no_) : pairs[p].i;
                const double* virt = mo.data() + (static_cast<std::ptrdiff_t>(no_) + a) * rows;
                const double* occ = mo.data() + static_cast<std::ptrdiff_t>(i) * rows;
                const std::size_t offset = p * rows;
                weighted_pair(occ, virt, hessian.data(), ng, fields, products.data() + offset,
                              weighted.data() + offset);
            }
            constexpr std::size_t tile = XCGridBasis::kBlockSize;
            for (std::size_t j = 0; j < nov; j += tile)
            {
                gemm('T', 'N', size - static_cast<int>(j), static_cast<int>(std::min(tile, nov - j)), rows, 1,
                     products.data() + j * rows, rows, weighted.data() + j * rows, rows, 1,
                     partial.data() + j * (nov + 1), size);
            }
        }
#pragma omp critical(xc_response_sum)
        add_to(K.data(), partial.data(), K.size());
    }
    for (std::size_t j = 0; j < nov; ++j)
    {
        for (std::size_t i = j + 1; i < nov; ++i)
            K(j, i) = K(i, j);
    }
    return K;
}

} // namespace ATV::cpu::scf::internal
