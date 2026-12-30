/// @file cpu/scf/internal/ccsd_lambda.cpp
/// Fixed-orbital Lagrangian (JCP 95, 2623 and 2639, 1991). Shift the
/// Hamiltonian by exp(-T1) H exp(T1) first. The remaining right equations
/// are Hirata et al. (JCP 120, 2581) at T1=0, with a noncanonical Fock
/// matrix. Reverse their products into dL/dT2, dL/dF and dL/d(pq|rs).
/// Pair exchange survives the shift, individual pair reversal does not.
#include "atomiverse/cpu/scf/internal/ccsd_lambda.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"

#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
using linalg::internal::gemm;

CcsdLambda::CcsdLambda(const CcsdSpatialCycle& right, const TriplesResponse* response)
    : t_(right), response_(response), o_(right.no), v_(right.nv), n_(o_ + v_)
{
    if (t_.cc2 || o_ <= 0 || v_ < 0)
    {
        throw std::invalid_argument("Lambda requires restricted CCSD amplitudes");
    }
    if (t_.trivial)
    {
        return;
    }
    const auto n = static_cast<std::size_t>(n_);
    if (n * n * n > std::numeric_limits<int>::max())
    {
        throw std::overflow_error("CCSD Lambda: tensor stride exceeds BLAS range");
    }
    const auto o = t_.No;
    const auto v = t_.Nv;
    f_.resize({n, n});
    one_.resize({n, n});
    two_.resize({n, n, n, n});
    grad_.resize({o, v});
    loo_.resize({o, o});
    lvv_.resize({v, v});
    for (auto* block :
         {&direct_, &crossed_, &theta_, &pair_, &swap_, &w_, &x_, &dual_, &exchange_, &dw_, &dx_, &work_, &other_})
    {
        block->resize({o, v, o, v});
    }
    y_.resize({o, o, v, v});
    dt_.resize({o, o, v, v});
    integral_.resize({o, o, v, v});
    hole_.resize({o, o, o, o});
    ladder_.resize({o, o, o, o});
    particle_.resize({v, v, v, v});
    virtual_dual_.resize({v, v, v, v});
    next_.resize(o * v + o * v * (o * v + 1) / 2);
    delta_.resize(next_.size());
    dress();
}

void CcsdLambda::dress()
{
    const int o = o_;
    const int v = v_;
    const int n = n_;
    const int ov = o * v;
    const auto& t = t_.t2;
    Matrix bra = xt::eye<double>(n);
    Matrix ket = bra;
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            bra(i, o + a) = -t_.t1(i, a);
            ket(o + a, i) = t_.t1(i, a);
        }
    }
    g_ = ao2mo_block(t_.eri, bra, ket, bra, ket);
    // F' = (1-t) [F + J(2t)-K(t)] (1+t). The canonical diagonal is
    // already in the denominators. The vo block never enters the adjoint.
    Matrix df = xt::zeros<double>(f_.shape());
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < n; ++q)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int a = 0; a < v; ++a)
                {
                    df(p, q) += t_.t1(i, a) * (2 * t_.eri(p, q, i, o + a) - t_.eri(p, o + a, i, q));
                }
            }
        }
    }
    Matrix tmp = xt::linalg::dot(df, ket);
    f_ = xt::linalg::dot(xt::transpose(bra), tmp);

    // J and K in particle-hole order, T, its exchange X, and B=2T-X.
#pragma omp parallel for
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int b = 0; b < v; ++b)
                {
                    direct_(i, a, j, b) = g_(i, o + a, j, o + b);
                    integral_(i, j, a, b) = direct_(i, a, j, b);
                    crossed_(i, a, j, b) = g_(i, o + b, j, o + a);
                    pair_(i, a, j, b) = t(i, j, a, b);
                    swap_(i, a, j, b) = t(i, j, b, a);
                    theta_(i, a, j, b) = 2 * t(i, j, a, b) - t(i, j, b, a);
                    w_(i, a, j, b) = g_(j, o + b, o + a, i);
                    x_(i, a, j, b) = g_(j, i, o + a, o + b);
                }
            }
        }
    }
    // W = w + (B J - T K)/2 and V = x - X K/2.
    gemm('N', 'N', ov, ov, ov, .5, direct_.data(), ov, theta_.data(), ov, 1, w_.data(), ov);
    gemm('N', 'N', ov, ov, ov, -.5, crossed_.data(), ov, pair_.data(), ov, 1, w_.data(), ov);
    gemm('N', 'N', ov, ov, ov, -.5, crossed_.data(), ov, swap_.data(), ov, 1, x_.data(), ov);
    dress_ladders();
}

void CcsdLambda::dress_ladders()
{
    const auto& t = t_.t2;
    const int o = o_;
    const int v = v_;
    for (int a = 0; a < v; ++a)
    {
        for (int c = 0; c < v; ++c)
        {
            double z = f_(o + a, o + c);
            for (int k = 0; k < o; ++k)
            {
                for (int l = 0; l < o; ++l)
                {
                    for (int d = 0; d < v; ++d)
                    {
                        z -= theta_(k, a, l, d) * direct_(k, c, l, d);
                    }
                }
            }
            lvv_(a, c) = z;
            for (int b = 0; b < v; ++b)
            {
                for (int d = 0; d < v; ++d)
                {
                    particle_(a, b, c, d) = g_(o + a, o + c, o + b, o + d);
                }
            }
        }
    }
    for (int k = 0; k < o; ++k)
    {
        for (int i = 0; i < o; ++i)
        {
            double z = f_(k, i);
            for (int l = 0; l < o; ++l)
            {
                for (int c = 0; c < v; ++c)
                {
                    for (int d = 0; d < v; ++d)
                    {
                        z += theta_(i, c, l, d) * direct_(k, c, l, d);
                    }
                }
            }
            loo_(k, i) = z;
            for (int l = 0; l < o; ++l)
            {
                for (int j = 0; j < o; ++j)
                {
                    hole_(k, l, i, j) = g_(k, i, l, j);
                }
            }
        }
    }
    gemm('T', 'N', o * o, o * o, v * v, 1, t.data(), v * v, integral_.data(), v * v, 1, hole_.data(), o * o);
}

// R(ij,ab) = W(kl,ij) T(kl,ab) + T(ij,cd) V(ab,cd).
// W = g + J T^t. Both ladder duals are needed for the density.
void CcsdLambda::ladders()
{
    const int o = o_;
    const int v = v_;
    const int oo = o * o;
    const int vv = v * v;
    const double* t = t_.t2.data();
    gemm('N', 'N', vv, oo, oo, 1, y_.data(), vv, hole_.data(), oo, 0, dt_.data(), vv);
    gemm('N', 'N', vv, oo, vv, 1, particle_.data(), vv, y_.data(), vv, 1, dt_.data(), vv);
    gemm('T', 'N', oo, oo, vv, 1, y_.data(), vv, t, vv, 0, ladder_.data(), oo);
    gemm('N', 'T', vv, vv, oo, 1, t, vv, y_.data(), vv, 0, virtual_dual_.data(), vv);
    for (int a = 0; a < v; ++a)
    {
        for (int b = 0; b < v; ++b)
        {
            for (int c = 0; c < v; ++c)
            {
                for (int d = 0; d < v; ++d)
                {
                    two_(o + a, o + c, o + b, o + d) = virtual_dual_(a, b, c, d);
                }
            }
        }
    }
#pragma omp parallel for
    for (int k = 0; k < o; ++k)
    {
        for (int l = 0; l < o; ++l)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int j = 0; j < o; ++j)
                {
                    two_(k, i, l, j) = ladder_(k, l, i, j);
                }
            }
        }
    }
    // dt += barW^t J and barJ = barW T.
    gemm('N', 'T', vv, oo, oo, 1, integral_.data(), vv, ladder_.data(), oo, 1, dt_.data(), vv);
    gemm('N', 'N', vv, oo, oo, 1, t, vv, ladder_.data(), oo, 0, other_.data(), vv);
#pragma omp parallel for
    for (int k = 0; k < o; ++k)
    {
        for (int l = 0; l < o; ++l)
        {
            for (int c = 0; c < v; ++c)
            {
                for (int d = 0; d < v; ++d)
                {
                    two_(k, o + c, l, o + d) = other_.data()[((static_cast<std::size_t>(k) * o + l) * v + c) * v + d];
                }
            }
        }
    }
}

// Reverse the particle-hole part 2 Y : (W B - V T - swap(V X)).
// The factor two includes simultaneous pair exchange. Y = 2 Lambda - swap(Lambda).
void CcsdLambda::rings()
{
    const int o = o_;
    const int v = v_;
    const int m = o * v;
    gemm('N', 'N', m, m, m, 2, theta_.data(), m, dual_.data(), m, 0, dw_.data(), m);
    gemm('N', 'N', m, m, m, -2, pair_.data(), m, dual_.data(), m, 0, dx_.data(), m);
    gemm('N', 'N', m, m, m, -2, swap_.data(), m, exchange_.data(), m, 1, dx_.data(), m);

    // dB, dX receive contributions from both the product and its dressing.
    gemm('N', 'T', m, m, m, 2, dual_.data(), m, w_.data(), m, 0, work_.data(), m);
    gemm('N', 'N', m, m, m, .5, direct_.data(), m, dw_.data(), m, 1, work_.data(), m);
    gemm('N', 'T', m, m, m, -2, exchange_.data(), m, x_.data(), m, 0, other_.data(), m);
    gemm('N', 'N', m, m, m, -.5, crossed_.data(), m, dx_.data(), m, 1, other_.data(), m);
    // The exchanged dual is no longer needed.
    gemm('N', 'T', m, m, m, -2, dual_.data(), m, x_.data(), m, 0, exchange_.data(), m);
    gemm('N', 'N', m, m, m, -.5, crossed_.data(), m, dw_.data(), m, 1, exchange_.data(), m);
#pragma omp parallel for
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int b = 0; b < v; ++b)
                {
                    dt_(i, j, a, b) +=
                        2 * work_(i, a, j, b) - work_(i, b, j, a) + other_(i, b, j, a) + exchange_(i, a, j, b);
                    two_(j, o + b, o + a, i) = dw_(i, a, j, b);
                    two_(j, i, o + a, o + b) = dx_(i, a, j, b);
                }
            }
        }
    }
    // barJ = B^t barW/2, barK = -(T^t barW + X^t barV)/2.
    gemm('N', 'T', m, m, m, .5, dw_.data(), m, theta_.data(), m, 0, work_.data(), m);
    gemm('N', 'T', m, m, m, -.5, dw_.data(), m, pair_.data(), m, 0, other_.data(), m);
    gemm('N', 'T', m, m, m, -.5, dx_.data(), m, swap_.data(), m, 1, other_.data(), m);
#pragma omp parallel for
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int b = 0; b < v; ++b)
                {
                    two_(i, o + a, j, o + b) += work_(i, a, j, b) + other_(i, b, j, a);
                }
            }
        }
    }
}

// One-body vertices and their T2 dressings. The remaining singles
// terms are theta(ik,cd) g(ac,kd) - theta(kl,ad) g(ki,ld).
void CcsdLambda::fock(const Matrix& singles)
{
    const int o = o_;
    const int v = v_;
    const auto& t = t_.t2;
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            const double z = 2 * singles(i, a);
            one_(o + a, i) = z;
            for (int k = 0; k < o; ++k)
            {
                for (int c = 0; c < v; ++c)
                {
                    one_(k, o + c) += z * theta_(i, a, k, c);
                    for (int d = 0; d < v; ++d)
                    {
                        two_(o + a, o + c, k, o + d) += z * theta_(i, c, k, d);
                    }
                    for (int l = 0; l < o; ++l)
                    {
                        two_(k, i, l, o + c) -= z * theta_(k, a, l, c);
                    }
                }
            }
        }
    }
    const int width = o * v * v;
    gemm('T', 'N', o, o, width, -2, y_.data(), width, t.data(), width, 0, one_.data(), n_);
    gemm('N', 'N', width, o, o, -2, y_.data(), width, loo_.data(), o, 1, dt_.data(), width);
    // Contract the last index in lieu of the first by simultaneous pair symmetry.
    gemm('N', 'T', v, v, o * o * v, 2, t.data(), v, y_.data(), v, 0, &one_(o, o), n_);
    gemm('N', 'N', v, o * o * v, v, 2, lvv_.data(), v, y_.data(), v, 1, dt_.data(), v);

    // Differentiate the two Fock dressings as matrix products. For each
    // (j,b) column of J and theta, accumulate D_oo^T J - J D_vv^T and
    // D_oo theta - theta D_vv over (i,a), with D = one_.
    const int ov = o * v;
    gemm('N', 'T', width, o, o, 1, direct_.data(), width, one_.data(), n_, 0, work_.data(), width);
    gemm('N', 'N', width, o, o, 1, theta_.data(), width, one_.data(), n_, 0, other_.data(), width);
#pragma omp parallel for
    for (int i = 0; i < o; ++i)
    {
        gemm('N', 'N', ov, v, v, -1, &direct_(i, 0, 0, 0), ov, &one_(o, o), n_, 1, &work_(i, 0, 0, 0), ov);
        gemm('N', 'T', ov, v, v, -1, &theta_(i, 0, 0, 0), ov, &one_(o, o), n_, 1, &other_(i, 0, 0, 0), ov);

        // Pair exchange exposes g(ca,jb) and g(ik,jb) as submatrices
        // of g(jb,:,:). Store 2 (L1 g_vv - g_oo L1) in the spent ring dual.
        for (int b = 0; b < v; ++b)
        {
            double* block = &dual_(i, b, 0, 0);
            gemm('N', 'N', v, o, v, 2, &g_(i, o + b, o, o), n_, singles.data(), v, 0, block, v);
            gemm('N', 'N', v, o, o, -2, singles.data(), v, &g_(i, o + b, 0, 0), n_, 1, block, v);
        }
    }
    // Accumulate first with respect to theta, then apply the spin metric once.
#pragma omp parallel for
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int b = 0; b < v; ++b)
                {
                    work_(i, a, j, b) += direct_(i, a, j, b) + 2 * singles(i, a) * f_(j, o + b) + dual_(j, b, i, a);
                    two_(i, o + a, j, o + b) += theta_(i, a, j, b) + other_(i, a, j, b);
                    two_(o + a, i, o + b, j) = y_(i, j, a, b);
                }
            }
        }
    }
#pragma omp parallel for
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int b = 0; b < v; ++b)
                {
                    dt_(i, j, a, b) += 2 * work_(i, a, j, b) - work_(i, b, j, a);
                }
            }
        }
    }
}

// d exp(-T1) H exp(T1) / dt_ia = [H', E_ai]. Pair-symmetrize
// the integral adjoint into Gamma before contracting the two free axes.
void CcsdLambda::orbital_derivative()
{
    const int o = o_;
    const int v = v_;
    const int n = n_;
    const int nn = n * n;
    // Block the in-place pair transpose so both halves stay in cache.
    constexpr int tile = 32;
#pragma omp parallel for schedule(dynamic)
    for (int first = 0; first < nn; first += tile)
    {
        for (int second = 0; second <= first; second += tile)
        {
            for (int p = first; p < std::min(first + tile, nn); ++p)
            {
                for (int q = second; q < std::min(second + tile, p + 1); ++q)
                {
                    double& a = two_.data()[static_cast<std::size_t>(p) * nn + q];
                    double& b = two_.data()[static_cast<std::size_t>(q) * nn + p];
                    const double sum = a + b;
                    a = sum;
                    b = sum;
                }
            }
        }
    }
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            double z = 2 * f_(i, o + a);
            for (int p = 0; p < n; ++p)
            {
                z += one_(p, i) * f_(p, o + a) - one_(o + a, p) * f_(i, p);
                for (int q = 0; q < n; ++q)
                {
                    z += one_(p, q) * (2 * g_(p, q, i, o + a) - g_(p, o + a, i, q));
                }
            }
            grad_(i, a) = z;
        }
    }
    gemm('T', 'N', v, o, n * nn, -1, &two_(o, 0, 0, 0), n * nn, g_.data(), n * nn, 1, grad_.data(), v);
    for (int p = 0; p < n; ++p)
    {
        gemm('T', 'N', v, o, nn, 1, &g_(p, o, 0, 0), nn, &two_(p, 0, 0, 0), nn, 1, grad_.data(), v);
    }
}

double CcsdLambda::update(const Matrix& singles, const Tensor& doubles)
{
    if (t_.trivial || singles.shape() != t_.t1.shape() || doubles.shape() != t_.t2.shape())
    {
        throw std::invalid_argument("CCSD Lambda: incompatible active space");
    }
    evaluated_ = false;
    const int o = o_;
    const int v = v_;
    one_.fill(0);
    two_.fill(0);
#pragma omp parallel for
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int b = 0; b < v; ++b)
                {
                    const double z = 2 * doubles(i, j, a, b) - doubles(i, j, b, a);
                    y_(i, j, a, b) = z;
                    dual_(i, a, j, b) = z;
                    exchange_(i, b, j, a) = z;
                }
            }
        }
    }
    ladders();
    rings();
    fock(singles);
    orbital_derivative();
    if (response_)
    {
        // The fixed derivative of (T) uses the same inverse spin metric
        // and preconditioner as the derivative of the CCSD Lagrangian.
        grad_.plus_assign(response_->singles);
        dt_.plus_assign(response_->doubles);
    }

    // Inverse spin metric: 1/2 on singles, (2 + Pab)/3 on doubles.
    // Project onto simultaneous exchange and keep one triangle for DIIS.
    std::size_t pos = 0;
    double norm = 0;
    const auto pack = [&](double value, double old) {
        next_[pos] = value;
        delta_[pos++] = value - old;
        norm += (value - old) * (value - old);
    };
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            pack(grad_(i, a) / (2 * t_.eia(i, a)), singles(i, a));
        }
    }
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j <= i; ++j)
            {
                for (int b = 0; b < (i == j ? a + 1 : v); ++b)
                {
                    const double z = 2 * (dt_(i, j, a, b) + dt_(j, i, b, a)) + dt_(i, j, b, a) + dt_(j, i, a, b);
                    pack(z / (6 * t_.eijab(i, j, a, b)), doubles(i, j, a, b));
                }
            }
        }
    }
    if (!std::isfinite(norm))
    {
        throw std::invalid_argument("CCSD: nonfinite Lambda increment");
    }
    evaluated_ = true;
    return std::sqrt(norm);
}

void CcsdLambda::mix(Matrix& singles, Tensor& doubles, CcAmplitudeDiis* diis) const
{
    if (!evaluated_ || singles.shape() != t_.t1.shape() || doubles.shape() != t_.t2.shape())
    {
        throw std::invalid_argument("CCSD Lambda: need a matching update");
    }
    const auto mixed = diis ? diis->step(next_, delta_) : std::vector<double>{};
    const auto& values = diis ? mixed : next_;
    std::copy_n(values.data(), singles.size(), singles.data());
    std::size_t pos = singles.size();
    for (int i = 0; i < o_; ++i)
    {
        for (int a = 0; a < v_; ++a)
        {
            for (int j = 0; j <= i; ++j)
            {
                for (int b = 0; b < (i == j ? a + 1 : v_); ++b)
                {
                    const double z = values[pos++];
                    doubles(i, j, a, b) = z;
                    doubles(j, i, b, a) = z;
                }
            }
        }
    }
}
} // namespace ATV::cpu::scf::internal
