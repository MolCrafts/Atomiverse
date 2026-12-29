/// @file cpu/scf/internal/orbital_hessian.cpp
/// @brief OrbitalHessian — occ-virt MO-ERI transform (constructor) plus the
///        σ± products, dense builds, and Davidson diagonal per channel.

#include "atomiverse/cpu/scf/internal/orbital_hessian.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cblas.h>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xstrided_view.hpp>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/rpa.h"

namespace ATV::cpu::scf::internal
{

namespace
{
/// Channel weight of the Coulomb term 4(ai|bj) in (A+B): 4 for singlet,
/// 0 for triplet. The exchange terms −(ij|ab) − (aj|bi) are shared.
double coulomb_weight(Channel ch) { return (ch == Channel::singlet) ? 4.0 : 0.0; }

/// (ij|ab) of an engine without a tensor cache.
xt::xtensor<double, 4> direct_exchange(const ExactJK& engine, const xt::xtensor<double, 2>& Co,
                                       const xt::xtensor<double, 2>& Cv)
{
    // Pair symmetry gives (ij|ab)μ = [Cvᵀ Jμ(Co_i Co_jᵀ) Cv]ab.
    // Reuse each shell pass across all virtual pairs, with O(n²) scratch.
    const int n = static_cast<int>(Co.shape(0));
    const int no = static_cast<int>(Co.shape(1));
    const int nv = static_cast<int>(Cv.shape(1));
    xt::xtensor<double, 4> exchange = xt::empty<double>({no, no, nv, nv});
    RealMatrix density = xt::empty<double>({n, n});
    RealMatrix J = xt::empty<double>({n, n});
    const JKRequest request{&density, &J};
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            for (int r = 0; r < n; ++r)
            {
                for (int c = 0; c < n; ++c)
                    density(r, c) = 0.5 * (Co(r, i) * Co(c, j) + Co(r, j) * Co(c, i));
            }
            engine.compute({&request, 1});
            const RealMatrix projected = xt::linalg::dot(xt::transpose(Cv), xt::linalg::dot(J, Cv));
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                    exchange(i, j, a, b) = exchange(j, i, a, b) = projected(a, b);
            }
        }
    }
    return exchange;
}
} // namespace

OrbitalHessian::OrbitalHessian(const SlaterDeterminant& det, const xt::xtensor<double, 4>& eri_ao, const ExactJK* cache,
                               const ExactJK* lr, double beta, double mu)
{
    if (!det.restricted())
    {
        throw std::invalid_argument("OrbitalHessian: requires a restricted (closed-shell RHF) "
                                    "determinant — UHF-based stability is out of scope here");
    }

    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const RealVector& eps = det.orbital_energies(SlaterDeterminant::Spin::alpha);
    const RealVector& f = det.occupations(SlaterDeterminant::Spin::alpha);
    const int n = static_cast<int>(C.shape()[0]);
    const int n_mo = static_cast<int>(C.shape()[1]);

    // Integer-occupation split into occupied / virtual column lists (the
    // orbital Hessian of a fractional-occupation state is not a single-
    // determinant Hessian — refuse, no fallback).
    std::vector<int> occ;
    std::vector<int> virt;
    occ.reserve(n_mo);
    virt.reserve(n_mo);
    for (int p = 0; p < n_mo; ++p)
    {
        const double fp = f(p);
        if (fp == 1.0)
        {
            occ.push_back(p);
        }
        else if (fp == 0.0)
        {
            virt.push_back(p);
        }
        else
        {
            throw std::invalid_argument("OrbitalHessian: fractional occupation f[" + std::to_string(p) + "] = " +
                                        std::to_string(fp) + " — the A/B kernel is defined for integer occupations");
        }
    }
    no_ = static_cast<int>(occ.size());
    nv_ = static_cast<int>(virt.size());
    if (no_ == 0)
        throw std::invalid_argument("OrbitalHessian: no occupied orbitals — empty determinant");
    if (nv_ == 0)
    {
        throw std::invalid_argument("OrbitalHessian: no virtual orbitals (n_occ=" + std::to_string(no_) +
                                    ", n_virt=0) — there are no occ→virt rotations, the orbital "
                                    "Hessian is undefined (e.g. He/STO-3G: one basis function, "
                                    "one doubly occupied orbital)");
    }
    if (cache)
    {
        const std::size_t pairs = static_cast<std::size_t>(n) * (n + 1) / 2;
        if (!cache->coulomb_cache_screening_bound() || cache->cache_bytes() != pairs * (pairs + 1) / 2 * sizeof(double))
            throw std::invalid_argument("OrbitalHessian: expected bare AO cache matching determinant");
    }
    else if (static_cast<int>(eri_ao.shape()[0]) != n || static_cast<int>(eri_ao.shape()[1]) != n ||
             static_cast<int>(eri_ao.shape()[2]) != n || static_cast<int>(eri_ao.shape()[3]) != n)
    {
        throw std::invalid_argument("OrbitalHessian: AO ERI dimension " + std::to_string(eri_ao.shape()[0]) +
                                    " != determinant AO " + "dimension " + std::to_string(n) +
                                    " (the dense ERI must be in the working AO dimension — "
                                    "spherical count for spherical-convention bases)");
    }

    // Occupied / virtual coefficient blocks (row-major working copies for
    // the quarter transform) + the matching energies.
    xt::xtensor<double, 2> Co = xt::zeros<double>({n, no_});
    xt::xtensor<double, 2> Cv = xt::zeros<double>({n, nv_});
    eps_occ_ = xt::zeros<double>({static_cast<std::size_t>(no_)});
    eps_virt_ = xt::zeros<double>({static_cast<std::size_t>(nv_)});
    for (int i = 0; i < no_; ++i)
    {
        eps_occ_(i) = eps(occ[static_cast<std::size_t>(i)]);
        for (int ao = 0; ao < n; ++ao)
            Co(ao, i) = C(ao, occ[static_cast<std::size_t>(i)]);
    }
    for (int a = 0; a < nv_; ++a)
    {
        eps_virt_(a) = eps(virt[static_cast<std::size_t>(a)]);
        for (int ao = 0; ao < n; ++ao)
            Cv(ao, a) = C(ao, virt[static_cast<std::size_t>(a)]);
    }

    if (beta != 0)
    {
        if (!lr || !lr->matches_erf(n, mu))
            throw std::invalid_argument("OrbitalHessian: missing or mismatched erf exchange engine");
        if (lr->cached())
        {
            lr_exchange_ = ao2mo_cached_ov(*lr, Co, Co, Cv, Cv);
        }
        else
        {
            lr_exchange_ = direct_exchange(*lr, Co, Cv);
        }
        lr_exchange_ *= beta;
    }

    // The one-time O(N⁵) quarter transforms: (ai|bj) and (ij|ab).
    if (cache)
    {
        ovov_ = ao2mo_cached_ov(*cache, Cv, Co, Cv, Co);
        oovv_ = ao2mo_cached_ov(*cache, Co, Co, Cv, Cv);
        return;
    }
    ovov_ = transform_block_(eri_ao, Cv, Co, Cv, Co);
    oovv_ = transform_block_(eri_ao, Co, Co, Cv, Cv);
}

xt::xtensor<double, 4> OrbitalHessian::transform_block_(const xt::xtensor<double, 4>& eri_ao,
                                                        const xt::xtensor<double, 2>& C0,
                                                        const xt::xtensor<double, 2>& C1,
                                                        const xt::xtensor<double, 2>& C2,
                                                        const xt::xtensor<double, 2>& C3)
{
    // For row-major X[rows,n] and C[n,k], the next quarter needs
    // (X C)^T[k,rows]. Column-major BLAS sees both inputs transposed
    // and writes X C straight into that layout. Rotating the last axis
    // to the front four times restores chemist order [p,q,r,s].
    static_assert(xt::xtensor<double, 4>::static_layout == xt::layout_type::row_major);
    static_assert(xt::xtensor<double, 2>::static_layout == xt::layout_type::row_major);
    xt::xtensor<double, 4> cur;
    const auto* input = &eri_ao;
    for (const auto* coeff : {&C3, &C2, &C1, &C0})
    {
        const auto& sh = input->shape();
        const auto rows = sh[0] * sh[1] * sh[2];
        if (rows > std::numeric_limits<int>::max())
            throw std::overflow_error("OrbitalHessian: quarter transform exceeds BLAS integer range");
        const int m = static_cast<int>(rows);
        const int n = static_cast<int>(sh[3]);
        const int k = static_cast<int>(coeff->shape(1));
        auto next = xt::xtensor<double, 4>::from_shape({coeff->shape(1), sh[0], sh[1], sh[2]});
        linalg::internal::gemm('T', 'T', m, k, n, 1.0, input->data(), n, coeff->data(), k, 0.0, next.data(), m);
        cur = std::move(next);
        input = &cur;
    }
    return cur;
}

void OrbitalHessian::sigma_A(const RealMatrix& V, RealMatrix& W, int first, int end, Channel ch, double alpha_hf) const
{
    const int n = n_ov();
    if (&V == &W || V.shape() != W.shape() || static_cast<int>(V.shape(0)) != n || first < 0 || first >= end ||
        end > static_cast<int>(V.shape(1)))
        throw std::invalid_argument("OrbitalHessian::sigma_A: invalid trial panels");

    // (aj|bi) cancels in [(A+B)+(A-B)]/2. Pack a strip of A transposed
    // so each integral is read once per block, independent of root count.
    constexpr int rows = 32;
#pragma omp parallel if (n > rows)
    // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
    {
        RealMatrix strip = xt::empty<double>({n, std::min(n, rows)});
#pragma omp for schedule(static)
        for (int start = 0; start < n; start += rows)
        {
            const int count = std::min(rows, n - start);
            for (int r = 0; r < count; ++r)
            {
                const int p = start + r;
                const int a = p / no_;
                const int i = p % no_;
                for (int j = 0; j < no_; ++j)
                {
                    for (int b = 0; b < nv_; ++b)
                    {
                        strip(b * no_ + j, r) =
                            -alpha_hf * oovv_(i, j, a, b) - (lr_exchange_.size() ? lr_exchange_(i, j, a, b) : 0.0);
                    }
                }
                if (ch == Channel::singlet)
                {
                    for (int q = 0; q < n; ++q)
                        strip(q, r) += 2.0 * ovov_.data()[static_cast<std::size_t>(p) * n + q];
                }
                strip(p, r) += eps_virt_(a) - eps_occ_(i);
            }
            linalg::internal::gemm('T', 'N', count, end - first, n, 1., strip.data(), n, &V(0, first), n, 0.,
                                   &W(start, first), n);
        }
    }
}

void OrbitalHessian::sigma_pair(const RealMatrix& V, RealMatrix& plus, RealMatrix& minus, int first, int end,
                                Channel ch, double alpha_hf) const
{
    const int n = n_ov();
    if (&V == &plus || &V == &minus || &plus == &minus || V.shape() != plus.shape() || V.shape() != minus.shape() ||
        static_cast<int>(V.shape(0)) != n || first < 0 || first >= end || end > static_cast<int>(V.shape(1)))
        throw std::invalid_argument("OrbitalHessian::sigma_pair: invalid trial panels");
    const double cw = coulomb_weight(ch);
    constexpr int rows = 16;
#pragma omp parallel if (n > rows)
    // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
    {
        RealMatrix P = xt::empty<double>({n, std::min(n, rows)});
        RealMatrix Q = xt::empty<double>({n, std::min(n, rows)});
#pragma omp for schedule(static)
        for (int start = 0; start < n; start += rows)
        {
            const int count = std::min(rows, n - start);
            for (int r = 0; r < count; ++r)
            {
                const int p = start + r;
                const int a = p / no_;
                const int i = p % no_;
                for (int b = 0; b < nv_; ++b)
                {
                    for (int j = 0; j < no_; ++j)
                    {
                        const int q = b * no_ + j;
                        const double D = oovv_(i, j, a, b);
                        const double E = ovov_(a, j, b, i);
                        P(q, r) = cw * ovov_(a, i, b, j) - alpha_hf * (D + E);
                        Q(q, r) = alpha_hf * (E - D);
                    }
                }
                const double gap = eps_virt_(a) - eps_occ_(i);
                P(p, r) += gap;
                Q(p, r) += gap;
            }
            linalg::internal::gemm('T', 'N', count, end - first, n, 1., P.data(), n, &V(0, first), n, 0.,
                                   &plus(start, first), n);
            linalg::internal::gemm('T', 'N', count, end - first, n, 1., Q.data(), n, &V(0, first), n, 0.,
                                   &minus(start, first), n);
        }
    }
}

RealVector OrbitalHessian::sigma_plus(const RealVector& v, Channel ch, double alpha_hf) const
{
    if (static_cast<int>(v.size()) != n_ov())
    {
        throw std::invalid_argument("OrbitalHessian::sigma_plus: v.size() = " + std::to_string(v.size()) +
                                    " != n_ov = " + std::to_string(n_ov()));
    }
    const double cw = coulomb_weight(ch);
    RealVector y = xt::zeros<double>({v.size()});
    // Contract the two row-major integral blocks in storage order. Each
    // (ij|ab) slice acts on v(b,j), contiguous after one O(n_ov) transpose.
    // Only vectors are packed, never the O(n_ov²) orbital Hessian.
    const RealMatrix trial = xt::reshape_view(v, {nv_, no_});
    RealMatrix exchange = xt::zeros<double>({nv_, no_});
    const int n = n_ov();
#pragma omp parallel if (n > 512)
    {
#pragma omp for schedule(static)
        for (int i = 0; i < no_; ++i)
        {
            for (int j = 0; j < no_; ++j)
            {
                cblas_dgemv(CblasRowMajor, CblasNoTrans, nv_, nv_, -alpha_hf, &oovv_(i, j, 0, 0), nv_, &trial(0, j), 1,
                            1., &exchange(0, i), 1);
            }
        }
#pragma omp for schedule(static)
        for (int a = 0; a < nv_; ++a)
        {
            double* row = &y(a * no_);
            for (int i = 0; i < no_; ++i)
                row[i] = (eps_virt_(a) - eps_occ_(i)) * trial(a, i) + exchange(a, i);

            // At fixed a, (ai|bj) contracts over bj. At fixed a,j, read
            // (aj|bi) as a b-by-i matrix and contract its transpose over b.
            if (cw != 0.)
                cblas_dgemv(CblasRowMajor, CblasNoTrans, no_, n, cw, &ovov_(a, 0, 0, 0), n, v.data(), 1, 1., row, 1);
            for (int j = 0; j < no_; ++j)
            {
                cblas_dgemv(CblasRowMajor, CblasTrans, nv_, no_, -alpha_hf, &ovov_(a, j, 0, 0), no_, &trial(0, j), 1,
                            1., row, 1);
            }
        }
    }
    return y;
}

RealVector OrbitalHessian::sigma_minus(const RealVector& v, Channel ch, double alpha_hf) const
{
    (void)ch; // (A − B) is channel-independent for real closed-shell orbitals
    if (static_cast<int>(v.size()) != n_ov())
    {
        throw std::invalid_argument("OrbitalHessian::sigma_minus: v.size() = " + std::to_string(v.size()) +
                                    " != n_ov = " + std::to_string(n_ov()));
    }
    RealVector y = xt::zeros<double>({v.size()});
    for (int a = 0; a < nv_; ++a)
    {
        for (int i = 0; i < no_; ++i)
        {
            const int p = a * no_ + i;
            double acc = (eps_virt_(a) - eps_occ_(i)) * v(p);
            for (int b = 0; b < nv_; ++b)
            {
                for (int j = 0; j < no_; ++j)
                {
                    const int q = b * no_ + j;
                    acc += alpha_hf * (ovov_(a, j, b, i) - oovv_(i, j, a, b)) * v(q);
                }
            }
            y(p) = acc;
        }
    }
    return y;
}

RealMatrix OrbitalHessian::dense_plus(Channel ch, double alpha_hf, std::span<const Transition> pairs) const
{
    const double cw = coulomb_weight(ch);
    const std::size_t nov = pairs.empty() ? static_cast<std::size_t>(n_ov()) : pairs.size();
    RealMatrix M = xt::zeros<double>({nov, nov});
    for (std::size_t q = 0; q < nov; ++q)
    {
        const int b = pairs.empty() ? static_cast<int>(q / no_) : pairs[q].a;
        const int j = pairs.empty() ? static_cast<int>(q % no_) : pairs[q].i;
        for (std::size_t p = 0; p < nov; ++p)
        {
            const int a = pairs.empty() ? static_cast<int>(p / no_) : pairs[p].a;
            const int i = pairs.empty() ? static_cast<int>(p % no_) : pairs[p].i;
            double val = cw * ovov_(a, i, b, j) - alpha_hf * (oovv_(i, j, a, b) + ovov_(a, j, b, i));
            if (a == b && i == j)
                val += eps_virt_(a) - eps_occ_(i);
            M(p, q) = val;
        }
    }
    return M;
}

RealMatrix OrbitalHessian::dense_minus(Channel ch, double alpha_hf, std::span<const Transition> pairs) const
{
    (void)ch; // (A − B) is channel-independent for real closed-shell orbitals
    const std::size_t nov = pairs.empty() ? static_cast<std::size_t>(n_ov()) : pairs.size();
    RealMatrix M = xt::zeros<double>({nov, nov});
    for (std::size_t q = 0; q < nov; ++q)
    {
        const int b = pairs.empty() ? static_cast<int>(q / no_) : pairs[q].a;
        const int j = pairs.empty() ? static_cast<int>(q % no_) : pairs[q].i;
        for (std::size_t p = 0; p < nov; ++p)
        {
            const int a = pairs.empty() ? static_cast<int>(p / no_) : pairs[p].a;
            const int i = pairs.empty() ? static_cast<int>(p % no_) : pairs[p].i;
            double val = alpha_hf * (ovov_(a, j, b, i) - oovv_(i, j, a, b));
            if (a == b && i == j)
                val += eps_virt_(a) - eps_occ_(i);
            M(p, q) = val;
        }
    }
    return M;
}

RealMatrix OrbitalHessian::dense_A(Channel ch, double alpha_hf) const
{
    // Singlet A carries the Coulomb 2(ai|jb); triplet does not. Exact
    // exchange is scaled by alpha_hf on both channels (hyb = 1 → HF/CIS).
    const double coul = (ch == Channel::singlet) ? 2.0 : 0.0;
    const auto nov = static_cast<std::size_t>(n_ov());
    RealMatrix A = xt::zeros<double>({nov, nov});
    for (int a = 0; a < nv_; ++a)
    {
        for (int i = 0; i < no_; ++i)
        {
            for (int b = 0; b < nv_; ++b)
            {
                for (int j = 0; j < no_; ++j)
                {
                    const int p = a * no_ + i;
                    const int q = b * no_ + j;
                    // ovov_(a,i,b,j) = (ai|bj); real orbitals ⇒ (ai|jb)=(ai|bj).
                    double val = coul * ovov_(a, i, b, j) - alpha_hf * oovv_(i, j, a, b) -
                                 (lr_exchange_.size() ? lr_exchange_(i, j, a, b) : 0.0);
                    if (a == b && i == j)
                        val += eps_virt_(a) - eps_occ_(i);
                    A(p, q) = val;
                }
            }
        }
    }
    return A;
}

RealMatrix OrbitalHessian::dense_B(Channel ch, double alpha_hf) const
{
    // Singlet B carries Coulomb 2(ai|bj); triplet does not. Exact exchange
    // −α (aj|bi) on both channels. No orbital-energy diagonal on B.
    const double coul = (ch == Channel::singlet) ? 2.0 : 0.0;
    const auto nov = static_cast<std::size_t>(n_ov());
    RealMatrix B = xt::zeros<double>({nov, nov});
    for (int a = 0; a < nv_; ++a)
    {
        for (int i = 0; i < no_; ++i)
        {
            for (int b = 0; b < nv_; ++b)
            {
                for (int j = 0; j < no_; ++j)
                {
                    const int p = a * no_ + i;
                    const int q = b * no_ + j;
                    // ovov_(a,i,b,j)=(ai|bj); ovov_(a,j,b,i)=(aj|bi).
                    B(p, q) = coul * ovov_(a, i, b, j) - alpha_hf * ovov_(a, j, b, i);
                }
            }
        }
    }
    return B;
}

RealVector OrbitalHessian::diagonal_plus(Channel ch, double alpha_hf) const
{
    const double cw = coulomb_weight(ch);
    RealVector d = xt::zeros<double>({static_cast<std::size_t>(n_ov())});
    for (int a = 0; a < nv_; ++a)
    {
        for (int i = 0; i < no_; ++i)
        {
            d(a * no_ + i) =
                eps_virt_(a) - eps_occ_(i) + (cw - alpha_hf) * ovov_(a, i, a, i) - alpha_hf * oovv_(i, i, a, a);
        }
    }
    return d;
}

RealVector OrbitalHessian::tda_diagonal(Channel ch, double alpha_hf) const
{
    auto d = diagonal_plus(ch, alpha_hf);
    if (lr_exchange_.size())
    {
        for (int a = 0; a < nv_; ++a)
        {
            for (int i = 0; i < no_; ++i)
                d(a * no_ + i) -= lr_exchange_(i, i, a, a);
        }
    }
    return d;
}

DirectRpaResult OrbitalHessian::direct_rpa(Channel ch, double alpha_hf) const
{
    const RealMatrix A = dense_A(ch, alpha_hf);
    const RealMatrix B = dense_B(ch, alpha_hf);
    const std::size_t n = A.shape()[0];

    double tr_A = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        tr_A += A(i, i);

    const RealMatrix Mp = A + B;
    RealMatrix Mm = A - B;
    // For direct response A-B is exactly the gap diagonal. Subtracting
    // the Coulomb terms can round a boundary gap above the stability floor.
    if (alpha_hf == 0.0)
    {
        for (int a = 0; a < nv_; ++a)
        {
            for (int i = 0; i < no_; ++i)
            {
                const int p = a * no_ + i;
                Mm(p, p) = eps_virt_(a) - eps_occ_(i);
            }
        }
    }
    for (std::size_t p = 0; p < Mp.size(); ++p)
    {
        if (!std::isfinite(Mp.data()[p]) || !std::isfinite(Mm.data()[p]))
            throw std::runtime_error("OrbitalHessian::direct_rpa: nonfinite response");
    }

    // Positive-definiteness guard preserved from the rpa.cpp / g0w0.cpp
    // file-local sym_power copies: they THREW when λ_min(A−B) ≤ kAmBFloor,
    // whereas linalg::sym_power CLAMPS at the floor. Keep the throw here so
    // behavior is unchanged; the (A−B)^{±1/2} math then defers to sym_power
    // (bit-identical on a healthy, PD reference).
    {
        auto [s, U] = xt::linalg::eigh(Mm);
        (void)U;
        if (!std::isfinite(s(0)) || s(0) <= kAmBFloor)
        {
            throw std::runtime_error("OrbitalHessian::direct_rpa: (A - B) is not positive definite "
                                     "(lowest eigenvalue = " +
                                     std::to_string(s(0)) + " Ha) — dRPA reduction undefined (no fallback)");
        }
    }
    const RealMatrix T = linalg::sym_power(Mm, 0.5, kAmBFloor, "OrbitalHessian::direct_rpa");
    const RealMatrix Ti = linalg::sym_power(Mm, -0.5, kAmBFloor, "OrbitalHessian::direct_rpa");

    RealMatrix M = xt::linalg::dot(T, RealMatrix(xt::linalg::dot(Mp, T)));
    for (std::size_t r = 0; r < n; ++r)
    {
        for (std::size_t c = r + 1; c < n; ++c)
        {
            const double v = 0.5 * (M(r, c) + M(c, r));
            M(r, c) = v;
            M(c, r) = v;
        }
    }
    auto [w2, Z] = xt::linalg::eigh(M);

    DirectRpaResult out;
    out.tr_A = tr_A;
    out.omega = xt::zeros<double>({n});
    out.X = xt::zeros<double>({n, n});
    out.Y = xt::zeros<double>({n, n});
    long double sum_om = 0.0L;
    for (std::size_t s = 0; s < n; ++s)
    {
        if (w2(s) < -kOmega2Tol)
        {
            throw std::runtime_error("OrbitalHessian::direct_rpa: dRPA omega^2 = " + std::to_string(w2(s)) +
                                     " Ha^2 (root " + std::to_string(s) +
                                     ") is negative — imaginary excitation (no fallback)");
        }
        if (!std::isfinite(w2(s)) || w2(s) <= kOmega2Tol)
        {
            throw std::runtime_error("OrbitalHessian::direct_rpa: dRPA omega^2 = " + std::to_string(w2(s)) +
                                     " Ha^2 (root " + std::to_string(s) +
                                     ") is nonfinite or numerically zero (no fallback)");
        }
        const double w = std::sqrt(w2(s));
        out.omega(s) = w;
        sum_om += w;
        // (X+Y) = ω^{-1/2} T z, (X−Y) = ω^{1/2} T^{-1} z (g0w0.cpp math).
        for (std::size_t r = 0; r < n; ++r)
        {
            double xpy = 0.0;
            double xmy = 0.0;
            for (std::size_t c = 0; c < n; ++c)
            {
                xpy += T(r, c) * Z(c, s);
                xmy += Ti(r, c) * Z(c, s);
            }
            xpy /= std::sqrt(w);
            xmy *= std::sqrt(w);
            out.X(s, r) = 0.5 * (xpy + xmy);
            out.Y(s, r) = 0.5 * (xpy - xmy);
        }
    }
    // Furche plasmon formula (closed-shell spin-adapted singlet dRPA).
    out.e_c = 0.5 * (static_cast<double>(sum_om) - tr_A);
    return out;
}

} // namespace ATV::cpu::scf::internal
