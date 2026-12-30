/// @file cpu/scf/adc.cpp
/// @brief ADC(2) / ADC(2)-x excitation energies on closed-shell RHF.
///
/// The intermediates are those of ADC(2) and ADC(2)-x; the amplitudes
/// first-order doubles t2: t_ij^ab = (ia|bj) / (ε_i + ε_j − ε_a − ε_b).
/// Non-symmetric Davidson on the singles+doubles ISR matrix.
///
/// Strict ADC(2): zeroth-order doubles diagonal only.
/// ADC(2)-x: adds first-order doubles–doubles (vvvv + ovvo/oovv + oooo).
///
/// References: Schirmer, Phys. Rev. A 26, 2395 (1982); Trofimov & Schirmer, J.
/// Phys. B 28, 2299 (1995); doi:10.1063/5.0135290.

#include "atomiverse/cpu/scf/adc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/adc3_davidson.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/ea_adc.h"
#include "atomiverse/cpu/scf/internal/ea_adc3.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/ip_adc.h"
#include "atomiverse/cpu/scf/internal/ip_adc2x.h"
#include "atomiverse/cpu/scf/internal/ip_adc_density.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{
double internal::adc_cache_error(const internal::IntegralView& ints, const SlaterDeterminant& det,
                                 const internal::ExactJK*& cache, std::optional<internal::ExactJK>& refined)
{
    using Spin = SlaterDeterminant::Spin;
    using Matrix = xt::xtensor<double, 2>;
    // Refine screened quartets once. If the Cartesian Frobenius bound
    // amplified by four MO transforms is significant, use exact ERIs.
    double error = 0;
    if (cache)
    {
        auto bound = cache->coulomb_cache_frobenius_bound();
        if (bound && *bound > 1e-20)
        {
            refined.emplace(ints, *cache, 1e-26);
            cache = &*refined;
            bound = cache->coulomb_cache_frobenius_bound();
        }
        if (bound && *bound > 0)
        {
            double norm = 0;
            for (Spin spin : {Spin::alpha, Spin::beta})
            {
                Matrix coeff = det.coefficients(spin);
                if (ints.spherical())
                    coeff = xt::linalg::dot(ints.c2s, coeff);
                norm = std::max(norm, coefficient_norm_squared(coeff));
            }
            error = *bound * norm * norm;
        }
        if (!bound || !(error <= 1e-16))
        {
            cache = nullptr;
            error = 0;
        }
    }
    return error;
}

namespace
{

inline int idx_ia(int i, int a, int nvir) { return i * nvir + a; }

inline int idx_ijab(int i, int j, int a, int b, int nocc, int nvir) { return ((i * nocc + j) * nvir + a) * nvir + b; }

/// First-order MP2 doubles t_ij^ab = (ia|bj) / (ε_i+ε_j−ε_a−ε_b).
/// Chemist ovvo block (ia|bj); returns [nocc,nocc,nvir,nvir].
xt::xtensor<double, 4> mp2_t2_(const xt::xtensor<double, 4>& ovvo, const RealVector& eps)
{
    const int nocc = static_cast<int>(ovvo.shape(0));
    const int nvir = static_cast<int>(ovvo.shape(1));
    auto t2 = xt::xtensor<double, 4>::from_shape({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nocc),
                                                  static_cast<std::size_t>(nvir), static_cast<std::size_t>(nvir)});
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            for (int a = 0; a < nvir; ++a)
            {
                for (int b = 0; b < nvir; ++b)
                {
                    const double denom = eps(static_cast<std::size_t>(i)) + eps(static_cast<std::size_t>(j)) -
                                         eps(nocc + a) - eps(nocc + b);
                    if (std::abs(denom) < 1e-12)
                    {
                        throw std::runtime_error("ADC::adc2: near-zero MP2 doubles denominator "
                                                 "(degenerate or non-aufbau reference)");
                    }
                    t2(i, j, a, b) = ovvo(i, a, b, j) / denom;
                }
            }
        }
    }
    return t2;
}

using internal::MoBlocks;

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
MoBlocks mo_blocks_(const xt::xtensor<double, 4>& eri_mo, int nocc, int nvir, bool extended)
{
    MoBlocks blk;
    blk.oovv = xt::zeros<double>({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nocc),
                                  static_cast<std::size_t>(nvir), static_cast<std::size_t>(nvir)});
    blk.ovvo = xt::zeros<double>({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nvir),
                                  static_cast<std::size_t>(nvir), static_cast<std::size_t>(nocc)});
    blk.ovoo = xt::zeros<double>({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nvir),
                                  static_cast<std::size_t>(nocc), static_cast<std::size_t>(nocc)});
    blk.ovvv = xt::zeros<double>({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nvir),
                                  static_cast<std::size_t>(nvir), static_cast<std::size_t>(nvir)});
    blk.oooo = xt::zeros<double>({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nocc),
                                  static_cast<std::size_t>(nocc), static_cast<std::size_t>(nocc)});
    blk.vvvv = xt::zeros<double>({static_cast<std::size_t>(nvir), static_cast<std::size_t>(nvir),
                                  static_cast<std::size_t>(nvir), static_cast<std::size_t>(nvir)});
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            for (int k = 0; k < nocc; ++k)
            {
                for (int l = 0; l < nocc; ++l)
                {
                    blk.oooo(i, k, j, l) = eri_mo(static_cast<std::size_t>(i), static_cast<std::size_t>(j),
                                                  static_cast<std::size_t>(k), static_cast<std::size_t>(l));
                }
            }
            for (int a = 0; a < nvir; ++a)
            {
                for (int bb = 0; bb < nvir; ++bb)
                {
                    blk.oovv(i, j, a, bb) =
                        eri_mo(static_cast<std::size_t>(i), static_cast<std::size_t>(j), nocc + a, nocc + bb);
                    blk.ovvo(i, a, bb, j) = eri_mo(i, nocc + a, nocc + bb, static_cast<std::size_t>(j));
                }
            }
            for (int a = 0; a < nvir; ++a)
            {
                for (int k = 0; k < nocc; ++k)
                {
                    blk.ovoo(i, a, j, k) =
                        eri_mo(i, nocc + a, static_cast<std::size_t>(j), static_cast<std::size_t>(k));
                }
            }
        }
        for (int a = 0; a < nvir; ++a)
        {
            for (int bb = 0; bb < nvir; ++bb)
            {
                for (int c = 0; c < nvir; ++c)
                {
                    blk.ovvv(i, a, bb, c) = eri_mo(i, nocc + a, nocc + bb, nocc + c);
                }
            }
        }
    }
    for (int a = 0; a < nvir; ++a)
    {
        for (int b = 0; b < nvir; ++b)
        {
            for (int c = 0; c < nvir; ++c)
            {
                for (int d = 0; d < nvir; ++d)
                {
                    blk.vvvv(a, c, b, d) = eri_mo(nocc + a, nocc + b, nocc + c, nocc + d);
                }
            }
        }
    }
    if (extended)
    {
        const auto ns = static_cast<std::size_t>(nocc) * nvir;
        blk.direct.resize({ns, ns});
        blk.exchange.resize({ns, ns});
        for (int J = 0; J < nocc; ++J)
        {
            for (int D = 0; D < nvir; ++D)
            {
                for (int i = 0; i < nocc; ++i)
                {
                    for (int a = 0; a < nvir; ++a)
                    {
                        const int row = idx_ia(J, D, nvir);
                        const int col = idx_ia(i, a, nvir);
                        blk.direct(row, col) = blk.ovvo(J, D, a, i);
                        blk.exchange(row, col) = blk.oovv(i, J, D, a);
                    }
                }
            }
        }
    }
    return blk;
}

/// Second-order singles–singles intermediate M_ss [n_s × n_s] through second
/// order. Layout index = i*nvir + a.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
xt::xtensor<double, 2> compute_mss_(const MoBlocks& bl, const xt::xtensor<double, 4>& t2, const RealVector& eps,
                                    int nocc, int nvir)
{
    const int ns = nocc * nvir;
    // Work in M[I,D,L,A] then flatten.
    xt::xtensor<double, 4> M = xt::zeros<double>({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nvir),
                                                  static_cast<std::size_t>(nocc), static_cast<std::size_t>(nvir)});
    const auto& t = t2;
    const auto& oovv = bl.oovv; // v_ccee
    const auto& ovvo = bl.ovvo; // v_cece / v_ceec

    // 000: orbital-energy diagonal
    for (int i = 0; i < nocc; ++i)
    {
        for (int a = 0; a < nvir; ++a)
            M(i, a, i, a) = eps(nocc + a) - eps(i);
    }

    // 010: zeroth-order two-electron
    // M -= einsum('ILAD->IDLA', oovv)  => M[I,D,L,A] -= (IL|AD)
    // M += 2 * einsum('LADI->IDLA', ovvo) => M[I,D,L,A] += 2*(LA|DI)
    for (int I = 0; I < nocc; ++I)
    {
        for (int D = 0; D < nvir; ++D)
        {
            for (int L = 0; L < nocc; ++L)
            {
                for (int A = 0; A < nvir; ++A)
                {
                    M(I, D, L, A) -= oovv(I, L, A, D);       // ILAD → IDLA
                    M(I, D, L, A) += 2.0 * ovvo(L, A, D, I); // LADI
                }
            }
        }
    }

    // Collect the non-diagonal get_imds terms by (ID,ia). The coefficients
    // of (t, exchanged t) × (v, exchanged v) are (2,-1,-1,1/2), so the
    // contribution is P + Pᵀ with P = (2t - t_ex)(v - v_ex/2)ᵀ.
    const auto size = static_cast<std::size_t>(ns);
    xt::xtensor<double, 2> product({size, size});
    {
        xt::xtensor<double, 2> amplitudes({size, size});
        xt::xtensor<double, 2> integrals({size, size});
        for (int I = 0; I < nocc; ++I)
        {
            for (int D = 0; D < nvir; ++D)
            {
                for (int i = 0; i < nocc; ++i)
                {
                    for (int a = 0; a < nvir; ++a)
                    {
                        const int row = idx_ia(I, D, nvir);
                        const int col = idx_ia(i, a, nvir);
                        amplitudes(row, col) = 2.0 * t(I, i, D, a) - t(i, I, D, a);
                        integrals(row, col) = ovvo(I, D, a, i) - 0.5 * ovvo(i, D, a, I);
                    }
                }
            }
        }
        // Column-major BLAS sees the transpose of each packed array.
        linalg::internal::gemm('T', 'N', ns, ns, ns, 1.0, integrals.data(), ns, amplitudes.data(), ns, 0.0,
                               product.data(), ns);
    }

    // Diagonal blocks: M[:,a,:,a] += tmp_IL ; M[i,:,i,:] += tmp_DA
    // tmp_IL from t2 × ovvo contractions over ab / i
    xt::xtensor<double, 2> tmp_IL = xt::zeros<double>({static_cast<std::size_t>(nocc), static_cast<std::size_t>(nocc)});
    xt::xtensor<double, 2> tmp_DA = xt::zeros<double>({static_cast<std::size_t>(nvir), static_cast<std::size_t>(nvir)});
    for (int I = 0; I < nocc; ++I)
    {
        for (int L = 0; L < nocc; ++L)
        {
            double s = 0.0;
            for (int i = 0; i < nocc; ++i)
            {
                for (int a = 0; a < nvir; ++a)
                {
                    for (int b = 0; b < nvir; ++b)
                    {
                        // -2 * t[I,i,a,b] * ovvo[L,a,b,i]  (Iiab, Labi)
                        s -= 2.0 * t(I, i, a, b) * ovvo(L, a, b, i);
                        // +   t[I,i,a,b] * ovvo[L,b,a,i]  (Iiab, Lbai)
                        s += t(I, i, a, b) * ovvo(L, b, a, i);
                        // -2 * t[L,i,a,b] * ovvo[I,a,b,i]
                        s -= 2.0 * t(L, i, a, b) * ovvo(I, a, b, i);
                        // +   t[L,i,a,b] * ovvo[I,b,a,i]
                        s += t(L, i, a, b) * ovvo(I, b, a, i);
                        // + ovvo[I,a,b,i] * t[L,i,a,b]  (Iabi, Liab)
                        s += ovvo(I, a, b, i) * t(L, i, a, b);
                        // -0.5 * ovvo[I,a,b,i] * t[L,i,b,a]
                        s -= 0.5 * ovvo(I, a, b, i) * t(L, i, b, a);
                        // + t[I,i,a,b] * ovvo[L,a,b,i]
                        s += t(I, i, a, b) * ovvo(L, a, b, i);
                        // -0.5 * t[I,i,a,b] * ovvo[L,b,a,i]
                        s -= 0.5 * t(I, i, a, b) * ovvo(L, b, a, i);
                    }
                }
            }
            tmp_IL(I, L) = s;
        }
    }
    for (int D = 0; D < nvir; ++D)
    {
        for (int A = 0; A < nvir; ++A)
        {
            double s = 0.0;
            for (int i = 0; i < nocc; ++i)
            {
                for (int j = 0; j < nocc; ++j)
                {
                    for (int a = 0; a < nvir; ++a)
                    {
                        // -2 * t[i,j,A,a] * ovvo[i,D,a,j]  (ijAa, iDaj)
                        s -= 2.0 * t(i, j, A, a) * ovvo(i, D, a, j);
                        // +   t[i,j,A,a] * ovvo[j,D,a,i]
                        s += t(i, j, A, a) * ovvo(j, D, a, i);
                        // -2 * t[i,j,D,a] * ovvo[i,A,a,j]
                        s -= 2.0 * t(i, j, D, a) * ovvo(i, A, a, j);
                        // +   t[i,j,D,a] * ovvo[j,A,a,i]
                        s += t(i, j, D, a) * ovvo(j, A, a, i);
                        // + ovvo[i,A,a,j] * t[i,j,D,a]
                        s += ovvo(i, A, a, j) * t(i, j, D, a);
                        // -0.5 * ovvo[i,A,a,j] * t[j,i,D,a]
                        s -= 0.5 * ovvo(i, A, a, j) * t(j, i, D, a);
                        // + t[i,j,A,a] * ovvo[i,D,a,j]
                        s += t(i, j, A, a) * ovvo(i, D, a, j);
                        // -0.5 * t[i,j,A,a] * ovvo[j,D,a,i]
                        s -= 0.5 * t(i, j, A, a) * ovvo(j, D, a, i);
                    }
                }
            }
            tmp_DA(D, A) = s;
        }
    }
    for (int a = 0; a < nvir; ++a)
    {
        for (int I = 0; I < nocc; ++I)
        {
            for (int L = 0; L < nocc; ++L)
                M(I, a, L, a) += tmp_IL(I, L);
        }
    }
    for (int i = 0; i < nocc; ++i)
    {
        for (int D = 0; D < nvir; ++D)
        {
            for (int A = 0; A < nvir; ++A)
                M(i, D, i, A) += tmp_DA(D, A);
        }
    }

    // Flatten M[I,D,L,A] → row (I*nvir+D), col (L*nvir+A)
    xt::xtensor<double, 2> Mss({size, size});
    for (int p = 0; p < ns; ++p)
    {
        for (int q = 0; q < ns; ++q)
            Mss(p, q) = M.data()[p * size + q] + (product(p, q) + product(q, p));
    }
    return Mss;
}

/// ADC matvec: s = M r on singles+doubles.
/// @param extended true → ADC(2)-x first-order doubles–doubles; false → strict
///        ADC(2) doubles diagonal only.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
void matvec_(const xt::xtensor<double, 2>& Mss, const MoBlocks& bl, const RealVector& eps, int nocc, int nvir,
             bool extended, const std::vector<double>& r, std::vector<double>& s, std::vector<double>& scratch)
{
    const int ns = nocc * nvir;
    const int nd = nocc * nocc * nvir * nvir;
    const int dim = ns + nd;
    s.assign(static_cast<std::size_t>(dim), 0.0);

    // s1 = Mss @ r1
    for (int p = 0; p < ns; ++p)
    {
        double v = 0.0;
        for (int q = 0; q < ns; ++q)
            v += Mss(p, q) * r[static_cast<std::size_t>(q)];
        s[static_cast<std::size_t>(p)] = v;
    }

    // s2 = D_ijab * r2  and coupling
    // Y[I,a] = r1
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            for (int a = 0; a < nvir; ++a)
            {
                for (int b = 0; b < nvir; ++b)
                {
                    const int p = idx_ijab(i, j, a, b, nocc, nvir);
                    const double D = eps(nocc + a) + eps(nocc + b) - eps(static_cast<std::size_t>(i)) -
                                     eps(static_cast<std::size_t>(j));
                    s[ns + p] = D * r[ns + p];
                }
            }
        }
    }

    using linalg::internal::gemm;
    const int oo = nocc * nocc;
    const int vv = nvir * nvir;
    const double* y = r.data() + ns;
    double* sigma = s.data() + ns;
    double* P = scratch.data();

    // For each JD, P[JD,IC] = (r1 ovvv[JD] - ovoo[JD] r1)[I,C].
    // Row-major blocks appear transposed to BLAS.
    for (int jd = 0; jd < ns; ++jd)
    {
        gemm('N', 'N', nvir, nocc, nvir, 1., bl.ovvv.data() + static_cast<std::ptrdiff_t>(jd) * vv, nvir, r.data(),
             nvir, 0., P + static_cast<std::ptrdiff_t>(jd) * ns, nvir);
        gemm('N', 'N', nvir, nocc, nocc, -1., r.data(), nvir, bl.ovoo.data() + static_cast<std::ptrdiff_t>(jd) * oo,
             nocc, 1., P + static_cast<std::ptrdiff_t>(jd) * ns, nvir);
    }
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            for (int a = 0; a < nvir; ++a)
            {
                for (int b = 0; b < nvir; ++b)
                {
                    const int ia = idx_ia(i, a, nvir);
                    const int jb = idx_ia(j, b, nvir);
                    sigma[idx_ijab(i, j, a, b, nocc, nvir)] += P[ia * ns + jb] + P[jb * ns + ia];
                }
            }
        }
    }

    // Back coupling to singles. Exchange the virtual indices of y in
    // the direct term using (ia|Db) = (ia|bD), then contract over iab.
    for (int ij = 0; ij < oo; ++ij)
    {
        for (int a = 0; a < nvir; ++a)
        {
            for (int b = 0; b < nvir; ++b)
            {
                const int k = ij * vv + a * nvir + b;
                P[k] = 2. * y[ij * vv + b * nvir + a] - y[k];
            }
        }
    }
    gemm('N', 'N', nvir, nocc, ns * nvir, 1., bl.ovvv.data(), nvir, P, ns * nvir, 1., s.data(), nvir);

    // P[iaj,D] = y[ij,Da] - 2 y[ji,Da]. Contract Pᵀ ovoo over iaj.
    for (int i = 0; i < nocc; ++i)
    {
        for (int a = 0; a < nvir; ++a)
        {
            for (int j = 0; j < nocc; ++j)
            {
                for (int D = 0; D < nvir; ++D)
                {
                    P[(idx_ia(i, a, nvir) * nocc + j) * nvir + D] =
                        y[idx_ijab(i, j, D, a, nocc, nvir)] - 2. * y[idx_ijab(j, i, D, a, nocc, nvir)];
                }
            }
        }
    }
    gemm('N', 'T', nvir, nocc, ns * nocc, 1., P, nvir, bl.ovoo.data(), nocc, 1., s.data(), nvir);

    if (!extended)
        return;

    // ADC(2)-x doubles ladders Y * vvvv + oooo * Y.
    gemm('N', 'N', vv, oo, vv, 1., bl.vvvv.data(), vv, y, vv, 1., sigma, vv);
    gemm('N', 'N', vv, oo, oo, 1., y, vv, bl.oooo.data(), oo, 1., sigma, vv);

    // P[IC,ia] = Y[Ii,Ca], Q[IC,ia] = Y[Ii,aC]. Form the mixed terms
    // once and scatter both permutations without assuming Y is symmetric.
    double* Q = P + nd;
    double* T = Q + nd;
    double* Z = T + nd;
    for (int I = 0; I < nocc; ++I)
    {
        for (int C = 0; C < nvir; ++C)
        {
            for (int i = 0; i < nocc; ++i)
            {
                for (int a = 0; a < nvir; ++a)
                {
                    const int k = idx_ia(I, C, nvir) * ns + idx_ia(i, a, nvir);
                    P[k] = y[idx_ijab(I, i, C, a, nocc, nvir)];
                    Q[k] = y[idx_ijab(I, i, a, C, nocc, nvir)];
                }
            }
        }
    }

    // T = (2P-Q) direct^T - P exchange^T, Z = Q exchange^T.
    const auto* exchange = bl.exchange.data();
    gemm('T', 'N', ns, ns, ns, 1., exchange, ns, Q, ns, 0., Z, ns);
    gemm('T', 'N', ns, ns, ns, -1., exchange, ns, P, ns, 0., T, ns);
    for (int k = 0; k < nd; ++k)
        Q[k] = 2. * P[k] - Q[k];
    gemm('T', 'N', ns, ns, ns, 1., bl.direct.data(), ns, Q, ns, 1., T, ns);

    for (int I = 0; I < nocc; ++I)
    {
        for (int J = 0; J < nocc; ++J)
        {
            for (int C = 0; C < nvir; ++C)
            {
                for (int D = 0; D < nvir; ++D)
                {
                    const int ic = idx_ia(I, C, nvir);
                    const int jd = idx_ia(J, D, nvir);
                    const int id = idx_ia(I, D, nvir);
                    const int jc = idx_ia(J, C, nvir);
                    sigma[idx_ijab(I, J, C, D, nocc, nvir)] +=
                        T[ic * ns + jd] + T[jd * ns + ic] - Z[id * ns + jc] - Z[jc * ns + id];
                }
            }
        }
    }
}

/// Dense non-symmetric eigenproblem via the shared `linalg::eig_nonsymmetric`.
/// Returns real eigenvalues sorted ascending (complex discarded if |Im|>tol).
std::vector<double> dgeev_real_sorted_(const xt::xtensor<double, 2>& Hrow, xt::xtensor<double, 2>* rows = nullptr)
{
    const int n = static_cast<int>(Hrow.shape(0));
    // RealMatrix is column-major, so A(i,j) = Hrow(i,j) reproduces the old
    // hand-rolled column-major buffer bit-for-bit under dgeev.
    linalg::RealMatrix A = xt::zeros<double>({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            A(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) = Hrow(i, j);
    }
    linalg::RealVector wr;
    linalg::RealVector wi;
    linalg::RealMatrix vr;
    linalg::eig_nonsymmetric(A, wr, wi, rows ? &vr : nullptr, "ADC::adc2");
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < wr.size(); ++i)
    {
        if (std::abs(wi(i)) <= 1e-8 && ATV::scf::internal::IpAdcSpace::eligible_root(wr(i)))
            order.push_back(i);
    }
    std::ranges::sort(order, {}, [&](std::size_t i) { return wr(i); });
    std::vector<double> real_eigs;
    real_eigs.reserve(order.size());
    for (const auto i : order)
    {
        if (rows && real_eigs.size() < rows->shape(0))
            std::copy_n(vr.data() + i * n, n, rows->data() + real_eigs.size() * n);
        real_eigs.push_back(wr(i));
    }
    return real_eigs;
}

/// Lowest real roots of the explicit matrix, for small spaces.
std::vector<double> dense_adc_roots_(const xt::xtensor<double, 2>& Mss, const MoBlocks& bl, const RealVector& eps,
                                     int nocc, int nvir, int nroots, bool extended, std::vector<double>& scratch)
{
    const int ns = nocc * nvir;
    const int dim = ns + ns * ns;
    // Singlet doubles identify (ia,jb) with (jb,ia). Expand each
    // independent amplitude into both slots and average the image
    // back into that coordinate. Singles and diagonal pairs map to
    // themselves. Independent ordered columns admit spurious roots.
    std::vector<std::pair<int, int>> basis;
    basis.reserve(ns);
    for (int p = 0; p < ns; ++p)
        basis.emplace_back(p, p);
    for (int p = 0; p < ns; ++p)
    {
        for (int q = 0; q <= p; ++q)
        {
            const int i = p / nvir;
            const int a = p % nvir;
            const int j = q / nvir;
            const int b = q % nvir;
            basis.emplace_back(ns + idx_ijab(i, j, a, b, nocc, nvir), ns + idx_ijab(j, i, b, a, nocc, nvir));
        }
    }

    xt::xtensor<double, 2> H({basis.size(), basis.size()});
    std::vector<double> e(static_cast<std::size_t>(dim), 0.0);
    std::vector<double> s;
    for (std::size_t k = 0; k < basis.size(); ++k)
    {
        const auto [p, q] = basis[k];
        e[p] = e[q] = 1.0;
        matvec_(Mss, bl, eps, nocc, nvir, extended, e, s, scratch);
        for (std::size_t i = 0; i < basis.size(); ++i)
        {
            const auto [u, v] = basis[i];
            H(i, k) = 0.5 * (s[u] + s[v]);
        }
        e[p] = e[q] = 0.0;
    }
    auto w = dgeev_real_sorted_(H);
    if (static_cast<int>(w.size()) < nroots)
    {
        throw std::runtime_error(std::string(extended ? "ADC::adc2x" : "ADC::adc2") +
                                 ": fewer real eigenvalues than n_states");
    }
    w.resize(static_cast<std::size_t>(nroots));
    return w;
}

/// Diagonal of the ADC matrix with zeroth-order doubles, for the preconditioner.
std::vector<double> adc_diagonal_(const xt::xtensor<double, 2>& Mss, const RealVector& eps, int nocc, int nvir)
{
    const int ns = nocc * nvir;
    const int dim = ns + ns * ns;
    std::vector<double> diag(static_cast<std::size_t>(dim));
    for (int p = 0; p < ns; ++p)
        diag[static_cast<std::size_t>(p)] = Mss(p, p);
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            for (int a = 0; a < nvir; ++a)
            {
                for (int b = 0; b < nvir; ++b)
                {
                    const int p = ns + idx_ijab(i, j, a, b, nocc, nvir);
                    diag[static_cast<std::size_t>(p)] = eps(nocc + a) + eps(nocc + b) -
                                                        eps(static_cast<std::size_t>(i)) -
                                                        eps(static_cast<std::size_t>(j));
                }
            }
        }
    }
    return diag;
}

/// Orthonormalize the last vector of V against the others.
/// @return False when it is linearly dependent.
bool orthonormalize_last_(std::vector<std::vector<double>>& V, std::vector<std::vector<double>>& W)
{
    const auto dim = static_cast<int>(V.back().size());
    // On restart, apply the same basis change to the cached images.
    const bool has_image = W.size() == V.size();
    auto& v = V.back();
    for (std::size_t j = 0; j + 1 < V.size(); ++j)
    {
        double dot = 0.0;
        for (int i = 0; i < dim; ++i)
            dot += V[j][static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(i)];
        for (int i = 0; i < dim; ++i)
            v[static_cast<std::size_t>(i)] -= dot * V[j][static_cast<std::size_t>(i)];
        if (has_image)
        {
            for (int i = 0; i < dim; ++i)
                W.back()[i] -= dot * W[j][i];
        }
    }
    double nrm = 0.0;
    for (double x : v)
        nrm += x * x;
    nrm = std::sqrt(nrm);
    if (nrm < 1e-14)
        return false;
    for (double& x : v)
        x /= nrm;
    if (has_image)
    {
        for (double& x : W.back())
            x /= nrm;
    }
    return true;
}

/// Elements of a basis vector treated together, so that they stay hot across dot products.
constexpr int kSlice = 1024;

/// Grow A = Vᵀ W by the rows and columns after the first `retained`.
void extend_projection_(const std::vector<std::vector<double>>& V, const std::vector<std::vector<double>>& W,
                        int retained, linalg::RealMatrix& projection)
{
    const auto m = static_cast<int>(V.size());
    const auto dim = static_cast<int>(V.front().size());
    auto A = linalg::RealMatrix::from_shape({V.size(), V.size()});
    for (int i = 0; i < retained; ++i)
    {
        for (int j = 0; j < retained; ++j)
            A(i, j) = projection(i, j);
    }
    // Both borders are needed for a nonsymmetric operator.
    for (int begin = 0; begin < dim; begin += kSlice)
    {
        const int end = std::min(begin + kSlice, dim);
        for (int i = 0; i < m; ++i)
        {
            for (int j = i < retained ? retained : 0; j < m; ++j)
            {
                A(i, j) = std::inner_product(V[i].begin() + begin, V[i].begin() + end, W[j].begin() + begin,
                                             begin ? A(i, j) : 0.0);
            }
        }
    }
    projection = std::move(A);
}

/// Ritz pairs of one Davidson cycle.
struct RitzPairs_
{
    std::vector<std::vector<double>> vectors, images; ///< Complete only when asked for a restart.
    std::vector<std::vector<double>> corrections;     ///< Residuals (M − θ) x.
    std::vector<double> norms;                        ///< Squared residual norms.
};

/// Form all Ritz pairs while each slice of V and W is hot. Only restarts need
/// the full vectors after forming the residuals.
/// @param order Column of `vr` of each root.
RitzPairs_ ritz_pairs_(const std::vector<std::vector<double>>& V, const std::vector<std::vector<double>>& W,
                       const linalg::RealMatrix& vr, const std::vector<int>& order, const std::vector<double>& roots,
                       bool may_restart)
{
    const auto nroots = static_cast<int>(roots.size());
    const auto dim = static_cast<int>(V.front().size());
    const std::size_t width = may_restart ? dim : kSlice;
    RitzPairs_ out{std::vector(nroots, std::vector<double>(width)), std::vector(nroots, std::vector<double>(width)),
                   std::vector(nroots, std::vector<double>(dim)), std::vector<double>(nroots, 0.0)};
    for (int begin = 0; begin < dim; begin += kSlice)
    {
        const int count = std::min(kSlice, dim - begin);
        const int offset = may_restart ? begin : 0;
        for (std::size_t j = 0; j < V.size(); ++j)
        {
            const double* v = V[j].data() + begin;
            const double* w = W[j].data() + begin;
            for (int r = 0; r < nroots; ++r)
            {
                double* x = out.vectors[r].data() + offset;
                double* Mx = out.images[r].data() + offset;
                const double c = vr(j, order[r]);
                for (int p = 0; p < count; ++p)
                {
                    x[p] += c * v[p];
                    Mx[p] += c * w[p];
                }
            }
        }
        for (int r = 0; r < nroots; ++r)
        {
            double* x = out.vectors[r].data() + offset;
            double* Mx = out.images[r].data() + offset;
            for (int p = 0; p < count; ++p)
            {
                const double value = Mx[p] - roots[r] * x[p];
                out.corrections[r][begin + p] = value;
                out.norms[r] += value * value;
            }
            if (!may_restart)
            {
                std::fill_n(x, count, 0.0);
                std::fill_n(Mx, count, 0.0);
            }
        }
    }
    return out;
}

/// Divide a residual by the diagonal minus the root, kept away from zero.
void precondition_(std::vector<double>& residual, double theta, const std::vector<double>& diag)
{
    for (std::size_t p = 0; p < residual.size(); ++p)
    {
        double den = diag[p] - theta;
        if (std::abs(den) < 1e-8)
            den = (den >= 0.0 ? 1e-8 : -1e-8);
        residual[p] /= den;
    }
}

/// Non-symmetric Davidson for the lowest `nroots` real Ritz values.
/// Falls back to dense dgeev when dim is small (≤ kDenseCap).
std::vector<double> davidson_adc_(const xt::xtensor<double, 2>& Mss, const MoBlocks& bl, const RealVector& eps,
                                  int nocc, int nvir, int nroots, bool extended)
{
    const int ns = nocc * nvir;
    const int nd = nocc * nocc * nvir * nvir;
    const int dim = ns + nd;
    constexpr int kDenseCap = 400; // full dgeev only for tiny spaces
    const char* api = extended ? "ADC::adc2x" : "ADC::adc2";

    std::vector<double> scratch((extended ? 4 : 1) * static_cast<std::size_t>(nd));
    if (dim <= kDenseCap)
        return dense_adc_roots_(Mss, bl, eps, nocc, nvir, nroots, extended, scratch);

    // Degenerate frontier orbitals generate several competing symmetry
    // sectors. Keep two shells of transitions through each restart so
    // that the initial singles ordering can change as doubles mix in.
    constexpr double tol = 1e-8;
    int holes = 1;
    int particles = 1;
    while (holes < nocc && eps(nocc - 1) - eps(nocc - 1 - holes) <= tol)
        ++holes;
    while (particles < nvir && eps(nocc + particles) - eps(nocc) <= tol)
        ++particles;
    const int requested = nroots;
    nroots = std::min(ns, requested + 2 * holes * particles);

    // Precompute diagonal preconditioner
    const std::vector<double> diag = adc_diagonal_(Mss, eps, nocc, nvir);

    // A guess in one symmetry sector cannot generate residuals in another.
    // Seed competing low singles, leaving half the space for corrections.
    std::vector<int> order(static_cast<std::size_t>(ns));
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(
        order, [&](int a, int b) { return diag[static_cast<std::size_t>(a)] < diag[static_cast<std::size_t>(b)]; });

    const int max_space = std::min(dim, std::max(4 * nroots, 20));
    const int max_cycle = 80;
    std::vector<std::vector<double>> V; // basis
    V.reserve(static_cast<std::size_t>(max_space));
    const int guesses = std::min(ns, max_space / 2);
    for (int k = 0; k < guesses; ++k)
    {
        std::vector<double> v(static_cast<std::size_t>(dim), 0.0);
        v[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] = 1.0;
        V.push_back(std::move(v));
    }

    std::vector<std::vector<double>> W; // M V
    std::vector<double> roots(static_cast<std::size_t>(nroots), 0.0);

    linalg::RealMatrix projection;
    int retained = 0;
    for (int cycle = 0; cycle < max_cycle; ++cycle)
    {
        // Compute missing W = M V
        while (W.size() < V.size())
        {
            std::vector<double> s;
            matvec_(Mss, bl, eps, nocc, nvir, extended, V[W.size()], s, scratch);
            W.push_back(std::move(s));
        }
        const int m = static_cast<int>(V.size());
        extend_projection_(V, W, retained, projection);
        retained = m;
        linalg::RealVector wr;
        linalg::RealVector wi;
        linalg::RealMatrix vr;
        linalg::eig_nonsymmetric(projection, wr, wi, &vr, api);

        // Sort real Ritz pairs
        std::vector<int> idx;
        for (int k = 0; k < m; ++k)
        {
            if (std::abs(wi[static_cast<std::size_t>(k)]) < 1e-8)
                idx.push_back(k);
        }
        std::ranges::sort(
            idx, [&](int a, int b) { return wr[static_cast<std::size_t>(a)] < wr[static_cast<std::size_t>(b)]; });
        if (static_cast<int>(idx.size()) < nroots)
            throw std::runtime_error(std::string(api) + ": Davidson found too few real Ritz values");

        // If repeated restarts stall a cluster of roots, retain a longer
        // correction history in the second half of the iteration budget.
        const int limit = cycle < max_cycle / 2 ? max_space : 3 * max_space;
        const bool may_restart = m + nroots > limit;
        for (int r = 0; r < nroots; ++r)
            roots[r] = wr(idx[r]);
        RitzPairs_ pairs = ritz_pairs_(V, W, vr, idx, roots, may_restart);
        std::vector<std::vector<double>> residuals;
        for (int r = 0; r < nroots; ++r)
        {
            // Neighbours refine the search until all requested pairs converge.
            if (r == requested && residuals.empty())
                break;
            const double theta = roots[r];
            auto& res = pairs.corrections[r];
            const double rn = std::sqrt(pairs.norms[r]);
            if (rn <= tol)
                continue;
            precondition_(res, theta, diag);
            residuals.push_back(std::move(res));
        }
        if (residuals.empty())
        {
            roots.resize(static_cast<std::size_t>(requested));
            return roots;
        }

        // Right eigenvectors of a nonsymmetric projection need not be
        // orthogonal. Vᵀ M V assumes an orthonormal basis at every cycle.
        // Converged roots need no correction slots. Use the available
        // space for the remaining residuals before discarding history.
        if (m + static_cast<int>(residuals.size()) > limit)
        {
            V.clear();
            W.clear();
            retained = 0; // Ritz rotation changes both V and W.
            for (int r = 0; r < nroots; ++r)
            {
                V.push_back(std::move(pairs.vectors[r]));
                W.push_back(std::move(pairs.images[r]));
                if (!orthonormalize_last_(V, W))
                    throw std::runtime_error(std::string(api) + ": dependent Ritz vectors");
            }
        }

        for (auto& residual : residuals)
        {
            V.push_back(std::move(residual));
            if (!orthonormalize_last_(V, W))
                V.pop_back();
        }
    }
    throw std::runtime_error(std::string(api) + ": Davidson did not converge within max_cycle");
}

double mp2_corr_ha_(const xt::xtensor<double, 4>& t2, const xt::xtensor<double, 4>& ovvo, int nocc, int nvir)
{
    // e_mp = 2 Σ t_ijab (ia|bj) − Σ t_ijab (ib|aj)
    double e = 0.0;
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            for (int a = 0; a < nvir; ++a)
            {
                for (int b = 0; b < nvir; ++b)
                {
                    const double tijab = t2(i, j, a, b);
                    e += 2.0 * tijab * ovvo(i, a, b, j);
                    e -= tijab * ovvo(i, b, a, j);
                }
            }
        }
    }
    return e;
}

} // namespace

namespace
{

ADC2Result run_adc_ee_member_(int n_states, bool extended, const internal::IntegralView& pack,
                              const SlaterDeterminant& det)
{
    const char* api = extended ? "ADC::adc2x" : "ADC::adc2";
    const xt::xtensor<double, 4> eri_ao = (pack.ERI.size() > 0) ? pack.ERI : pack.eri_working();

    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const RealVector& f = det.occupations(SlaterDeterminant::Spin::alpha);
    const RealVector& eps = det.orbital_energies(SlaterDeterminant::Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    int n_occ = 0;
    for (int p = 0; p < n_mo; ++p)
    {
        if (f(static_cast<std::size_t>(p)) > 0.0)
            ++n_occ;
    }
    const int n_vir = n_mo - n_occ;
    if (n_occ == 0 || n_vir == 0)
        throw std::invalid_argument(std::string(api) + ": no virtual orbitals (e.g. He/STO-3G — no fallback)");
    const int n_ov = n_occ * n_vir;
    if (n_states < 1 || n_states > n_ov)
    {
        throw std::invalid_argument(std::string(api) +
                                    ": n_states must be in [1, n_occ*n_virt=" + std::to_string(n_ov) + "]");
    }

    const xt::xtensor<double, 4> eri_mo = ao2mo_full(eri_ao, C, n_mo);
    const MoBlocks bl = mo_blocks_(eri_mo, n_occ, n_vir, extended);
    const xt::xtensor<double, 4> t2 = mp2_t2_(bl.ovvo, eps);
    const xt::xtensor<double, 2> Mss = compute_mss_(bl, t2, eps, n_occ, n_vir);

    const std::vector<double> omega_ha = davidson_adc_(Mss, bl, eps, n_occ, n_vir, n_states, extended);

    ADC2Result out;
    out.e_corr_mp2_ha = mp2_corr_ha_(t2, bl.ovvo, n_occ, n_vir);
    out.energy_ev.resize(static_cast<std::size_t>(n_states));
    for (int s = 0; s < n_states; ++s)
        out.energy_ev[static_cast<std::size_t>(s)] = omega_ha[static_cast<std::size_t>(s)] * units::kHartreeInEv;
    return out;
}

} // namespace

template <typename Method>
ADC<Method>::ADC(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
ADC2Result ADC<Method>::adc2(int n_states) const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("ADC::adc2: no SCF result — call calc_energy(frame) first");
    return run_adc_ee_member_(n_states, /*extended=*/false, mf.integral_view_(), mf.determinant());
}

template <typename Method>
ADC2Result ADC<Method>::adc2x(int n_states) const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("ADC::adc2x: no SCF result — call calc_energy(frame) first");
    return run_adc_ee_member_(n_states, /*extended=*/true, mf.integral_view_(), mf.determinant());
}

namespace
{
/// Second-order occupied–occupied intermediate M_ij [core × core]. No ADC(3)
/// terms.
xt::xtensor<double, 2> compute_mij_ip_(const xt::xtensor<double, 4>& t2, const xt::xtensor<double, 4>& ovvo,
                                       const RealVector& eps, int nocc, int nvir, int core)
{
    xt::xtensor<double, 2> M = xt::zeros<double>({static_cast<std::size_t>(core), static_cast<std::size_t>(core)});
    // Zeroth order: M_ij = δ_ij ε_j
    for (int i = 0; i < core; ++i)
        M(i, i) = eps(static_cast<std::size_t>(i));

    // For each d, flatten (l,e) into one contraction index. IpAdcSpace
    // bounds nocc*nvir by the number of retained doubles, even for CVS.
    // Keep the two exchange permutations distinct so that the skew check
    // in ip_adc_roots still sees any asymmetry in the input integrals.
    const int width = nocc * nvir;
    const std::array panel{static_cast<std::size_t>(core), static_cast<std::size_t>(width)};
    auto direct = xt::xtensor<double, 2>::from_shape(panel);
    auto exchange = xt::xtensor<double, 2>::from_shape(panel);
    auto v = xt::xtensor<double, 2>::from_shape(panel);
    auto w = xt::xtensor<double, 2>::from_shape(panel);
    auto z = xt::xtensor<double, 2>::from_shape(panel);
    xt::xtensor<double, 2> shared = xt::zeros<double>({core, core});
    for (int d = 0; d < nvir; ++d)
    {
        for (int i = 0; i < core; ++i)
        {
            for (int l = 0; l < nocc; ++l)
            {
                for (int e = 0; e < nvir; ++e)
                {
                    const int k = l * nvir + e;
                    const double t = t2(i, l, d, e);
                    exchange(i, k) = 0.25 * (t2(l, i, d, e) - t);
                    direct(i, k) = 0.5 * t - exchange(i, k);
                    v(i, k) = ovvo(i, d, e, l);
                    w(i, k) = ovvo(i, e, d, l);
                    z(i, k) = ovvo(l, d, e, i);
                }
            }
        }
        // BLAS sees row-major buffers transposed. The direct term occurs
        // in both orientations, the exchange terms as E W^T and Z E^T.
        using linalg::internal::gemm;
        gemm('T', 'N', core, core, width, 1, v.data(), width, direct.data(), width, 1, shared.data(), core);
        gemm('T', 'N', core, core, width, 1, w.data(), width, exchange.data(), width, 1, M.data(), core);
        gemm('T', 'N', core, core, width, 1, exchange.data(), width, z.data(), width, 1, M.data(), core);
    }
    for (int i = 0; i < core; ++i)
    {
        for (int j = 0; j < core; ++j)
            M(i, j) += shared(i, j) + shared(j, i);
    }
    return M;
}
} // namespace

// Assemble the nonzero blocks directly instead of applying sigma to d unit
// vectors. The operator is -(M, B^T (2I-P); B, D).
xt::xtensor<double, 2> internal::ip_adc_matrix(ATV::scf::internal::IpAdcSpace space, const xt::xtensor<double, 2>& mij,
                                               const xt::xtensor<double, 4>& ovoo, const RealVector& eps)
{
    const auto dim = static_cast<std::size_t>(space.dimension());
    if (dim > std::vector<double>().max_size() / dim)
        throw std::overflow_error("IP-ADC matrix is too large");
    xt::xtensor<double, 2> h = xt::zeros<double>({dim, dim});
    for (int i = 0; i < space.core(); ++i)
    {
        for (int j = 0; j < space.core(); ++j)
            h(i, j) = -mij(i, j);
    }
    for (int row = space.core(); row < space.dimension(); ++row)
    {
        const auto [a, j, k] = space.unpack(row);
        h(row, row) = eps(space.occupied() + a) - eps(j) - eps(k);
        for (int i = 0; i < space.core(); ++i)
        {
            const double b = ovoo(j, a, k, i);
            h(row, i) = -b;
            h(i, row) = ovoo(k, a, j, i) - 2 * b;
        }
    }
    return h;
}

namespace
{
// ERI pair symmetry gives (pq|ai) = (ia|pq). Both charged channels
// need three blocks sharing this half transform. An eigenvalue error
// bound alone cannot certify state densities or transition strengths.
xt::xtensor<double, 4> charged_integrals(const internal::IntegralView& pack, const internal::ExactJK* cache,
                                         const RealMatrix& C, int n_occ, int n_mo)
{
    const xt::xtensor<double, 2> co = xt::view(C, xt::all(), xt::range(0, n_occ));
    const xt::xtensor<double, 2> cv = xt::view(C, xt::all(), xt::range(n_occ, n_mo));
    if (!pack.ERI.size() && cache)
    {
        // Complete the packed pair triangle before transforming (pq|ai).
        // Reuse the reference quartets and recover every omitted one without
        // materializing the eight permutations in a dense AO tensor.
        if (const auto bound = cache->coulomb_cache_frobenius_bound())
        {
            if (*bound == 0.)
                return ao2mo_cached_ov(*cache, C, C, cv, co);
            return ao2mo_cached_ov(internal::ExactJK(pack, *cache, 0.), C, C, cv, co);
        }
    }
    return pack.ERI.size() ? internal::ao2mo_block(pack.ERI, C, C, cv, co)
                           : internal::ao2mo_block(pack.eri_working(), C, C, cv, co);
}

// Below the first pole the doubles contribution is a Gram matrix
// of (D-x)^(-1/2) S B. Accumulate one triangle in panels so the
// weighted rows need only O(c) scratch instead of another n by c copy.
void subtract_ip_gram(xt::xtensor<double, 2>& h, const xt::xtensor<double, 2>& coupling,
                      const std::vector<double>& diagonal, double x, xt::xtensor<double, 2>& scaled)
{
    const int n = static_cast<int>(coupling.shape(0));
    const int c = static_cast<int>(coupling.shape(1));
    const int panel = static_cast<int>(scaled.shape(0));
    for (int first = 0; first < n;)
    {
        const int rows = std::min(panel, n - first);
        for (int r = 0; r < rows; ++r)
        {
            const double weight = 1 / std::sqrt(diagonal[first + r] - x);
            for (int i = 0; i < c; ++i)
                scaled(r, i) = weight * coupling(first + r, i);
        }
        linalg::internal::syrk_lower('N', c, rows, -1, scaled.data(), c, 1, h.data(), c);
        first += rows;
    }
    // BLAS wrote the upper triangle of the row-major matrix.
    for (int i = 0; i < c; ++i)
    {
        for (int j = 0; j < i; ++j)
            h(i, j) = h(j, i);
    }
}

std::vector<double> ip_eigenpairs(ATV::scf::internal::IpAdcSpace space, const xt::xtensor<double, 2>& mij,
                                  const xt::xtensor<double, 4>& ovoo, const RealVector& eps, int count,
                                  internal::IpAdcVectors* vectors)
{
    const int c = space.core();
    const int o = space.occupied();
    const int d = space.dimension();
    if (vectors)
        vectors->right = xt::empty<double>({count, d});
    const auto dense = [&] {
        auto roots =
            dgeev_real_sorted_(internal::ip_adc_matrix(space, mij, ovoo, eps), vectors ? &vectors->right : nullptr);
        if (static_cast<int>(roots.size()) < count)
            throw std::runtime_error("IP-ADC returned fewer real roots than requested");
        roots.resize(count);
        return roots;
    };
    // Compare ~10 Schur evaluations per root (d*c² each) with a dense
    // eigensolve (d³). At most c eigenvalues can lie below the first pole.
    if (count > c || 10.0 * count * c * c >= static_cast<double>(d) * d)
        return dense();

    // The two contractions in M are transposes up to roundoff. Do not
    // discard a significant skew part when taking a symmetric eigenvalue.
    if (xt::amax(xt::abs(mij - xt::transpose(mij)))() > 1e-12)
        return dense();

    // Similarity by diag(I,sqrt(2I-P)) makes both couplings -S B.
    // P exchanges the holes and commutes with the doubles diagonal.
    const double minus = (1 - std::numbers::sqrt3) / 2;
    const double plus = 1 - minus;
    const int n = d - c;
    xt::xtensor<double, 2> coupling = xt::empty<double>({n, c});
    std::vector<double> diagonal(n);
    for (int r = 0; r < n; ++r)
    {
        const auto [a, j, k] = space.unpack(c + r);
        diagonal[r] = eps(o + a) - eps(j) - eps(k);
        for (int i = 0; i < c; ++i)
            coupling(r, i) = plus * ovoo(j, a, k, i) + minus * ovoo(k, a, j, i);
    }

    // Stay clear of poles. Above the guard the dense solve also captures
    // uncoupled and repeated two-hole roots, which a secular equation misses.
    const double pole = *std::ranges::min_element(diagonal);
    const double upper = pole - 1e-5 * std::max(1.0, std::abs(pole));
    if (upper <= 0)
        return dense();
    xt::xtensor<double, 2> scaled = xt::empty<double>({std::min(n, 256), c});
    const auto schur = [&](double x) {
        xt::xtensor<double, 2> h = -mij;
        subtract_ip_gram(h, coupling, diagonal, x, scaled);
        return h;
    };
    if (xt::linalg::eigvalsh(schur(0))(0) < 0 || xt::linalg::eigvalsh(schur(upper))(count - 1) >= upper)
        return dense();
    std::vector<double> roots;
    for (int k = 0; k < count; ++k)
    {
        double lo = 0;
        double hi = upper;
        double x = std::midpoint(lo, hi);
        for (int step = 0;; ++step)
        {
            const auto [values, u] = xt::linalg::eigh(schur(x));
            const double f = values(k) - x;
            if (std::abs(f) <= 1e-13 || hi - lo <= 1e-13)
            {
                roots.push_back(x);
                if (vectors)
                {
                    xt::view(vectors->right, k, xt::range(0, c)) = xt::view(u, xt::all(), k);
                }
                break;
            }
            // The ordered kth eigenvalue crosses x exactly once. Its slope
            // minus one is -1 - ||(D-x)^(-1) S B u||^2. Keep the inertia
            // bracket across crossings and finish by bisection if needed.
            if (f > 0)
            {
                lo = x;
            }
            else
            {
                hi = x;
            }
            auto z = xt::linalg::dot(coupling, xt::view(u, xt::all(), k));
            for (int r = 0; r < n; ++r)
                z(r) /= diagonal[r] - x;
            const double slope = 1 + xt::sum(xt::square(z))();
            const double next = x + f / slope;
            if (step > 80)
                throw std::runtime_error("IP-ADC secular root did not converge");
            x = step < 12 && next > lo && next < hi ? next : std::midpoint(lo, hi);
        }
    }
    if (vectors)
    {
        // Recover physical ordered-hole coordinates from B rather than S B.
        // Column k is the kth eigenvector even for a repeated Schur root.
        auto& right = vectors->right;
        for (int r = 0; r < n; ++r)
        {
            const auto [a, j, l] = space.unpack(c + r);
            const auto* b = &ovoo(j, a, l, 0);
            for (int k = 0; k < count; ++k)
            {
                right(k, c + r) = std::inner_product(b, b + c, &right(k, 0), 0.) / (diagonal[r] - roots[k]);
            }
        }
    }
    return roots;
}
} // namespace

std::vector<double> internal::ip_adc_roots(ATV::scf::internal::IpAdcSpace space, const xt::xtensor<double, 2>& mij,
                                           const xt::xtensor<double, 4>& ovoo, const RealVector& eps, int count,
                                           IpAdcVectors* vectors)
{
    const int c = space.core();
    const int o = space.occupied();
    const int d = space.dimension();
    auto roots = ip_eigenpairs(space, mij, ovoo, eps, count, vectors);
    if (vectors)
    {
        auto& right = vectors->right;
        vectors->residual_norm_ha.resize(count);
        for (int k = 0; k < count; ++k)
        {
            // Degenerate dense eigenvectors need not be metric orthogonal.
            for (int p = 0; p <= k; ++p)
            {
                if (std::abs(roots[p] - roots[k]) > 1e-11)
                    continue;
                double dot = 0;
                for (int i = 0; i < c; ++i)
                    dot += right(p, i) * right(k, i);
                for (int r = c; r < d; ++r)
                {
                    const auto [a, j, l] = space.unpack(r);
                    dot += right(p, r) * (2 * right(k, r) - right(k, space.index(a, l, j)));
                }
                if (p == k)
                {
                    if (!(dot > 0) || !std::isfinite(dot))
                        throw std::runtime_error("Invalid IP-ADC eigenvector norm");
                    xt::view(right, k, xt::all()) /= std::sqrt(dot);
                }
                else
                {
                    xt::view(right, k, xt::all()) -= dot * xt::view(right, p, xt::all());
                }
            }
            std::vector<double> singles(c);
            for (int i = 0; i < c; ++i)
            {
                singles[i] = -roots[k] * right(k, i);
                for (int j = 0; j < c; ++j)
                    singles[i] -= mij(i, j) * right(k, j);
            }
            double norm2 = 0;
            for (int r = c; r < d; ++r)
            {
                const auto [a, j, l] = space.unpack(r);
                const double w = 2 * right(k, r) - right(k, space.index(a, l, j));
                double residual = (eps(o + a) - eps(j) - eps(l) - roots[k]) * right(k, r);
                for (int i = 0; i < c; ++i)
                {
                    residual -= ovoo(j, a, l, i) * right(k, i);
                    singles[i] -= ovoo(j, a, l, i) * w;
                }
                norm2 += residual * residual;
            }
            for (double value : singles)
                norm2 += value * value;
            vectors->residual_norm_ha[k] = std::sqrt(norm2);
            if (!(vectors->residual_norm_ha[k] <= 1e-9))
                throw std::runtime_error("IP-ADC right residual exceeds 1e-9 Ha");
        }
    }
    return roots;
}

template <typename Method>
IPADC2DensityResult ADC<Method>::ip_adc2_density(int n_states) const
{
    IPADC2DensityResult result;
    result.spectrum = solve_ip(n_states, 0, internal::IpOrder::Strict, &result);
    return result;
}

template <typename Method>
IPADC2Result ADC<Method>::ip_adc2(int n_states) const
{
    return solve_ip(n_states, 0, internal::IpOrder::Strict);
}

template <typename Method>
IPADC2Result ADC<Method>::cvs_ip_adc2(int n_core, int n_states) const
{
    if (n_core < 1)
        throw std::invalid_argument("ADC::cvs_ip_adc2 requires positive n_core");
    return solve_ip(n_states, n_core, internal::IpOrder::Strict);
}

template <typename Method>
IPADC2Result ADC<Method>::cvs_ip_adc2x(int n_core, int n_states) const
{
    if (n_core < 1)
        throw std::invalid_argument("ADC::cvs_ip_adc2x requires positive n_core");
    return solve_ip(n_states, n_core, internal::IpOrder::Extended);
}

template <typename Method>
IPADC2Result ADC<Method>::solve_ip(int n_states, int n_core, internal::IpOrder order,
                                   IPADC2DensityResult* density) const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("ADC::ip_adc2: no SCF result — call calc_energy(frame) first");

    const SlaterDeterminant& det = mf.determinant();
    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const RealVector& f = det.occupations(SlaterDeterminant::Spin::alpha);
    const RealVector& eps = det.orbital_energies(SlaterDeterminant::Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    int n_occ = 0;
    for (int p = 0; p < n_mo; ++p)
    {
        if (f(static_cast<std::size_t>(p)) > 0.0)
            ++n_occ;
    }
    const int n_vir = n_mo - n_occ;
    const ATV::scf::internal::IpAdcSpace space(n_occ, n_vir, n_core ? n_core : n_occ);
    const int limit = n_core ? space.dimension() : n_occ;
    if (n_states < 1 || n_states > limit)
        throw std::invalid_argument("IP-ADC n_states must be in [1, " + std::to_string(limit) + "]");

    if (density)
    {
        if (!mf.converged())
            throw std::runtime_error("IP-ADC density requires converged RHF");
        for (int i = 0; i < n_mo; ++i)
        {
            if (f(i) != (i < n_occ ? 1. : 0.) || !std::isfinite(eps(i)))
                throw std::invalid_argument("IP-ADC density requires occupied-first integer RHF");
        }
        if (*std::min_element(eps.begin() + n_occ, eps.end()) <= *std::max_element(eps.begin(), eps.begin() + n_occ))
        {
            throw std::invalid_argument("IP-ADC density requires a positive RHF gap");
        }
        if (n_vir > std::numeric_limits<int>::max() / n_occ / n_vir)
            throw std::overflow_error("IP-ADC amplitude panel exceeds BLAS integer range");
    }
    return internal::ip_adc_spectrum(mf.integral_view_(), mf.post_hf_coulomb_cache_(), det, space, n_states, order,
                                     density);
}

IPADC2Result internal::ip_adc_spectrum(const IntegralView& pack, const ExactJK* cache, const SlaterDeterminant& det,
                                       ATV::scf::internal::IpAdcSpace space, int n_states, IpOrder order,
                                       IPADC2DensityResult* density)
{
    const bool extended = order == IpOrder::Extended;
    const int n_core = space.core();
    if (density && (extended || n_core != space.occupied()))
        throw std::invalid_argument("State densities require ordinary IP-ADC(2)");
    const auto& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const auto& eps = det.orbital_energies(SlaterDeterminant::Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_occ = space.occupied();
    const int n_vir = n_mo - n_occ;
    // Reuse the bare RHF cache only if the omitted integrals cannot move
    // either MP2 or an eigenvalue by more than 1e-8 Ha.
    using Block = xt::xtensor<double, 4>;
    Block integrals;
    Block oovv;
    Block coco;
    Block ccoo;
    const auto [ovvo, ovoo] = [&]() -> std::pair<Block, Block> {
        if (density)
        {
            integrals = charged_integrals(pack, cache, C, n_occ, n_mo);
            return {
                xt::transpose(xt::view(integrals, xt::range(n_occ, n_mo), xt::range(0, n_occ), xt::all(), xt::all()),
                              {3, 2, 0, 1}),
                xt::transpose(xt::view(integrals, xt::range(0, n_occ), xt::range(0, n_occ), xt::all(), xt::all()),
                              {3, 2, 0, 1})};
        }
        const double gap = 2 * (eps(n_occ) - eps(n_occ - 1));
        if (!pack.ERI.size() && cache && gap > 0)
        {
            if (auto ao = cache->coulomb_cache_frobenius_bound())
            {
                using Matrix = xt::xtensor<double, 2>;
                const Matrix co = xt::view(C, xt::all(), xt::range(0, n_occ));
                const Matrix cv = xt::view(C, xt::all(), xt::range(n_occ, n_mo));
                const auto norm2 = [&](Matrix x) {
                    if (pack.spherical())
                        x = xt::linalg::dot(pack.c2s, x);
                    return xt::amax(xt::linalg::eigvalsh(xt::linalg::dot(xt::transpose(x), x)))();
                };
                const double occ = norm2(co);
                const double vir = norm2(cv);
                const double delta = *ao * occ * vir;
                if (extended)
                {
                    const Matrix cc = xt::view(C, xt::all(), xt::range(0, n_core));
                    auto cached_ovvo = ao2mo_cached_ov(*cache, co, cv, cv, co);
                    const double gnorm = std::sqrt(xt::sum(xt::square(cached_ovvo))());
                    // CVS compression cannot increase the norm. Add the hole
                    // ladder, two attractions and exchange with ||S||² = 3.
                    const double error = *ao * occ * std::sqrt(3 * occ * vir) + 3 * delta * (2 * gnorm + delta) / gap +
                                         *ao * occ * occ + 5 * delta;
                    if (error <= 1e-8)
                    {
                        oovv = ao2mo_cached_ov(*cache, co, co, cv, cv);
                        coco = ao2mo_cached_ov(*cache, cc, co, cc, co);
                        ccoo = ao2mo_cached_ov(*cache, cc, cc, co, co);
                        return {std::move(cached_ovvo), ao2mo_cached_ov(*cache, co, cv, co, cc)};
                    }
                }
                else
                {
                    // Both blocks share the (ia|AO pair) half transform.
                    const auto g = ao2mo_cached_ov(*cache, co, cv, C, co);
                    const auto v = xt::view(g, xt::all(), xt::all(), xt::range(n_occ, n_mo), xt::all());
                    const double gnorm = std::sqrt(xt::sum(xt::square(v))());
                    const double error = *ao * occ * std::sqrt(3 * occ * vir) + 3 * delta * (2 * gnorm + delta) / gap;
                    if (error <= 1e-8)
                        return {v, xt::view(g, xt::all(), xt::all(), xt::range(0, n_occ), xt::all())};
                }
            }
        }
        const auto g = pack.ERI.size() ? ao2mo_full(pack.ERI, C, n_mo) : ao2mo_full(pack.eri_working(), C, n_mo);
        auto occ = xt::range(0, n_occ);
        auto vir = xt::range(n_occ, n_mo);
        if (extended)
        {
            auto core = xt::range(0, n_core);
            oovv = xt::view(g, occ, occ, vir, vir);
            coco = xt::view(g, core, occ, core, occ);
            ccoo = xt::view(g, core, core, occ, occ);
        }
        return {xt::view(g, occ, vir, vir, occ), xt::view(g, occ, vir, occ, xt::range(0, space.core()))};
    }();
    const auto t2 = mp2_t2_(ovvo, eps);
    const auto Mij = compute_mij_ip_(t2, ovvo, eps, n_occ, n_vir, space.core());
    IPADC2Result out;
    out.e_corr_mp2_ha = mp2_corr_ha_(t2, ovvo, n_occ, n_vir);
    internal::IpAdcVectors vectors;
    out.energy_ev = extended ? internal::IpAdc2x(space, Mij, eps, ovoo, ovvo, oovv, coco, ccoo).roots(n_states)
                             : internal::ip_adc_roots(space, Mij, ovoo, eps, n_states, density ? &vectors : nullptr);
    if (density)
    {
        density->mo_coeff = C;
        density->residual_norm_ha = std::move(vectors.residual_norm_ha);
        density->density_mo = internal::ip_adc_density(integrals, t2, eps, vectors.right);
    }
    for (double& energy : out.energy_ev)
        energy *= units::kHartreeInEv;
    return out;
}

template <typename Method>
EAADC2Result ADC<Method>::ea_adc2(int n_states) const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("ADC::ea_adc2: no SCF result — call calc_energy(frame) first");

    const SlaterDeterminant& det = mf.determinant();
    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const RealVector& f = det.occupations(SlaterDeterminant::Spin::alpha);
    const RealVector& eps = det.orbital_energies(SlaterDeterminant::Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    int n_occ = 0;
    for (int p = 0; p < n_mo; ++p)
    {
        if (f(static_cast<std::size_t>(p)) > 0.0)
            ++n_occ;
    }
    const int n_vir = n_mo - n_occ;
    if (n_occ == 0 || n_vir == 0)
        throw std::invalid_argument("ADC::ea_adc2: no virtual orbitals (e.g. He/STO-3G — no fallback)");
    // Full EA space: 1p singles + 2p–1h doubles
    if (n_occ > (std::numeric_limits<int>::max() - n_vir) / n_vir / n_vir)
        throw std::overflow_error("EA-ADC dimension exceeds integer range");
    const int dim = n_vir + n_occ * n_vir * n_vir;
    if (n_states < 1 || n_states > dim)
    {
        throw std::invalid_argument("ADC::ea_adc2: n_states must be in [1, n_vir+n_occ*n_vir^2=" + std::to_string(dim) +
                                    "]");
    }

    const internal::IntegralView pack = mf.integral_view_();
    const auto g = charged_integrals(pack, mf.post_hf_coulomb_cache_(), C, n_occ, n_mo);
    const xt::xtensor<double, 4> ovvo =
        xt::transpose(xt::view(g, xt::range(n_occ, n_mo), xt::range(0, n_occ), xt::all(), xt::all()), {3, 2, 0, 1});
    const auto t2 = mp2_t2_(ovvo, eps);
    auto out = internal::EaAdc(g, t2, eps).solve(n_states);
    out.e_corr_mp2_ha = mp2_corr_ha_(t2, ovvo, n_occ, n_vir);
    return out;
}

template <typename Method>
EAADC3Result ADC<Method>::ea_adc3(int n_states) const
{
    const auto& mf = *mf_;
    if (!mf.has_result() || !mf.converged() || mf.stages_stale_)
        throw std::runtime_error("EA-ADC(3) requires converged RHF. Call calc_energy(frame) first.");
    if (mf.periodic() || mf.coulomb() != Coulomb::Direct || mf.density_fitting() != RI::None)
        throw std::invalid_argument("EA-ADC(3) requires molecular RHF and direct Coulomb without density fitting");
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& det = mf.determinant();
    const auto& c = det.coefficients(spin);
    const auto& f = det.occupations(spin);
    const auto& eps = det.orbital_energies(spin);
    const auto nao = c.shape(0);
    if (!nao || c.shape(1) > nao || nao > std::numeric_limits<int>::max() / nao / nao)
        throw std::invalid_argument("Invalid EA-ADC(3) orbital dimensions");
    const int n = static_cast<int>(c.shape(1));
    const int o = det.n_electrons(spin);
    const int v = n - o;
    if (o <= 0 || v <= 0 || f.size() != c.shape(1) || eps.size() != f.size())
        throw std::invalid_argument("EA-ADC(3) requires occupied and virtual orbitals");
    if (n_states < 1 || n_states > v + o * v * v)
        throw std::invalid_argument("EA-ADC(3) root count outside [1, v + o v²]");
    for (int i = 0; i < n; ++i)
    {
        if (f(i) != (i < o ? 1. : 0.) || !std::isfinite(eps(i)))
            throw std::invalid_argument("EA-ADC(3) requires integer occupied-first orbitals");
    }
    if (!std::ranges::all_of(c, [](double x) { return std::isfinite(x); }) ||
        *std::max_element(eps.begin(), eps.begin() + o) >= *std::min_element(eps.begin() + o, eps.end()))
        throw std::invalid_argument("EA-ADC(3) requires finite orbitals and a positive gap");
    const auto pack = mf.integral_view_();
    const auto blocks = [&] {
        const auto* cache = mf.post_hf_coulomb_cache_();
        std::optional<internal::ExactJK> refined;
        internal::adc_cache_error(pack, det, cache, refined);
        if (cache)
            return mo_blocks_(ao2mo_full(*cache, c), o, v, true);
        const auto eri = pack.ERI.size() ? ao2mo_full(pack.ERI, c, n) : ao2mo_full(pack.eri_working(), c, n);
        return mo_blocks_(eri, o, v, true);
    }();
    internal::EaAdc3 matrix(blocks, mp2_t2_(blocks.ovvo, eps), eps);
    return internal::adc3_davidson<EAADC3Result>(matrix, n_states);
}

template class ADC<RHF>;

} // namespace ATV::cpu::scf
