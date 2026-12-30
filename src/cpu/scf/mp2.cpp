/// @file cpu/scf/mp2.cpp
/// @brief Implementation of ao2mo_ovov + closed-shell / UMP2 / GMP2 / RI MP2.

#include "atomiverse/cpu/scf/mp2.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/mp2_pack.h"
#include "atomiverse/cpu/scf/internal/orbital_canonicalization.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf
{

namespace
{

template <bool skip_zero_rows = false, typename LoadRow, typename StoreRow = std::nullptr_t>
void transform_pair_rows(std::size_t rows, const xt::xtensor<double, 2>& Co, const xt::xtensor<double, 2>& Cv,
                         double* out, LoadRow load_row, StoreRow store_row = nullptr)
{
    const int n = static_cast<int>(Co.shape(0));
    const int no = static_cast<int>(Co.shape(1));
    const int nv = static_cast<int>(Cv.shape(1));
    const auto stride = static_cast<std::size_t>(no) * nv;
    constexpr bool pack_output = !std::is_same_v<StoreRow, std::nullptr_t>;
    using linalg::internal::gemm;
#pragma omp parallel if (rows >= 64)
    // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
    {
        auto ao = xt::xtensor<double, 2>::from_shape({Co.shape(0), Co.shape(0)});
        auto tmp = xt::xtensor<double, 2>::from_shape({Co.shape(0), std::min(Co.shape(1), Cv.shape(1))});
        auto product = xt::xtensor<double, 1>::from_shape({pack_output ? stride : 0});
#pragma omp for schedule(static)
        for (std::size_t row = 0; row < rows; ++row)
        {
            load_row(row, ao.data());
            double* dest = pack_output ? product.data() : out + row * stride;
            if constexpr (skip_zero_rows)
            {
                static_assert(!pack_output);
                if (std::all_of(ao.begin(), ao.end(), [](double v) { return v == 0.; }))
                {
                    std::fill_n(dest, stride, 0.);
                    continue;
                }
            }
            // Form Co^T * AO * Cv in row-major order. Contract the smaller
            // MO block first to minimize both scratch and the n^2 term.
            if (no < nv)
            {
                gemm('N', 'T', n, no, n, 1., ao.data(), n, Co.data(), no, 0., tmp.data(), n);
                gemm('N', 'N', nv, no, n, 1., Cv.data(), nv, tmp.data(), n, 0., dest, nv);
            }
            else
            {
                gemm('N', 'N', nv, n, n, 1., Cv.data(), nv, ao.data(), n, 0., tmp.data(), nv);
                gemm('N', 'T', nv, no, n, 1., tmp.data(), nv, Co.data(), no, 0., dest, nv);
            }
            if constexpr (pack_output)
                store_row(row, dest);
        }
    }
}

void restore_pair_row(std::size_t n, const double* packed, double* ao)
{
    for (std::size_t a = 0; a < n; ++a)
    {
        for (std::size_t b = 0; b <= a; ++b)
            ao[a * n + b] = ao[b * n + a] = *packed++;
    }
}

using Matrix = xt::xtensor<double, 2>;
using Tensor = xt::xtensor<double, 4>;

// Transpose contiguous pair axes in L1-sized tiles, including when each
// axis represents two MO indices of a four-index tensor.
void transpose_pairs(const double* src, double* dst, std::size_t rows, std::size_t cols)
{
    constexpr std::size_t tile = 32;
#pragma omp parallel for schedule(static) if (cols >= 64)
    for (std::size_t col = 0; col < cols; col += tile)
    {
        for (std::size_t row = 0; row < rows; row += tile)
        {
            for (std::size_t i = col; i < std::min(col + tile, cols); ++i)
            {
                for (std::size_t j = row; j < std::min(row + tile, rows); ++j)
                    dst[i * rows + j] = src[j * cols + i];
            }
        }
    }
}

Matrix cached_half(const internal::ExactJK& cache, const Matrix& Co, const Matrix& Cv)
{
    const auto n = Co.shape(0);
    const auto np = n * (n + 1) / 2;
    auto pair_ov = Matrix::from_shape({np, Co.shape(1) * Cv.shape(1)});
    transform_pair_rows<true>(np, Co, Cv, pair_ov.data(),
                              [&](std::size_t pair, double* ao) { cache.unpack_coulomb_cache_row(pair, ao); });
    const auto nov = pair_ov.shape(1);
    auto half = Matrix::from_shape({nov, np});
    transpose_pairs(pair_ov.data(), half.data(), np, nov);
    return half;
}

// Contract the two leading AO indices directly. Keep a panel of occupied
// orbitals to reuse each AO slab across multiple columns of the first GEMM.
Matrix dense_half(const Tensor& eri, const Matrix& Co, const Matrix& Cv)
{
    const auto n = Co.shape(0);
    const auto no = Co.shape(1);
    const auto nv = Cv.shape(1);
    if (eri.shape() != std::array{n, n, n, n})
        throw std::invalid_argument("UMP2: inconsistent AO dimensions");
    if (n == 0 || n > std::numeric_limits<int>::max() / n / n)
        throw std::overflow_error("UMP2: AO dimensions exceed BLAS range");
    auto half = Matrix::from_shape({no * nv, n * n});
    using linalg::internal::gemm;
    const int width = static_cast<int>(n * n * n);
    const int pair = static_cast<int>(n * n);
    const int n_ao = static_cast<int>(n);
    const int n_occ = static_cast<int>(no);
    const int n_vir = static_cast<int>(nv);
    constexpr std::size_t panel = 16;
    auto slab = Matrix::from_shape({std::min(no, panel), n * n * n});
    for (std::size_t i = 0; i < no; i += panel)
    {
        const auto count = std::min(panel, no - i);
        gemm('N', 'T', width, static_cast<int>(count), n_ao, 1., eri.data(), width, Co.data() + i, n_occ, 0.,
             slab.data(), width);
#pragma omp parallel for schedule(static) if (count >= 4)
        for (std::size_t k = 0; k < count; ++k)
        {
            gemm('N', 'T', pair, n_vir, n_ao, 1., slab.data() + k * width, pair, Cv.data(), n_vir, 0.,
                 half.data() + (i + k) * nv * pair, pair);
        }
    }
    return half;
}

Tensor finish_ovov(const Matrix& half, std::size_t no, std::size_t nv, const Matrix& Co, const Matrix& Cv, bool packed)
{
    const auto n = Co.shape(0);
    auto ovov = Tensor::from_shape({no, nv, Co.shape(1), Cv.shape(1)});
    transform_pair_rows(no * nv, Co, Cv, ovov.data(), [&](std::size_t ov, double* ao) {
        const auto* row = half.data() + ov * half.shape(1);
        if (packed)
        {
            restore_pair_row(n, row, ao);
        }
        else
        {
            std::copy_n(row, n * n, ao);
        }
    });
    return ovov;
}

struct SpinBlock
{
    Matrix occ, vir;
    const xt::xtensor<double, 1>& eps;
    [[nodiscard]] bool same_spin() const { return occ.shape(1) >= 2 && vir.shape(1) >= 2; }
    [[nodiscard]] bool active() const { return (occ.size() != 0u) && (vir.size() != 0u); }
};

// Refine only once when the conservative AO norm alone exceeds the
// absolute tolerance. The transformed gap-weighted bound decides reuse.
void refine_coulomb(const internal::IntegralView& ints, const internal::ExactJK*& cache,
                    std::optional<internal::ExactJK>& refined)
{
    const double n = ints.n_ao_cart();
    if (n * n * cache->coulomb_cache_screening_bound().value_or(0.) > 1e-12)
    {
        refined.emplace(ints, *cache, 1e-16 / (n * n));
        cache = &*refined;
    }
}

struct Channel
{
    double energy = 0;
    double error = 0;
    double amplitude_error = 0;
};

double channel_gap(const RealVector& left, std::size_t no, const RealVector& right, std::size_t nj)
{
    const auto* l = left.data();
    const auto* r = right.data();
    const auto nv = left.size() - no;
    const auto nb = right.size() - nj;
    // Check both extremes before the parallel sum. Every denominator is
    // monotone in each argument, and NaNs must never enter minmax_element.
    for (const auto* eps : {&left, &right})
    {
        for (double e : *eps)
        {
            if (!std::isfinite(e))
                throw std::invalid_argument("MP2: nonfinite orbital energy");
        }
    }
    const auto [ilo, ihi] = std::minmax_element(l, l + no);
    const auto [jlo, jhi] = std::minmax_element(r, r + nj);
    const auto [alo, ahi] = std::minmax_element(l + no, l + no + nv);
    const auto [blo, bhi] = std::minmax_element(r + nj, r + nj + nb);
    mp_denominator(*ilo, *jlo, *ahi, *bhi);
    return -mp_denominator(*ihi, *jhi, *alo, *blo);
}

Channel contract_channel(const Matrix& half, const SpinBlock& left, const SpinBlock& right, bool packed,
                         double omitted_norm, Tensor* doubles)
{
    const auto no = left.occ.shape(1);
    const auto nv = left.vir.shape(1);
    const auto nj = right.occ.shape(1);
    const auto nb = right.vir.shape(1);
    const auto* l = left.eps.data();
    const auto* r = right.eps.data();
    const double gap = channel_gap(left.eps, no, right.eps, nj);
    const bool same = &left == &right;
    const auto block = finish_ovov(half, no, nv, right.occ, right.vir, packed);
    double sum = 0;
#pragma omp parallel for reduction(+ : sum) schedule(static) if (no * nv >= 64)
    for (std::size_t ia = 0; ia < no * nv; ++ia)
    {
        const auto i = ia / nv;
        const auto a = ia % nv;
        for (std::size_t j = 0; j < nj; ++j)
        {
            const auto* row = block.data() + (ia * nj + j) * nb;
            const double base = l[i] + r[j] - l[no + a];
            for (std::size_t b = 0; b < nb; ++b)
            {
                const double t = same ? row[b] - block(i, b, j, a) : row[b];
                const double denom = base - r[nj + b];
                sum += t * t / denom;
                if (doubles)
                    (*doubles)(i, j, a, b) = t / denom;
            }
        }
    }
    const double energy = same ? 0.25 * sum : sum;
    // (I - exchange)/2 is an orthogonal projection in the gap-weighted norm.
    const double delta = omitted_norm / std::sqrt(gap);
    // Divide the integral error by the minimum gap for the Frobenius
    // error of t. I - exchange has norm two for like spins.
    return {energy, delta * (2 * std::sqrt(-energy) + delta), (same ? 2. : 1.) * omitted_norm / gap};
}

// Transform with alternating coefficient blocks (A,B,A,B). Equal blocks
// give the full MO tensor, while occupied/virtual blocks give (ia|jb).
xt::xtensor<double, 4> ao2mo_pairs(const xt::xtensor<double, 4>& ERI, const xt::xtensor<double, 2>& first,
                                   const xt::xtensor<double, 2>& second)
{
    static_assert(xt::xtensor<double, 4>::static_layout == xt::layout_type::row_major);
    static_assert(xt::xtensor<double, 2>::static_layout == xt::layout_type::row_major);
    const std::size_t n = ERI.shape(0);
    const std::size_t no = first.shape(1);
    const std::size_t nv = second.shape(1);
    if (first.shape(0) != n || second.shape(0) != n || ERI.shape() != std::array{n, n, n, n})
        throw std::invalid_argument("AO to MO transform: inconsistent AO dimensions");
    if (n == 0 || no == 0 || nv == 0)
        return xt::zeros<double>({no, nv, no, nv});

    constexpr auto blas_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (n > blas_max / n / n || no > blas_max / n / n || no > blas_max / nv / n || no > blas_max / nv / no)
        throw std::overflow_error("AO to MO transform: dimensions exceed the BLAS integer range");
    const int nao = static_cast<int>(n);
    const int first_mos = static_cast<int>(no);
    const int second_mos = static_cast<int>(nv);

    // Keep (lambda,sigma) contiguous. For fixed nu, the stride between
    // successive mu (or i) columns is n^3 in BLAS's column-major view.
    using linalg::internal::gemm;
    const int pair = nao * nao;
    const int stride = nao * pair;
    auto half = xt::xtensor<double, 4>::from_shape({no, nv, n, n});
    {
        auto quarter = xt::xtensor<double, 4>::from_shape({no, n, n, n});
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int nu = 0; nu < nao; ++nu)
        {
            gemm('N', 'T', pair, first_mos, nao, 1.0, &ERI(0, nu, 0, 0), stride, first.data(), first_mos, 0.0,
                 &quarter(0, nu, 0, 0), stride);
        }
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int i = 0; i < first_mos; ++i)
        {
            gemm('N', 'T', pair, second_mos, nao, 1.0, &quarter(i, 0, 0, 0), pair, second.data(), second_mos, 0.0,
                 &half(i, 0, 0, 0), pair);
        }
    }

    // Each (i,a) now owns a contiguous AO matrix for the ket transform.
    auto result = xt::xtensor<double, 4>::from_shape({no, nv, no, nv});
    transform_pair_rows(no * nv, first, second, result.data(),
                        [&](std::size_t row, double* ao) { std::copy_n(half.data() + row * pair, pair, ao); });
    return result;
}

// Pack X[ia,P] with the auxiliary index contiguous for every occupied pair.
std::vector<double> fitted_ov(const internal::IntegralView& ints, const RealMatrix& B, const RealMatrix& C_rm,
                              int n_occ, int n_frozen)
{
    const int n_mo = static_cast<int>(C_rm.shape(1));
    const int no = n_occ - n_frozen;
    const int nv = n_mo - n_occ;
    const int nq = static_cast<int>(B.shape(1));
    if (ints.spherical() && ints.c2s.shape(1) != C_rm.shape(0))
        throw std::invalid_argument("RI-MP2: inconsistent spherical AO dimensions");
    RealMatrix C = xt::view(C_rm, xt::all(), xt::range(n_frozen, n_mo));
    if (ints.spherical())
        C = xt::linalg::dot(ints.c2s, C);
    const int n = static_cast<int>(C.shape(0));
    const auto nn = static_cast<std::size_t>(n) * n;
    if (n == 0 || B.shape(0) != nn || nq == 0)
        throw std::invalid_argument("RI-MP2: invalid fitted AO dimensions");

    using linalg::internal::gemm;
    const auto ov = static_cast<std::size_t>(no) * nv;
    std::vector<double> x(ov * nq);
#pragma omp parallel
    {
        // Each symmetric B_P is contiguous. Transform the smaller occupied
        // side first, then multiply all columns in a panel by Cv^T together.
        constexpr int panel = 32;
        std::vector<double> half(static_cast<std::size_t>(n) * no * panel);
        std::vector<double> work(ov * panel);
#pragma omp for schedule(static)
        for (int p = 0; p < nq; p += panel)
        {
            const int count = std::min(panel, nq - p);
            // As in DensityFitting::k_signed_, view the panel as
            // n × (n count). Its transpose times Co gives [AO,P,i].
            gemm('T', 'N', n * count, no, n, 1.0, B.data() + p * nn, n, C.data(), n, 0.0, half.data(), n * count);
            gemm('T', 'N', nv, no * count, n, 1.0, C.data() + static_cast<std::size_t>(n) * no, n, half.data(), n, 0.0,
                 work.data(), nv);
            for (int i = 0; i < no; ++i)
            {
                for (int a = 0; a < nv; ++a)
                {
                    for (int k = 0; k < count; ++k)
                    {
                        x[(static_cast<std::size_t>(i) * nv + a) * nq + p + k] =
                            work[(static_cast<std::size_t>(i) * count + k) * nv + a];
                    }
                }
            }
        }
    }
    return x;
}

struct FittedSpin
{
    const RealVector& eps;
    int no;
    int nv;
    std::vector<double> x;
};

double contract_fitted_pair(const FittedSpin& left, const FittedSpin& right, int nq)
{
    const bool same = &left == &right;
    const int no = left.no;
    const int nj = right.no;
    const int nv = left.nv;
    const int nb = right.nv;
    const auto* l = left.eps.data();
    const auto* r = right.eps.data();
    const auto stride = static_cast<std::size_t>(nq);
    // Consecutive occupied orbitals already form adjacent columns of X(Q,ia).
    // Contract a rectangle X_left^T X_right at once to reuse both packed
    // operands. Target 512 KiB of pair scratch, with at least one pair.
    constexpr int extent = 256;
    const int di = std::min(no, std::max(1, extent / nv));
    const int dj = std::min(nj, std::max(1, extent / nb));
    const int first = same ? 1 : 0;
    double sum = 0;
#pragma omp parallel reduction(+ : sum)
    {
        std::vector<double> g;
#pragma omp for collapse(2) schedule(dynamic)
        for (int i0 = first; i0 < no; i0 += di)
        {
            for (int j0 = 0; j0 < nj; j0 += dj)
            {
                const int end = std::min(i0 + di, no);
                const int stop = std::min(j0 + dj, same ? end - 1 : nj);
                if (j0 >= stop)
                    continue;
                const int rows = (end - i0) * nv;
                const int cols = (stop - j0) * nb;
                if (g.empty())
                    g.resize(static_cast<std::size_t>(di) * nv * dj * nb);
                linalg::internal::gemm('T', 'N', rows, cols, nq, 1., left.x.data() + i0 * stride * nv, nq,
                                       right.x.data() + j0 * stride * nb, nq, 0., g.data(), rows);
                // Like spins use j < i and b < a. The four permutations
                // of (G_ab - G_ba)^2/D cancel the 1/4. Unlike spins use
                // the full rectangular sum once.
                for (int i = i0; i < end; ++i)
                {
                    for (int j = j0; j < (same ? std::min(i, stop) : stop); ++j)
                    {
                        const auto offset = static_cast<std::size_t>(j - j0) * nb * rows;
                        const auto* pair = g.data() + offset + static_cast<std::size_t>(i - i0) * nv;
                        for (int b = 0; b < nb; ++b)
                        {
                            const auto* column = pair + static_cast<std::size_t>(b) * rows;
                            for (int a = same ? b + 1 : 0; a < nv; ++a)
                            {
                                const double t =
                                    same ? column[a] - pair[static_cast<std::size_t>(a) * rows + b] : column[a];
                                sum += t * t / (l[i] + r[j] - l[no + a] - r[nj + b]);
                            }
                        }
                    }
                }
            }
        }
    }
    return sum;
}

} // namespace

namespace internal
{
Tensor ao2mo_packed(const Matrix& pairs, const Matrix& left, const Matrix& right, const Matrix& first,
                    const Matrix& second)
{
    const auto m = left.shape(0);
    const auto n = first.shape(0);
    const auto mp = m * (m + 1) / 2;
    const auto np = n * (n + 1) / 2;
    if (pairs.shape(0) != mp || pairs.shape(1) != np || right.shape(0) != m || second.shape(0) != n)
        throw std::invalid_argument("AO to MO transform: inconsistent packed pair dimensions");
    const auto width = first.shape(1) * second.shape(1);
    auto rows = Matrix::from_shape({mp, width});
    transform_pair_rows<true>(mp, first, second, rows.data(),
                              [&](std::size_t pair, double* ao) { restore_pair_row(n, pairs.data() + pair * np, ao); });
    auto half = Matrix::from_shape({width, mp});
    transpose_pairs(rows.data(), half.data(), mp, width);
    return finish_ovov(half, first.shape(1), second.shape(1), left, right, true);
}

/// @brief Four-index AO→MO transform to chemist (p q | r s) with independent
///        coefficient blocks per index (OrbitalHessian::transform_block_ pattern).
xt::xtensor<double, 4> ao2mo_block(const xt::xtensor<double, 4>& eri_ao, const xt::xtensor<double, 2>& C0,
                                   const xt::xtensor<double, 2>& C1, const xt::xtensor<double, 2>& C2,
                                   const xt::xtensor<double, 2>& C3)
{
    const xt::xtensor<double, 2>* Cs[4] = {&C3, &C2, &C1, &C0};
    xt::xtensor<double, 4> cur;
    for (int round = 0; round < 4; ++round)
    {
        const auto* coeff = Cs[round];
        const auto& src = round == 0 ? eri_ao : cur;
        const auto sh = src.shape();
        const auto rows = sh[0] * sh[1] * sh[2];
        const auto nao = sh[3];
        const auto nmo = coeff->shape(1);
        if (coeff->shape(0) != nao)
            throw std::invalid_argument("AO to MO transform: inconsistent AO dimensions");
        if (std::max({rows, nao, nmo}) > std::numeric_limits<int>::max())
            throw std::overflow_error("AO to MO transform: dimensions exceed the BLAS integer range");

        // BLAS sees both row-major inputs transposed. Writing X C in
        // column-major order moves the new MO index to the front for free.
        auto next = xt::xtensor<double, 4>::from_shape({nmo, sh[0], sh[1], sh[2]});
        if (nao == 0)
        {
            next.fill(0.0);
        }
        else
        {
            const int m = static_cast<int>(rows);
            const int n = static_cast<int>(nao);
            const int k = static_cast<int>(nmo);
            linalg::internal::gemm('T', 'T', m, k, n, 1.0, src.data(), n, coeff->data(), k, 0.0, next.data(), m);
        }
        cur = std::move(next);
    }
    return cur; // (C0, C1, C2, C3) → (i, a, j, b) when C0=CoL, C1=CvL, …
}

} // namespace internal

xt::xtensor<double, 4> ao2mo_cached_ov(const internal::ExactJK& cache, const xt::xtensor<double, 2>& Co,
                                       const xt::xtensor<double, 2>& Cv, const xt::xtensor<double, 2>& left,
                                       const xt::xtensor<double, 2>& right)
{
    // (ia|pq) = (pq|ia). Transform the smaller pair space first to
    // minimize both the packed intermediate and the second pass row count.
    const auto ia = Co.shape(1) * Cv.shape(1);
    const auto pq = left.shape(1) * right.shape(1);
    if (pq < ia)
    {
        const auto reversed = finish_ovov(cached_half(cache, left, right), left.shape(1), right.shape(1), Co, Cv, true);
        auto result = Tensor::from_shape({Co.shape(1), Cv.shape(1), left.shape(1), right.shape(1)});
        transpose_pairs(reversed.data(), result.data(), pq, ia);
        return result;
    }
    return finish_ovov(cached_half(cache, Co, Cv), Co.shape(1), Cv.shape(1), left, right, true);
}

xt::xtensor<double, 4> ao2mo_ovov(const xt::xtensor<double, 4>& ERI, const xt::xtensor<double, 2>& C, int n_occ,
                                  int n_mo)
{
    if (n_occ < 0 || n_mo < n_occ || static_cast<std::size_t>(n_mo) > C.shape(1))
        throw std::invalid_argument("ao2mo_ovov: inconsistent MO dimensions");
    const xt::xtensor<double, 2> Co = xt::view(C, xt::all(), xt::range(0, n_occ));
    const xt::xtensor<double, 2> Cv = xt::view(C, xt::all(), xt::range(n_occ, n_mo));
    return ao2mo_pairs(ERI, Co, Cv);
}

xt::xtensor<double, 4> ao2mo_full(const xt::xtensor<double, 4>& ERI, const xt::xtensor<double, 2>& C, int n_mo)
{
    if (n_mo < 0 || static_cast<std::size_t>(n_mo) > C.shape(1))
        throw std::invalid_argument("ao2mo_full: inconsistent MO dimensions");
    if (static_cast<std::size_t>(n_mo) == C.shape(1))
        return ao2mo_pairs(ERI, C, C);
    const xt::xtensor<double, 2> Cm = xt::view(C, xt::all(), xt::range(0, n_mo));
    return ao2mo_pairs(ERI, Cm, Cm);
}

xt::xtensor<double, 4> ao2mo_full(const internal::ExactJK& cache, const xt::xtensor<double, 2>& C)
{
    const auto n = C.shape(0);
    const auto m = C.shape(1);
    const auto nao_pairs = n * (n + 1) / 2;
    std::vector<std::array<std::size_t, 2>> mo_pairs;
    mo_pairs.reserve(m * (m + 1) / 2);
    for (std::size_t p = 0; p < m; ++p)
    {
        for (std::size_t q = 0; q <= p; ++q)
            mo_pairs.push_back({p, q});
    }

    // Transform one symmetric pair at a time and keep only canonical pairs
    // in the half transform. Expand the second pair into the final MO tensor.
    const auto half = [&] {
        auto pair_mo = xt::xtensor<double, 2>::from_shape({nao_pairs, mo_pairs.size()});
        transform_pair_rows(
            nao_pairs, C, C, nullptr, [&](std::size_t row, double* ao) { cache.unpack_coulomb_cache_row(row, ao); },
            [&](std::size_t row, const double* mo) {
                auto* dest = pair_mo.data() + row * mo_pairs.size();
                for (const auto& [p, q] : mo_pairs)
                    *dest++ = mo[p * m + q];
            });
        return xt::xtensor<double, 2>(xt::transpose(pair_mo));
    }();
    auto result = xt::xtensor<double, 4>::from_shape({m, m, m, m});
    const auto stride = m * m;
    transform_pair_rows(
        mo_pairs.size(), C, C, nullptr,
        [&](std::size_t row, double* ao) { restore_pair_row(n, half.data() + row * nao_pairs, ao); },
        [&](std::size_t row, const double* mo) {
            const auto [p, q] = mo_pairs[row];
            std::copy_n(mo, stride, result.data() + (p * m + q) * stride);
            if (p != q)
                std::copy_n(mo, stride, result.data() + (q * m + p) * stride);
        });
    return result;
}

double coefficient_norm_squared(const xt::xtensor<double, 2>& C)
{
    // The largest absolute row sum of C^T C bounds its spectral radius.
    const auto gram = xt::linalg::dot(xt::transpose(C), C);
    return xt::amax(xt::sum(xt::abs(gram), {1}))();
}

xt::xtensor<double, 2> mo_hcore(const xt::xtensor<double, 2>& Hcore, const xt::xtensor<double, 2>& C, int n_mo)
{
    // MO coefficient block, materialized [n_ao x n_mo].
    xt::xtensor<double, 2> Cm = xt::view(C, xt::all(), xt::range(0, n_mo));
    xt::xtensor<double, 2> tmp = xt::linalg::dot(Hcore, Cm); // [n_ao x n_mo]
    return xt::linalg::dot(xt::transpose(Cm), tmp);          // [n_mo x n_mo]
}

MP2Result mp2_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha, int n_frozen,
                     double os_scale, double ss_scale, const internal::ExactJK* cached_jk, Tensor* doubles)
{
    using Spin = SlaterDeterminant::Spin;
    // No-fallback guards -- throw, never return a sentinel. (Convergence of
    // the reference is guarded by the caller, not here.)
    if (ints.ERI.size() == 0 && !cached_jk)
    {
        throw std::invalid_argument("mp2_energy: ERI is not materialized; call "
                                    "internal::IntegralWorkspace{..., "
                                    "compute_eri=true}.");
    }
    if (det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
    {
        throw std::invalid_argument("mp2_energy: closed-shell reference only (n_alpha must equal "
                                    "n_beta).");
    }

    // Row-major copy of the alpha MO coefficients (hoisted once).
    xt::xtensor<double, 2> C = det.coefficients(Spin::alpha);
    const int n_occ = det.n_electrons(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_vir = n_mo - n_occ;

    if (n_frozen < 0 || n_frozen > n_occ)
    {
        throw std::invalid_argument("mp2_energy: n_frozen must satisfy 0 <= n_frozen <= n_occ.");
    }

    if (doubles)
        *doubles = xt::zeros<double>({n_occ - n_frozen, n_occ - n_frozen, n_vir, n_vir});

    // No virtuals (e.g. He/STO-3G) or all occupied frozen: correlation is
    // exactly zero. Return a finite 0.0 rather than empty-denominator loops.
    if (n_vir == 0 || n_frozen == n_occ)
    {
        return {0.0, e_scf_ha, /*ri=*/false, n_frozen, 0.0, 0.0};
    }

    const int n_active = n_occ - n_frozen;
    if (n_frozen > 0)
        C = xt::eval(xt::view(C, xt::all(), xt::range(n_frozen, n_mo)));
    const xt::xtensor<double, 1>& eps = det.orbital_energies(Spin::alpha);

    // Spin-component split:
    //   E_OS = Σ (ia|jb)² / Δ
    //   E_SS = Σ (ia|jb)[(ia|jb) − (ib|ja)] / Δ
    //   E_MP2 = E_OS + E_SS = Σ (ia|jb)[2(ia|jb) − (ib|ja)] / Δ
    // SCS-MP2: c_OS * E_OS + c_SS * E_SS (Grimme JCP 118, 9095 (2003)).
    const auto evaluate = [&](const xt::xtensor<double, 4>& ovov) {
        double e_os = 0.0;
        double e_ss = 0.0;
        for (int i = 0; i < n_active; ++i)
        {
            for (int j = 0; j < n_active; ++j)
            {
                for (int a = 0; a < n_vir; ++a)
                {
                    for (int b = 0; b < n_vir; ++b)
                    {
                        const double iajb = ovov(i, a, j, b);
                        const double ibja = ovov(i, b, j, a);
                        const double denom =
                            mp_denominator(eps(i + n_frozen), eps(j + n_frozen), eps(n_occ + a), eps(n_occ + b));
                        if (doubles)
                            (*doubles)(i, j, a, b) = iajb / denom;
                        const double coul = iajb * iajb / denom;
                        e_os += coul;
                        e_ss += coul - iajb * ibja / denom;
                    }
                }
            }
        }
        const double e_corr = os_scale * e_os + ss_scale * e_ss;
        return MP2Result{e_corr, e_scf_ha + e_corr, /*ri=*/false, n_frozen, e_os, e_ss};
    };

    if (cached_jk && ints.ERI.size() == 0)
    {
        // Resolve weak quartets before the transform when individual amplitudes
        // are requested. The weighted error test below still decides reuse.
        std::optional<internal::ExactJK> refined;
        if (doubles)
            refine_coulomb(ints, cached_jk, refined);
        if (const auto ao_error = cached_jk->coulomb_cache_frobenius_bound())
        {
            const xt::xtensor<double, 2> Co = xt::view(C, xt::all(), xt::range(0, n_active));
            const xt::xtensor<double, 2> Cv = xt::view(C, xt::all(), xt::range(n_active, n_active + n_vir));
            const auto start = LogClock::now();
            const auto result = evaluate(ao2mo_cached_ov(*cached_jk, Co, Cv, Co, Cv));

            // For h = max occupied energy and d_a = eps_a - h,
            // |D_iajb| >= d_a + d_b >= 2 sqrt(d_a d_b). Absorb the
            // resulting fourth-root weights into the virtual coefficients.
            const double h = *std::max_element(eps.data() + n_frozen, eps.data() + n_occ);
            auto occ = Co;
            auto vir = Cv;
            if (ints.spherical())
            {
                occ = xt::linalg::dot(ints.c2s, Co);
                vir = xt::linalg::dot(ints.c2s, Cv);
            }
            for (int a = 0; a < n_vir; ++a)
            {
                const double e = eps(n_occ + a);
                xt::view(vir, xt::all(), a) /= std::sqrt(std::sqrt(-mp_denominator(h, h, e, e)));
            }
            // Each AO pair is symmetric. The squared operator norm of
            // X -> sym(occ X vir^T) is bounded by half the sum of
            // ||occ||² ||vir||² and ||occ^T vir||². Apply it to both pairs.
            const auto norm2 = [](const xt::xtensor<double, 2>& x) {
                return xt::amax(xt::linalg::eigvalsh(xt::linalg::dot(xt::transpose(x), x)))();
            };
            const double delta =
                *ao_error * 0.5 * (norm2(occ) * norm2(vir) + norm2(xt::linalg::dot(xt::transpose(vir), occ)));
            // In the denominator-weighted norm, OS = -||ovov||² and
            // SS = -2||antisymmetrize(ovov)||². Antisymmetrization is an
            // orthogonal projection, so its perturbation is no larger.
            const double os_error = delta * (2.0 * std::sqrt(-result.e_corr_os) + delta);
            const double ss_error = 2.0 * delta * (std::sqrt(2.0 * std::abs(result.e_corr_ss)) + delta);
            const double error =
                std::max({os_error, ss_error, std::abs(os_scale) * os_error + std::abs(ss_scale) * ss_error});
            // delta bounds ||δG / sqrt(|Δ|)||. One more inverse square
            // root bounds ||δt||. A dense retry overwrites every amplitude.
            const double v = *std::min_element(eps.data() + n_occ, eps.data() + n_mo);
            const bool accurate =
                doubles == nullptr || (error <= 1e-10 && delta / std::sqrt(-mp_denominator(h, h, v, v)) <= 1e-12);
            const bool reuse = accurate && result.e_corr_ss <= 0.0 && error <= 1e-7 && std::isfinite(result.e_corr) &&
                               std::isfinite(result.e_corr_ss);
            ATV_DEBUG("[rmp2] jk_cache={} screening_bound_ha={:.3e} ms={:.3f}", reuse, error, elapsed_ms(start));
            if (reuse)
                return result;
        }
    }

    if (ints.ERI.size() != 0)
        return evaluate(ao2mo_ovov(ints.ERI, C, n_active, n_mo - n_frozen));
    return evaluate(ao2mo_ovov(ints.eri_working(), C, n_active, n_mo - n_frozen));
}

MP2Result internal::gmp2_energy(const IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
                                const ExactJK* cached_jk)
{
    if (!det.generalized())
        throw std::invalid_argument("GMP2 requires a generalized determinant");
    constexpr auto spinor = SlaterDeterminant::Spin::alpha;
    const auto& C = det.coefficients(spinor);
    const auto& eps = det.orbital_energies(spinor);
    const auto& occ = det.occupations(spinor);
    const auto n = static_cast<std::size_t>(ints.n_basis);
    const auto no = static_cast<std::size_t>(det.n_electrons_total());
    const auto nm = C.shape(1);
    if (ints.n_basis <= 0 || C.shape(0) != 2 * n || nm > 2 * n || no > nm)
        throw std::invalid_argument("GMP2: inconsistent spinor dimensions");
    for (std::size_t k = 0; k < nm; ++k)
    {
        if (occ(k) != (k < no ? 1. : 0.) || !std::isfinite(eps(k)))
            throw std::invalid_argument("GMP2 requires occupied-first canonical spinors with finite energies");
    }
    const auto nv = nm - no;
    if (no < 2 || nv < 2)
        return {0., e_scf_ha};
    channel_gap(eps, no, eps, no);

    // Each spatial pair contributes X = Co(alpha) Cv(alpha) + Co(beta) Cv(beta).
    // Sum the two transforms before changing pair axes, retaining both cross terms
    // in X^T V X at the cost of two transforms per half.
    const Matrix oa = xt::view(C, xt::range(0, n), xt::range(0, no));
    const Matrix va = xt::view(C, xt::range(0, n), xt::range(no, nm));
    const Matrix ob = xt::view(C, xt::range(n, 2 * n), xt::range(0, no));
    const Matrix vb = xt::view(C, xt::range(n, 2 * n), xt::range(no, nm));
    const auto nov = no * nv;
    const auto np = n * (n + 1) / 2;
    const auto transform = [&](Matrix& out, const auto& load) {
        transform_pair_rows(out.shape(0), oa, va, out.data(), load);
        transform_pair_rows(out.shape(0), ob, vb, nullptr, load, [&](std::size_t row, const double* values) {
            auto* dest = out.data() + row * nov;
            for (std::size_t k = 0; k < nov; ++k)
                dest[k] += values[k];
        });
    };
    xt::xtensor<double, 3> half;
    {
        auto pairs = Matrix::from_shape({np, nov});
        std::vector<std::size_t> offsets;
        offsets.reserve(np);
        for (std::size_t p = 0; p < n; ++p)
        {
            for (std::size_t q = 0; q <= p; ++q)
                offsets.push_back(p * n + q);
        }

        if (cached_jk && cached_jk->expand_unscreened_coulomb(half, ints.spherical()))
        {
            if (half.shape() != std::array{n, n, np})
                throw std::invalid_argument("GMP2: inconsistent Coulomb cache dimensions");
            transform(pairs,
                      [&](std::size_t row, double* ao) { restore_pair_row(n, half.data() + offsets[row] * np, ao); });
        }
        else
        {
            Tensor dense;
            if (!ints.ERI.size())
                dense = ints.eri_working();
            const auto& eri = ints.ERI.size() ? ints.ERI : dense;
            if (eri.shape() != std::array{n, n, n, n})
                throw std::invalid_argument("GMP2: inconsistent spatial ERI dimensions");
            transform(pairs,
                      [&](std::size_t row, double* ao) { std::copy_n(eri.data() + offsets[row] * n * n, n * n, ao); });
        }
        // The expanded Coulomb rows are dead. Reuse their storage for (i,a,pair)
        // after both spin transforms have finished reading them.
        half.resize({no, nv, np});
        transpose_pairs(pairs.data(), half.data(), np, nov);
    }

    // Keep all a for one i so exchange is local. Unique occupied and virtual
    // pairs absorb the 1/4 symmetry factor without storing doubles amplitudes.
    auto slab = Matrix::from_shape({nv, nov});
    double corr = 0.;
    for (std::size_t i = 0; i + 1 < no; ++i)
    {
        transform(slab, [&](std::size_t a, double* ao) { restore_pair_row(n, half.data() + (i * nv + a) * np, ao); });
#pragma omp parallel for reduction(+ : corr) schedule(static) if (nov >= 64)
        for (std::size_t j = i + 1; j < no; ++j)
        {
            constexpr std::size_t tile = 32;
            for (std::size_t start = 0; start < nv; start += tile)
            {
                const auto end = std::min(nv, start + tile);
                for (std::size_t a = 0; a < end; ++a)
                {
                    const double base = eps(i) + eps(j) - eps(no + a);
                    for (std::size_t b = std::max(start, a + 1); b < end; ++b)
                    {
                        const double diff = slab(a, j * nv + b) - slab(b, j * nv + a);
                        corr += diff * diff / (base - eps(no + b));
                    }
                }
            }
        }
    }
    if (!std::isfinite(e_scf_ha + corr))
        throw std::invalid_argument("GMP2: nonfinite energy");
    return {corr, e_scf_ha + corr};
}

MP2Result ump2_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
                      double os_scale, double ss_scale, const internal::ExactJK* cached_jk,
                      std::array<Tensor, 3>* doubles)
{
    using Spin = SlaterDeterminant::Spin;
    if (ints.ERI.size() == 0 && !cached_jk)
    {
        throw std::invalid_argument("ump2_energy: ERI is not materialized; "
                                    "call internal::IntegralWorkspace{..., "
                                    "compute_eri=true}.");
    }
    if (det.generalized())
    {
        throw std::invalid_argument("ump2_energy: GHF (spinor) reference is not supported.");
    }
    if (det.restricted())
    {
        throw std::invalid_argument("ump2_energy: restricted reference — use mp2_energy (RMP2).");
    }

    const xt::xtensor<double, 2>& Ca = det.coefficients(Spin::alpha);
    const xt::xtensor<double, 2>& Cb = det.coefficients(Spin::beta);
    const xt::xtensor<double, 1>& eps_a = det.orbital_energies(Spin::alpha);
    const xt::xtensor<double, 1>& eps_b = det.orbital_energies(Spin::beta);
    const int n_occ_a = det.n_electrons(Spin::alpha);
    const int n_occ_b = det.n_electrons(Spin::beta);
    const int n_mo_a = static_cast<int>(Ca.shape(1));
    const int n_mo_b = static_cast<int>(Cb.shape(1));
    const int n_vir_a = n_mo_a - n_occ_a;
    const int n_vir_b = n_mo_b - n_occ_b;

    if (n_vir_a < 0 || n_vir_b < 0)
    {
        throw std::invalid_argument("ump2_energy: n_electrons exceeds MO count on a spin channel.");
    }
    if ((ints.ERI.size() == 0 && Ca.shape(0) != static_cast<std::size_t>(ints.n_basis)) || Ca.shape(0) != Cb.shape(0) ||
        eps_a.size() != Ca.shape(1) || eps_b.size() != Cb.shape(1))
        throw std::invalid_argument("UMP2: inconsistent spin dimensions");
    const SpinBlock alpha{xt::view(Ca, xt::all(), xt::range(0, n_occ_a)),
                          xt::view(Ca, xt::all(), xt::range(n_occ_a, n_mo_a)), eps_a};
    const SpinBlock beta{xt::view(Cb, xt::all(), xt::range(0, n_occ_b)),
                         xt::view(Cb, xt::all(), xt::range(n_occ_b, n_mo_b)), eps_b};
    std::array<Tensor*, 3> output{};
    if (doubles)
    {
        output = {doubles->data(), &(*doubles)[1], &(*doubles)[2]};
        (*doubles)[0] = xt::zeros<double>({n_occ_a, n_occ_a, n_vir_a, n_vir_a});
        (*doubles)[1] = xt::zeros<double>({n_occ_a, n_occ_b, n_vir_a, n_vir_b});
        (*doubles)[2] = xt::zeros<double>({n_occ_b, n_occ_b, n_vir_b, n_vir_b});
    }
    const bool opposite = alpha.active() && beta.active();
    const auto evaluate = [&](const Tensor* eri, const internal::ExactJK* cache, double omitted) {
        const auto norm = [&](const SpinBlock& spin) {
            if (omitted == 0 || !spin.active())
                return 1.;
            const auto squared = [&](const Matrix& C) {
                return ints.spherical() ? coefficient_norm_squared(xt::linalg::dot(ints.c2s, C))
                                        : coefficient_norm_squared(C);
            };
            return std::sqrt(squared(spin.occ) * squared(spin.vir));
        };
        const double na = norm(alpha);
        const double nb = norm(beta);
        const auto half = [&](const SpinBlock& spin) {
            return eri ? dense_half(*eri, spin.occ, spin.vir) : cached_half(*cache, spin.occ, spin.vir);
        };
        Channel aa;
        Channel ab;
        Channel bb;
        if (alpha.same_spin() || opposite)
        {
            const auto rows = half(alpha);
            if (alpha.same_spin())
                aa = contract_channel(rows, alpha, alpha, !eri, omitted * na * na, output[0]);
            if (opposite)
                ab = contract_channel(rows, alpha, beta, !eri, omitted * na * nb, output[1]);
        }
        if (beta.same_spin())
            bb = contract_channel(half(beta), beta, beta, !eri, omitted * nb * nb, output[2]);
        const double ss = aa.energy + bb.energy;
        const double corr = os_scale * ab.energy + ss_scale * ss;
        const double total = e_scf_ha + corr;
        const double ss_error = aa.error + bb.error;
        const double error = std::abs(os_scale) * ab.error + std::abs(ss_scale) * ss_error;
        const auto certified = [](double value, double bound) {
            // Reserve half the relative tolerance. Only exact cache rows
            // can certify a computed zero without assuming symmetry.
            return std::isfinite(value) && bound <= 5e-10 * std::abs(value);
        };
        const bool safe = certified(ss, ss_error) && certified(ab.energy, ab.error) && certified(corr, error) &&
                          certified(total, error) &&
                          (!doubles || (aa.amplitude_error <= 1e-12 && ab.amplitude_error <= 1e-12 &&
                                        bb.amplitude_error <= 1e-12 && error <= 1e-10));
        return std::pair{MP2Result{corr, total, false, 0, ab.energy, ss}, safe};
    };
    if (ints.ERI.size() == 0)
    {
        std::optional<internal::ExactJK> refined;
        refine_coulomb(ints, cached_jk, refined);
        if (const auto bound = cached_jk->coulomb_cache_screening_bound())
        {
            const double n = ints.n_ao_cart();
            const auto [result, safe] = evaluate(nullptr, cached_jk, n * n * (*bound));
            if (safe)
                return result;
        }
    }
    const auto [result, safe] = ints.ERI.size() ? evaluate(&ints.ERI, nullptr, 0.) : [&] {
        const auto dense = ints.eri_working();
        return evaluate(&dense, nullptr, 0.);
    }();
    if (!safe)
        throw std::invalid_argument("ump2_energy: nonfinite energy.");
    return result;
}

MP2Result romp2_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, const RealMatrix& F_alpha,
                       const RealMatrix& F_beta, double e_scf_ha, double os_scale, double ss_scale,
                       const internal::ExactJK* cached_jk, bool semicanonical)
{
    using Spin = SlaterDeterminant::Spin;
    if (ints.ERI.size() == 0 && !cached_jk)
    {
        throw std::invalid_argument("romp2_energy: ERI is not materialized; "
                                    "call internal::IntegralWorkspace{..., "
                                    "compute_eri=true}.");
    }
    if (det.generalized())
    {
        throw std::invalid_argument("romp2_energy: GHF (spinor) reference is not supported.");
    }

    // Shared spatial MOs (ROHF). Either restricted or unrestricted-form det
    // is accepted; occupations come from the per-spin electron counts.
    const RealMatrix& Cref = det.coefficients(Spin::alpha);
    const int n_ao = static_cast<int>(Cref.shape(0));
    const int n_mo = static_cast<int>(Cref.shape(1));
    const int n_occ_a = det.n_electrons(Spin::alpha);
    const int n_occ_b = det.n_electrons(Spin::beta);

    if (static_cast<int>(F_alpha.shape(0)) != n_ao || static_cast<int>(F_alpha.shape(1)) != n_ao ||
        static_cast<int>(F_beta.shape(0)) != n_ao || static_cast<int>(F_beta.shape(1)) != n_ao)
    {
        throw std::invalid_argument("romp2_energy: spin Fock matrices must be n_ao × n_ao matching the "
                                    "MO coefficient row dimension.");
    }
    if (n_occ_a < 0 || n_occ_b < 0 || n_occ_a > n_mo || n_occ_b > n_mo)
    {
        throw std::invalid_argument("romp2_energy: electron counts out of range for the MO space.");
    }

    // Rotate copies only. The reference retains its shared Roothaan orbitals.
    double singles = 0.0;
    const auto prepare = [&](const RealMatrix& fock, RealMatrix& coeff, int occupied) {
        RealVector eps;
        if (!semicanonical)
        {
            const RealMatrix mo = xt::linalg::dot(xt::transpose(coeff), xt::linalg::dot(fock, coeff));
            eps.resize({coeff.shape(1)});
            for (int i = 0; i < n_mo; ++i)
                eps(i) = mo(i, i);
            return eps;
        }

        // Knowles et al., Chem. Phys. Lett. 186, 130 (1991). The separate
        // spin F_ai blocks need not vanish at an ROHF stationary point.
        const auto vo = internal::semicanonicalize(fock, coeff, eps, occupied);
        for (int a = occupied; a < n_mo; ++a)
        {
            for (int i = 0; i < occupied; ++i)
            {
                const double ai = vo(a - occupied, i);
                if (!std::isfinite(ai))
                    throw std::invalid_argument("romp2_energy: nonfinite spin Fock coupling.");
                singles += ai * ai / mp_denominator(eps(i), 0.0, eps(a), 0.0);
            }
        }
        return eps;
    };
    RealMatrix ca = Cref;
    RealMatrix cb = Cref;
    auto eps_a = prepare(F_alpha, ca, n_occ_a);
    auto eps_b = prepare(F_beta, cb, n_occ_b);

    RealVector occ_a = xt::zeros<double>({static_cast<std::size_t>(n_mo)});
    RealVector occ_b = xt::zeros<double>({static_cast<std::size_t>(n_mo)});
    for (int i = 0; i < n_occ_a; ++i)
        occ_a(i) = 1.0;
    for (int i = 0; i < n_occ_b; ++i)
        occ_b(i) = 1.0;

    SlaterDeterminant udet(std::move(ca), std::move(eps_a), std::move(occ_a), n_occ_a, std::move(cb), std::move(eps_b),
                           std::move(occ_b), n_occ_b);
    auto result = ump2_energy(ints, udet, e_scf_ha, os_scale, ss_scale, cached_jk);
    result.e_corr_singles = singles;
    result.e_corr += singles;
    result.e_tot = e_scf_ha + result.e_corr;
    if (!std::isfinite(result.e_tot))
        throw std::invalid_argument("romp2_energy: nonfinite total energy.");
    return result;
}

MP2Result ri_mp2_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
                        const RealMatrix& B, int n_frozen, double os_scale, double ss_scale)
{
    using Spin = SlaterDeterminant::Spin;
    if (det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
    {
        throw std::invalid_argument("ri_mp2_energy: closed-shell reference only (n_alpha must equal "
                                    "n_beta).");
    }
    const RealMatrix& C_rm = det.coefficients(Spin::alpha);
    // Working AO coefficients may be spherical; DensityFitting lives in
    // Cartesian engine AO. Bridge with ints.c2s when present.
    const int n_occ = det.n_electrons(Spin::alpha);
    const int n_mo = static_cast<int>(C_rm.shape()[1]);
    const int nv = n_mo - n_occ;
    if (n_frozen < 0 || n_frozen > n_occ)
        throw std::invalid_argument("ri_mp2_energy: n_frozen must satisfy 0 <= n_frozen <= n_occ.");
    if (nv == 0 || n_frozen == n_occ)
        return {0.0, e_scf_ha, /*ri=*/true, n_frozen, 0.0, 0.0};

    const int no = n_occ - n_frozen;
    const int nq = static_cast<int>(B.shape(1));
    const RealVector& eps = det.orbital_energies(Spin::alpha);
    // All denominators lie between these two extremes, even for unsorted
    // orbitals. Reject NaNs explicitly before entering parallel regions.
    const auto* const first = eps.begin() + n_frozen;
    const auto* const virt = eps.begin() + n_occ;
    if (!std::all_of(first, eps.end(), [](double e) { return std::isfinite(e); }))
        throw std::invalid_argument("ri_mp2_energy: nonfinite orbital energy");
    const auto [omin, omax] = std::minmax_element(first, virt);
    const auto [vmin, vmax] = std::minmax_element(virt, eps.end());
    mp_denominator(*omax, *omax, *vmin, *vmin);
    mp_denominator(*omin, *omin, *vmax, *vmax);

    const auto x = fitted_ov(ints, B, C_rm, n_occ, n_frozen);
    using linalg::internal::gemm;
    double e_os = 0;
    double e_ss = 0;
#pragma omp parallel reduction(+ : e_os, e_ss)
    {
        std::vector<double> work(static_cast<std::size_t>(nv) * nv);
        // G_ji = G_ij^T. Both spin sums are invariant under a,b exchange.
        const auto stride = static_cast<std::size_t>(nv) * nq;
#pragma omp for schedule(dynamic)
        for (int i = 0; i < no; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                gemm('T', 'N', nv, nv, nq, 1.0, x.data() + i * stride, nq, x.data() + j * stride, nq, 0.0, work.data(),
                     nv);
                const double eij = first[i] + first[j];
                const double weight = i == j ? 1.0 : 2.0;
                for (int b = 0; b < nv; ++b)
                {
                    for (int a = 0; a < nv; ++a)
                    {
                        const double g = work[static_cast<std::size_t>(b) * nv + a];
                        const double t = weight * g / (eij - virt[a] - virt[b]);
                        e_os += t * g;
                        e_ss += t * (g - work[static_cast<std::size_t>(a) * nv + b]);
                    }
                }
            }
        }
    }
    const double e_corr = os_scale * e_os + ss_scale * e_ss;
    return {e_corr, e_scf_ha + e_corr, /*ri=*/true, n_frozen, e_os, e_ss};
}

MP2Result ri_ump2_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
                         const RealMatrix& B, double os_scale, double ss_scale)
{
    using Spin = SlaterDeterminant::Spin;
    // The determinant checks each MO count against its energy and occupation
    // vectors, and both coefficient matrices have the same number of AO rows.
    const auto channel = [&](Spin spin) {
        const int no = det.n_electrons(spin);
        const auto& eps = det.orbital_energies(spin);
        const int nv = static_cast<int>(eps.size()) - no;
        const auto& occ = det.occupations(spin);
        for (std::size_t i = 0; i < occ.size(); ++i)
        {
            if (occ[i] != (i < static_cast<std::size_t>(no) ? 1. : 0.))
                throw std::invalid_argument("RI-UMP2: expected occupied columns followed by virtual columns");
        }
        return FittedSpin{eps, no, nv, {}};
    };
    auto alpha = channel(Spin::alpha);
    auto beta = channel(Spin::beta);
    const bool ab = alpha.no > 0 && alpha.nv > 0 && beta.no > 0 && beta.nv > 0;
    const bool aa = alpha.no > 1 && alpha.nv > 1;
    const bool bb = beta.no > 1 && beta.nv > 1;
    if (ab)
        channel_gap(alpha.eps, alpha.no, beta.eps, beta.no);
    if (aa)
        channel_gap(alpha.eps, alpha.no, alpha.eps, alpha.no);
    if (bb)
        channel_gap(beta.eps, beta.no, beta.eps, beta.no);
    if (aa || ab)
        alpha.x = fitted_ov(ints, B, det.coefficients(Spin::alpha), alpha.no, 0);
    if (bb || ab)
        beta.x = fitted_ov(ints, B, det.coefficients(Spin::beta), beta.no, 0);
    const int nq = static_cast<int>(B.shape(1));
    const double os = ab ? contract_fitted_pair(alpha, beta, nq) : 0.;
    const double ss =
        (aa ? contract_fitted_pair(alpha, alpha, nq) : 0.) + (bb ? contract_fitted_pair(beta, beta, nq) : 0.);
    const double corr = os_scale * os + ss_scale * ss;
    const double total = e_scf_ha + corr;
    if (!std::isfinite(os) || !std::isfinite(ss) || !std::isfinite(corr) || !std::isfinite(total))
        throw std::invalid_argument("RI-UMP2: nonfinite energy");
    return {corr, total, true, 0, os, ss};
}

} // namespace ATV::cpu::scf
