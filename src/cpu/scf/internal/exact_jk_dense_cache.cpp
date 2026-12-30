// Compile the dense cache worker separately to preserve inlining in the
// streamed and sparse cache workers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "exact_jk_contraction.h"
#include <xsimd/xsimd.hpp>

#include <omp.h>

namespace ATV::cpu::scf::internal::exact_jk_detail
{

namespace
{
template <int M>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): a kernel over the packed integrals
void contract_dense(int n, int rank, int ranks, std::span<const double> eri, int mk, const double* pj, const double* pk,
                    const double* sk, std::vector<std::vector<double>>& js, std::vector<std::vector<double>>& ks)
{
    const std::size_t stride = M ? M : mk;
    const auto nn = static_cast<std::size_t>(n) * n;
    const auto np = static_cast<std::size_t>(n) * (n + 1) / 2;
    // Fold both orientations even when the Coulomb density is nonsymmetric.
    std::vector<double> p(np);
    std::size_t index = 0;
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b < a; ++b, ++index)
            p[index] = pj[a + b * n] + pj[b + a * n];
        p[index++] = pj[a + a * n];
    }

#pragma omp parallel
    {
        int tid = 0;
        tid = omp_get_thread_num();
        js[tid].assign(nn, 0.0);
        double* const j = js[tid].data();
        ks[tid].assign(nn * stride, 0.0);
        double* const k = ks[tid].data();
        // Keep the same AO rows in each partial J/K on every SCF iteration.
        // Cyclic chunks balance the triangular rows without letting worker
        // timing change the summation order of small Fock contributions.
#pragma omp for schedule(static, 4) nowait
        for (std::int64_t ab = rank; ab < static_cast<std::int64_t>(np); ab += ranks)
        {
            const int a = static_cast<int>((std::sqrt(8.0 * ab + 1) - 1) / 2);
            const int b = static_cast<int>(ab - static_cast<std::int64_t>(a) * (a + 1) / 2);
            const double* const row = eri.data() + ab * (ab + 1) / 2;
            const double p_ab = p[ab];
            if constexpr (M == 1)
            {
                // Accumulate oriented exchange rows. Pair interchange supplies
                // their transposes after all rows have been consumed. This keeps
                // both density reads and exchange updates contiguous in d.
                using V = xsimd::batch<double>;
                const double* pa = pk + static_cast<std::ptrdiff_t>(a) * n;
                const double* pb = pk + static_cast<std::ptrdiff_t>(b) * n;
                double* ka = k + static_cast<std::ptrdiff_t>(a) * n;
                double* kb = k + static_cast<std::ptrdiff_t>(b) * n;
                // The literal J/K comparison bounds SIMD rounding at 2e-10.
                auto contract = [&]<bool OffDiagonal> {
                    double j_ab = 0.0;
                    V sum(0.);
                    std::size_t cd = 0;
                    for (int c = 0; c <= a; ++c)
                    {
                        const int end = c == a ? b : c;
                        V ac(0.);
                        V bc(0.);
                        int d = 0;
                        for (; d + V::size <= static_cast<std::size_t>(end); d += V::size, cd += V::size)
                        {
                            const V v = V::load_unaligned(row + cd);
                            sum += v * V::load_unaligned(p.data() + cd);
                            (V::load_unaligned(j + cd) + v * V(p_ab)).store_unaligned(j + cd);
                            const V w = v * V(sk[0]);
                            ac += w * V::load_unaligned(pb + d);
                            (V::load_unaligned(ka + d) + w * V(pb[c])).store_unaligned(ka + d);
                            if constexpr (OffDiagonal)
                            {
                                bc += w * V::load_unaligned(pa + d);
                                (V::load_unaligned(kb + d) + w * V(pa[c])).store_unaligned(kb + d);
                            }
                        }
                        ka[c] += xsimd::reduce_add(ac);
                        if constexpr (OffDiagonal)
                            kb[c] += xsimd::reduce_add(bc);
                        for (; d <= end; ++d, ++cd)
                        {
                            const double v = row[cd];
                            j_ab += v * p[cd];
                            // The self-pair has no second J update and its K
                            // contributions already include their transposes.
                            if (c != a || d != b)
                                j[cd] += v * p_ab;
                            const double w = v * sk[0] * (c == a && d == b ? 0.5 : 1.);
                            ka[c] += w * pb[d];
                            if constexpr (OffDiagonal)
                                kb[c] += w * pa[d];
                            if (c != d)
                            {
                                ka[d] += w * pb[c];
                                if constexpr (OffDiagonal)
                                    kb[d] += w * pa[c];
                            }
                        }
                    }
                    j_ab += xsimd::reduce_add(sum);
                    j[ab] += j_ab;
                };
                if (a == b)
                {
                    contract.template operator()<false>();
                }
                else
                {
                    contract.template operator()<true>();
                }
            }
            else
            {
                double j_ab = 0.0;
                std::size_t cd = 0;
                for (int c = 0; c <= a; ++c)
                {
                    for (int d = 0; d < (c == a ? b : c + 1); ++d, ++cd)
                    {
                        const double v = row[cd];
                        if (v == 0.0)
                            continue;
                        j_ab += v * p[cd];
                        j[cd] += v * p_ab;
                        contract_k_n<M>(n, mk, pk, k, sk, a, b, c, d, v);
                    }
                }
                const double diagonal = row[ab];
                if (diagonal != 0.0)
                {
                    j_ab += diagonal * p_ab;
                    contract_k_n<M>(n, mk, pk, k, sk, a, b, a, b, diagonal);
                }
                j[ab] += j_ab;
            }
        }

        // Expand the packed J into the upper triangle from the end.
        // Each destination is at or above its packed source index.
        std::size_t ab = np;
        for (int a = n - 1; a >= 0; --a)
        {
            for (int b = a; b >= 0; --b)
                j[b + a * n] = j[--ab];
        }
        for (int a = 0; a < n; ++a)
        {
            for (int b = 0; b <= a; ++b)
            {
                j[a + b * n] = j[b + a * n];
                if constexpr (M == 1)
                    k[b + a * n] = k[a + b * n] = k[b + a * n] + k[a + b * n];
            }
        }
    }
}

// Accumulate just the (ab|cd) orientation for cd < ab. Interchanging
// pairs gives the transpose of the same operation on P^T. For skew P
// the transposed contribution needs only a subtraction. SIMD regrouping
// is covered by the literal exchange comparison at 2e-10 absolute.
template <bool Skew>
void oriented_exchange(int n, int rank, int ranks, std::span<const double> eri, std::span<const double> bounds,
                       const double* p, const double* pt, double* k, double* kt)
{
    using V = xsimd::batch<double>;
    const auto np = static_cast<std::int64_t>(n) * (n + 1) / 2;
#pragma omp for schedule(static, 4) nowait
    for (std::int64_t ab = rank; ab < np; ab += ranks)
    {
        // An excluded bra pair leaves the whole packed row zero, for both
        // orientations. Keep each surviving row contiguous for SIMD.
        if (!bounds.empty() && bounds[ab] == 0.)
            continue;
        const int a = static_cast<int>((std::sqrt(8.0 * ab + 1) - 1) / 2);
        const int b = static_cast<int>(ab - static_cast<std::int64_t>(a) * (a + 1) / 2);
        const double* const row = eri.data() + ab * (ab + 1) / 2;
        // One pass through (ab|cd) feeds both bra orders and, unless
        // P is skew, both P and P^T. Each output keeps its own d reduction.
        const auto update = [&]<std::size_t N>(std::array<const double*, N> in, std::array<double*, N> out) {
            std::size_t cd = 0;
            for (int c = 0; c <= a; ++c)
            {
                const int stop = c == a ? b : c;
                int d = 0;
                std::array<V, N> sum;
                sum.fill(V(0.));
                for (; d + V::size <= static_cast<std::size_t>(stop); d += V::size, cd += V::size)
                {
                    const V v = V::load_unaligned(row + cd);
                    for (std::size_t t = 0; t < N; ++t)
                    {
                        sum[t] += v * V::load_unaligned(in[t] + d);
                        (V::load_unaligned(out[t] + d) + v * V(in[t][c])).store_unaligned(out[t] + d);
                    }
                }
                std::array<double, N> value;
                for (std::size_t t = 0; t < N; ++t)
                    value[t] = xsimd::reduce_add(sum[t]);
                for (; d < stop; ++d, ++cd)
                {
                    const double v = row[cd];
                    for (std::size_t t = 0; t < N; ++t)
                    {
                        value[t] += v * in[t][d];
                        out[t][d] += v * in[t][c];
                    }
                }
                for (std::size_t t = 0; t < N; ++t)
                {
                    if (c != a)
                        value[t] += row[cd] * in[t][c];
                    out[t][c] += value[t];
                }
                if (c != a)
                    ++cd;
            }
        };
        const auto ia = static_cast<std::ptrdiff_t>(a) * n;
        const auto ib = static_cast<std::ptrdiff_t>(b) * n;
        if constexpr (Skew)
        {
            if (a == b)
                update(std::array{p + ia}, std::array{k + ia});
            else
                update(std::array{p + ib, p + ia}, std::array{k + ia, k + ib});
        }
        else if (a == b)
            update(std::array{p + ia, pt + ia}, std::array{k + ia, kt + ia});
        else
            update(std::array{p + ib, p + ia, pt + ib, pt + ia}, std::array{k + ia, k + ib, kt + ia, kt + ib});
    }
}

void exchange_only(int n, int rank, int ranks, std::span<const double> eri, std::span<const double> bounds, int mk,
                   const double* pk, const double* sk, std::vector<std::vector<double>>& ks)
{
    const auto nn = static_cast<std::size_t>(n) * n;
    for (auto& part : ks)
        part.resize(nn * mk);
    std::vector<double> p(nn);
    std::vector<double> pt(nn);
    for (int t = 0; t < mk; ++t)
    {
        for (std::size_t i = 0; i < nn; ++i)
            pt[i % n * n + i / n] = p[i] = sk[t] * pk[i * mk + t];
        const bool skew = std::equal(p.begin(), p.end(), pt.begin(), [](double x, double y) { return x == -y; });
#pragma omp parallel
        {
            auto& out = ks[omp_get_thread_num()];
            std::vector<double> k(nn);
            std::vector<double> kt;
            if (skew)
                oriented_exchange<true>(n, rank, ranks, eri, bounds, p.data(), nullptr, k.data(), nullptr);
            else
            {
                kt.resize(nn);
                oriented_exchange<false>(n, rank, ranks, eri, bounds, p.data(), pt.data(), k.data(), kt.data());
            }
            for (std::size_t i = 0; i < nn; ++i)
            {
                const auto j = i % n * n + i / n;
                out[i * mk + t] = k[i] + (skew ? -k[j] : kt[j]);
            }
        }
    }
    // Equal pairs occur once, including the diagonal AO boundaries.
    const auto np = static_cast<std::int64_t>(n) * (n + 1) / 2;
#pragma omp parallel for schedule(static, 4)
    for (std::int64_t ab = rank; ab < np; ab += ranks)
    {
        const int a = static_cast<int>((std::sqrt(8.0 * ab + 1) - 1) / 2);
        const int b = static_cast<int>(ab - static_cast<std::int64_t>(a) * (a + 1) / 2);
        contract_k_n<0>(n, mk, pk, ks[omp_get_thread_num()].data(), sk, a, b, a, b, eri[ab * (ab + 1) / 2 + ab]);
    }
}
} // namespace

bool try_contract_dense_cache(int n, int rank, int ranks, std::span<const double> eri, std::span<const double> bounds,
                              int mj, int mk, const double* pj, const double* pk, const double* sk,
                              std::vector<std::vector<double>>& js, std::vector<std::vector<double>>& ks)
{
    if (mj == 0 && mk > 0)
    {
        exchange_only(n, rank, ranks, eri, bounds, mk, pk, sk, ks);
        return true;
    }
    if (mj != 1 || mk == 0)
        return false;

    // Pair interchange gives K^T only for symmetric densities. Keep the
    // interleaved, fully oriented contraction for a mixed batch.
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            const auto ab = static_cast<std::size_t>(a + b * n) * mk;
            const auto ba = static_cast<std::size_t>(b + a * n) * mk;
            if (!std::equal(pk + ab, pk + ab + mk, pk + ba))
            {
                if (mk == 1)
                    return false;
                const auto worker = mk == 2 ? contract_dense<2> : mk == 4 ? contract_dense<4> : contract_dense<0>;
                worker(n, rank, ranks, eri, mk, pj, pk, sk, js, ks);
                return true;
            }
        }
    }
    if (mk == 1)
    {
        contract_dense<1>(n, rank, ranks, eri, mk, pj, pk, sk, js, ks);
        return true;
    }

    // A contiguous panel per exchange lets the SIMD loop fold the eight
    // permutations into four updates and a final transpose. Each pass
    // overwrites J from the same density, independent of the exchange scale.
    const auto nn = static_cast<std::size_t>(n) * n;
    std::vector<double> panel(nn);
    std::vector<std::vector<double>> partial(ks.size());
    for (auto& matrix : ks)
        matrix.resize(nn * mk);
    for (int t = 0; t < mk; ++t)
    {
        for (std::size_t i = 0; i < nn; ++i)
            panel[i] = pk[i * mk + t];
        // A dynamic OpenMP team may shrink between passes.
        for (auto& matrix : js)
            matrix.assign(nn, 0.0);
        for (auto& matrix : partial)
            matrix.clear();
        contract_dense<1>(n, rank, ranks, eri, 1, pj, panel.data(), sk + t, js, partial);
        for (std::size_t tid = 0; tid < ks.size(); ++tid)
        {
            for (std::size_t i = 0; i < partial[tid].size(); ++i)
                ks[tid][i * mk + t] = partial[tid][i];
        }
    }
    return true;
}

} // namespace ATV::cpu::scf::internal::exact_jk_detail
