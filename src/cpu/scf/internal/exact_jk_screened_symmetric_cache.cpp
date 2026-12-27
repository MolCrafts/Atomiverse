// Keep the compact screened traversal separate from the dense hot loop.
#include <algorithm>

#include "exact_jk_contraction.h"
#include "exact_jk_symmetric_exchange.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu::scf::internal::exact_jk_detail {
namespace {

struct ActivePair {
    int a, b;
    std::size_t row;
};

} // namespace

bool try_contract_screened_symmetric_cache(
    int n, int rank, int ranks, const std::vector<double>& eri,
    const double* pj, const double* pk, const double* sk,
    std::vector<std::vector<double>>& js, std::vector<std::vector<double>>& ks,
    std::span<const std::uint8_t> active_rows) {
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < a; ++b)
            if (pk[a + b * n] != pk[b + a * n])
                return false;

    std::vector<ActivePair> active_pairs;
    active_pairs.reserve(
        std::count(active_rows.begin(), active_rows.end(), std::uint8_t{1}));
    std::size_t row = 0;
    for (int a = 0; a < n; ++a)
        for (int b = 0; b <= a; ++b, ++row)
            if (active_rows[row])
                active_pairs.push_back({a, b, row});

    const auto nn = static_cast<std::size_t>(n) * n;
    const auto np = static_cast<std::size_t>(n) * (n + 1) / 2;
    // Fold both orientations even when the Coulomb density is nonsymmetric.
    std::vector<double> p(np);
    std::size_t index = 0;
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < a; ++b, ++index)
            p[index] = pj[a + b * n] + pj[b + a * n];
        p[index++] = pj[a + a * n];
    }

    const auto end = static_cast<std::int64_t>(active_pairs.size());
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        js[tid].assign(nn, 0.0);
        double* const j = js[tid].data();
        ks[tid].assign(nn, 0.0);
        double* const k = ks[tid].data();
#ifdef _OPENMP
#pragma omp for schedule(static, 4) nowait
#endif
        for (std::int64_t i = 0; i < end; ++i) {
            const auto& [a, b, ab] = active_pairs[i];
            // MPI distributes the original S8 rows.
            if (ranks > 1 && ab % ranks != static_cast<std::size_t>(rank))
                continue;
            const double* const row = eri.data() + ab * (ab + 1) / 2;
            const double p_ab = p[ab];
            double j_ab = 0.0;
            for (std::int64_t t = 0; t < i; ++t) {
                const auto& inner = active_pairs[t];
                const auto cd = inner.row;
                const double v = row[cd];
                if (v == 0.0)
                    continue;
                j_ab += v * p[cd];
                j[cd] += v * p_ab;
                // Accumulate one pair ordering into columns a and b.
                // The other ordering contributes its transpose because
                // pk is symmetric. Fold once per thread after the walk.
                const int c = inner.a, d = inner.b;
                const double w = v * sk[0];
                k[c + a * n] += w * pk[d + b * n];
                if (a != b)
                    k[c + b * n] += w * pk[d + a * n];
                if (c != d) {
                    k[d + a * n] += w * pk[c + b * n];
                    if (a != b)
                        k[d + b * n] += w * pk[c + a * n];
                }
            }
            const double diagonal = row[ab];
            if (diagonal != 0.0)
                j_ab += diagonal * p_ab;
            j[ab] += j_ab;
        }

        for (int a = 0; a < n; ++a)
            for (int b = 0; b <= a; ++b)
                k[a + b * n] += k[b + a * n];

        // Equal pairs have no distinct transpose partner. Assign them
        // to the same worker as their row in the first pass.
#ifdef _OPENMP
#pragma omp for schedule(static, 4) nowait
#endif
        for (std::int64_t i = 0; i < end; ++i) {
            const auto& [a, b, ab] = active_pairs[i];
            if (ranks > 1 && ab % ranks != static_cast<std::size_t>(rank))
                continue;
            const double diagonal = eri[ab * (ab + 1) / 2 + ab];
            if (diagonal != 0.0)
                exchange_same_pair(n, pk, k, diagonal * sk[0], a, b);
        }

        // Expand the packed J into the upper triangle from the end.
        // Each destination is at or above its packed source index.
        std::size_t ab = np;
        for (int a = n - 1; a >= 0; --a)
            for (int b = a; b >= 0; --b)
                j[b + a * n] = j[--ab];
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < a; ++b) {
                j[a + b * n] = j[b + a * n];
                k[b + a * n] = k[a + b * n];
            }
    }
    return true;
}

} // namespace ATV::cpu::scf::internal::exact_jk_detail
