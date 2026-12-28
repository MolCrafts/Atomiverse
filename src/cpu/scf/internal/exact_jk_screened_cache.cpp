// Compile the fixed-lane cache worker separately to preserve inlining in
// the general cached and streamed contractions.
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "exact_jk_contraction.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <omp.h>

namespace ATV::cpu::scf::internal::exact_jk_detail {
namespace {
template <int K>
void contract_screened_rows(int n, int rank, int ranks, const double* eri,
                            const double* bounds, const double* pj, double* jt,
                            const double* pk, double* kt, const double* sk) {
#pragma omp for schedule(dynamic, 4)
    for (std::int64_t ab = rank;
         ab < static_cast<std::int64_t>(n) * (n + 1) / 2; ab += ranks) {
        if (!bounds[ab])
            continue;
        const int a = static_cast<int>((std::sqrt(8.0 * ab + 1) - 1) / 2);
        const int b = ab - static_cast<std::int64_t>(a) * (a + 1) / 2;
        const double* row = eri + ab * (ab + 1) / 2;
        std::size_t cd = 0;
        for (int c = 0; c <= a; ++c)
            for (int d = 0; d <= (c == a ? b : c); ++d, ++cd) {
                const double v = row[cd];
                if (v == 0.0)
                    continue;
                contract_j_n<1>(n, 1, pj, jt, a, b, c, d, v);
                contract_k_n<K>(n, K, pk, kt, sk, a, b, c, d, v);
            }
    }
}

} // namespace
} // namespace ATV::cpu::scf::internal::exact_jk_detail

namespace ATV::cpu::scf::internal {
bool ExactJK::ScreenedCache::contract(int n, int rank, int ranks,
                                      std::span<const double> eri, int mj,
                                      int mk, const double* pj,
                                      const double* pk, const double* sk,
                                      std::vector<std::vector<double>>& js,
                                      std::vector<std::vector<double>>& ks) {
    using exact_jk_detail::contract_screened_rows;
    if (bounds.empty() || mj != 1 || (mk != 1 && mk != 2 && mk != 4))
        return false;
    // The SIMD worker skips inactive rows and also whole ket runs
    // rejected by the product bound. Row counts alone miss those savings.
    if (mk == 1 && contract_symmetric(n, rank, ranks, eri, pj, pk, sk, js, ks))
        return true;

    // Split interleaved symmetric exchange densities into contiguous panels
    // for the screened SIMD worker. Each pass overwrites the same J from pj.
    // Keep the original density separate from the scaled exchange scratch
    // because equal pairs use the unscaled density.
    if (mk > 1 && ks.size() <= partial.size()) {
        const auto nn = static_cast<std::size_t>(n) * n;
        for (int t = 0; t < mk; ++t) {
            // A smaller OpenMP team must not contribute stale matrices.
            for (auto& matrix : partial)
                matrix.clear();
            for (std::size_t i = 0; i < nn; ++i)
                panel[i] = pk[i * mk + t];
            if (!contract_symmetric(n, rank, ranks, eri, pj, panel.data(),
                                    sk + t, js, partial))
                break;
            for (std::size_t tid = 0; tid < ks.size(); ++tid) {
                if (t == 0)
                    ks[tid].resize(nn * mk);
                if (partial[tid].empty())
                    continue;
                for (std::size_t i = 0; i < nn; ++i)
                    ks[tid][i * mk + t] = partial[tid][i];
            }
            if (t + 1 == mk)
                return true;
        }
    }

    // Other workers skip only whole rows.
    if (skipped < eri.size() - skipped)
        return false;

    using Worker = decltype(&contract_screened_rows<1>);
    const Worker worker = mk == 1   ? contract_screened_rows<1>
                          : mk == 2 ? contract_screened_rows<2>
                                    : contract_screened_rows<4>;
    const std::size_t nn = static_cast<std::size_t>(n) * n;
#pragma omp parallel
    {
        int tid = 0;
        tid = omp_get_thread_num();
        js[tid].assign(nn, 0.0);
        ks[tid].assign(nn * mk, 0.0);
        worker(n, rank, ranks, eri.data(), bounds.data(), pj, js[tid].data(),
               pk, ks[tid].data(), sk);
    }
    return true;
}

} // namespace ATV::cpu::scf::internal
