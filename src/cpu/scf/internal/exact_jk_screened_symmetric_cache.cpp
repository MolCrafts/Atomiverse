// Keep the compact screened traversal separate from the dense hot loop.
#include <algorithm>
#include <cmath>
#include <map>
#include <xsimd/xsimd.hpp>

#include "exact_jk_contraction.h"
#include "exact_jk_symmetric_exchange.h"

#include <omp.h>

namespace ATV::cpu::scf::internal::exact_jk_detail {
namespace {

struct ActivePair {
    int a, b;
    std::size_t row;
};

} // namespace

bool try_contract_screened_symmetric_cache(
    int n, int rank, int ranks, std::span<const double> eri, const double* pj,
    const double* pk, const double* sk, std::vector<std::vector<double>>& js,
    std::vector<std::vector<double>>& ks, std::span<const double> bounds,
    double threshold) {
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < a; ++b)
            if (pk[a + b * n] != pk[b + a * n])
                return false;

    std::vector<ActivePair> active_pairs;
    active_pairs.reserve(bounds.size()
                         - std::count(bounds.begin(), bounds.end(), 0.));
    std::size_t row = 0;
    for (int a = 0; a < n; ++a)
        for (int b = 0; b <= a; ++b, ++row)
            if (bounds[row])
                active_pairs.push_back({a, b, row});

    // Consecutive active partners of c give unit-stride reads of both
    // the packed ERIs and the two density columns.
    struct Run {
        int c, first, last;
        std::size_t base;
    };
    // Share a ket traversal among bra bounds with the same exponent.
    // Rounding the bra bound up to the next power of two can only retain
    // extra zeros relative to visit_quartets, never discard a stored ERI.
    using Vec = xsimd::batch<double>;
    constexpr int width = Vec::size;
    std::map<int, std::vector<Run>> by_exponent;
    for (const auto& pair : active_pairs) {
        int exponent;
        std::frexp(bounds[pair.row], &exponent);
        auto [it, inserted] = by_exponent.try_emplace(exponent);
        if (!inserted)
            continue;
        auto& runs = it->second;
        const double upper = std::ldexp(1., exponent);
        for (const auto& [c, d, cd] : active_pairs) {
            if (upper * bounds[cd] < threshold)
                continue;
            if (runs.empty() || runs.back().c != c || runs.back().last != d)
                runs.push_back({c, d, d, cd - d});
            ++runs.back().last;
        }
        // A gap in this traversal is guaranteed zero in the S8 cache.
        // Borrow just enough of a gap to replace a scalar tail with one
        // SIMD batch. Never cross the diagonal or visit a slot twice.
        int previous = -1, occupied = 0;
        for (std::size_t i = 0; i < runs.size(); ++i) {
            auto& run = runs[i];
            const int limit = i + 1 < runs.size() && runs[i + 1].c == run.c
                                  ? runs[i + 1].first
                                  : run.c;
            const int left = run.first - (previous == run.c ? occupied : 0);
            const int end = std::min(run.last, run.c);
            const int tail = (end - run.first) % width;
            if (tail && width - tail <= limit - end + left) {
                const int extra = std::min(width - tail, limit - end);
                run.last += extra;
                run.first -= width - tail - extra;
            }
            previous = run.c;
            occupied = run.last;
        }
    }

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

    // Apply the exchange prefactor once per density entry, as in the
    // direct worker, instead of once per integral.
    std::vector<double> exchange(nn);
    std::transform(pk, pk + nn, exchange.begin(),
                   [scale = sk[0]](double x) { return scale * x; });

    const auto end = static_cast<std::int64_t>(active_pairs.size());
#pragma omp parallel
    {
        int tid = 0;
        tid = omp_get_thread_num();
        js[tid].assign(nn, 0.0);
        double* const j = js[tid].data();
        ks[tid].assign(nn, 0.0);
        double* const k = ks[tid].data();
#pragma omp for schedule(static, 4) nowait
        for (std::int64_t i = 0; i < end; ++i) {
            const auto& [a, b, ab] = active_pairs[i];
            // MPI distributes the original S8 rows.
            if (ranks > 1 && ab % ranks != static_cast<std::size_t>(rank))
                continue;
            const double* const row = eri.data() + ab * (ab + 1) / 2;
            int exponent;
            std::frexp(bounds[ab], &exponent);
            const auto& runs = by_exponent.at(exponent);
            const double p_ab = p[ab];
            double j_ab = 0.0;
            double* const ka = k + a * n;
            double* const kb = k + b * n;
            const double* const pa = exchange.data() + a * n;
            const double* const pb = exchange.data() + b * n;
            // Lane reductions regroup sums within the literal J/K test's
            // 2e-10 absolute tolerance. Dispatch equal bra indices once.
            const auto contract = [&]<bool distinct>() {
                Vec vj(0.);
                for (const auto& [c, first, last, base] : runs) {
                    if (base + first >= ab)
                        break;
                    const int stop = c == a ? std::min(last, b) : last;
                    double ac = 0., bc = 0.;
                    // Accumulate one pair ordering. The transpose is folded
                    // once per thread below. A diagonal cd has only one ordering.
                    int d = first;
                    const int end_d = std::min(stop, c);
                    if (end_d - d >= width) {
                        Vec vac(0.), vbc(0.);
                        for (; d + width <= end_d; d += width) {
                            const auto cd = base + d;
                            const auto v = Vec::load_unaligned(row + cd);
                            vj += v * Vec::load_unaligned(p.data() + cd);
                            (Vec::load_unaligned(j + cd) + v * p_ab)
                                .store_unaligned(j + cd);
                            vac += v * Vec::load_unaligned(pb + d);
                            (Vec::load_unaligned(ka + d) + v * pb[c])
                                .store_unaligned(ka + d);
                            if constexpr (distinct) {
                                vbc += v * Vec::load_unaligned(pa + d);
                                (Vec::load_unaligned(kb + d) + v * pa[c])
                                    .store_unaligned(kb + d);
                            }
                        }
                        ac = xsimd::reduce_add(vac);
                        if constexpr (distinct)
                            bc = xsimd::reduce_add(vbc);
                    }
                    for (; d < end_d; ++d) {
                        const auto cd = base + d;
                        const double v = row[cd];
                        j_ab += v * p[cd];
                        j[cd] += v * p_ab;
                        ac += v * pb[d];
                        ka[d] += v * pb[c];
                        if constexpr (distinct) {
                            bc += v * pa[d];
                            kb[d] += v * pa[c];
                        }
                    }
                    if (stop > c) {
                        const auto cd = base + c;
                        const double v = row[cd];
                        j_ab += v * p[cd];
                        j[cd] += v * p_ab;
                        ac += v * pb[c];
                        if constexpr (distinct)
                            bc += v * pa[c];
                    }
                    ka[c] += ac;
                    if constexpr (distinct)
                        kb[c] += bc;
                }
                j_ab += xsimd::reduce_add(vj);
            };
            if (a == b)
                contract.template operator()<false>();
            else
                contract.template operator()<true>();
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
