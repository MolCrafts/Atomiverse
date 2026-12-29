/// @brief Pair density of Neese, Wennmohs and Hansen, JCP 130, 114108 (2009).
#include "atomiverse/cpu/scf/internal/cc_pair_domains.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <omp.h>
#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf::internal
{
CcPairDomains::CcPairDomains(const Doubles& mp2, double threshold) : nv_(static_cast<int>(mp2.shape(2))), workers_(1)
{
    const auto no = mp2.shape(0);
    const auto nv = mp2.shape(2);
    if (!std::isfinite(threshold) || threshold < 0 || mp2.shape(1) != no || mp2.shape(3) != nv)
        throw std::invalid_argument("PNO: expected a finite nonnegative threshold and square pair blocks");
    if (!std::ranges::all_of(mp2, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("PNO: nonfinite MP2 amplitudes");
    xt::xtensor<double, 2> density({nv, nv});
    xt::xtensor<double, 2> spin({nv, nv});
    using linalg::internal::gemm;
    for (std::size_t i = 0; i < no; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            Pair pair{i, j, orbitals_.size(), nv_};
            if (threshold > 0 && nv > 0)
            {
                for (std::size_t a = 0; a < nv; ++a)
                {
                    for (std::size_t b = 0; b < nv; ++b)
                        spin(a, b) = 2 * mp2(i, j, a, b) - mp2(i, j, b, a);
                }
                // BLAS reads row-major M and B transposed. G = (MᵀB + MBᵀ)/(1+δij).
                const auto* m = &mp2(i, j, 0, 0);
                const double scale = i == j ? 0.5 : 1.;
                gemm('N', 'T', nv_, nv_, nv_, scale, spin.data(), nv_, m, nv_, 0., density.data(), nv_);
                gemm('T', 'N', nv_, nv_, nv_, scale, spin.data(), nv_, m, nv_, 1., density.data(), nv_);
                auto [w, u] = xt::linalg::eigh(density);
                pair.rank = static_cast<int>(
                    std::count_if(w.begin(), w.end(), [threshold](double x) { return x > threshold; }));
                if (pair.rank < nv_)
                {
                    for (int k = nv_ - pair.rank; k < nv_; ++k)
                    {
                        for (int a = 0; a < nv_; ++a)
                            orbitals_.push_back(u(a, k));
                    }
                }
            }
            ranks_.push_back(pair.rank);
            pairs_.push_back(pair);
        }
    }
    // Adjacent ranks use the same GEMM dimensions. Interleave work across threads.
    std::ranges::sort(pairs_, {}, &Pair::rank);
    workers_ = std::max(1, std::min(omp_get_max_threads(), static_cast<int>(pairs_.size())));
    scratch_.resize(2 * nv * nv * workers_);
}

void CcPairDomains::project(Doubles& x)
{
    const auto nv = x.shape(2);
    if (nv == 0)
        return;
    using linalg::internal::gemm;
#pragma omp parallel for schedule(static, 1) num_threads(workers_)
    for (const auto& pair : pairs_)
    {
        const auto [i, j, offset, r] = pair;
        double* block = &x(i, j, 0, 0);
        if (r == 0)
        {
            std::fill_n(block, nv * nv, 0.);
        }
        else if (r < nv_)
        {
            // U is column-major. Compress Xᵀ to Uᵀ Xᵀ U, then lift back.
            const double* u = orbitals_.data() + offset;
            double* panel = scratch_.data() + 2 * nv * nv * omp_get_thread_num();
            double* small = panel + nv * nv;
            gemm('N', 'N', nv_, r, nv_, 1., block, nv_, u, nv_, 0., panel, nv_);
            gemm('T', 'N', r, r, nv_, 1., u, nv_, panel, nv_, 0., small, r);
            gemm('N', 'N', nv_, r, r, 1., u, nv_, small, r, 0., panel, nv_);
            gemm('N', 'T', nv_, nv_, r, 1., panel, nv_, u, nv_, 0., block, nv_);
        }
        for (std::size_t a = 0; a < nv; ++a)
        {
            for (std::size_t b = 0; b < (i == j ? a : nv); ++b)
                x(j, i, b, a) = x(i, j, a, b);
        }
    }
}

double CcPairDomains::update(const Doubles& current, const Doubles& denominator, Doubles& proposal)
{
    // Projection and elementwise division by D do not commute. Project the
    // physical residual before applying the inverse denominator, then project again.
    for (std::size_t k = 0; k < current.size(); ++k)
        proposal.data()[k] = denominator.data()[k] * (proposal.data()[k] - current.data()[k]);
    project(proposal);
    double largest = 0;
    for (std::size_t k = 0; k < current.size(); ++k)
    {
        largest = std::max(largest, std::abs(proposal.data()[k]));
        proposal.data()[k] /= denominator.data()[k];
    }
    project(proposal);
    for (std::size_t k = 0; k < current.size(); ++k)
        proposal.data()[k] += current.data()[k];
    return largest;
}
} // namespace ATV::cpu::scf::internal
