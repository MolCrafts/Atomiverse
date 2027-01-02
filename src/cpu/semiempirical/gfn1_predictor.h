#pragma once

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "gfn1_geometry.h"
#include "gfn1_mixing.h"
#include <algorithm>
#include <numeric>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{

// Early SCC charge estimates only. Keep the full electrostatic shifts and
// a single global filling, but omit weak overlap across atom boundaries.
class Gfn1Predictor
{
  public:
    void resize(int n)
    {
        cuts_.reserve(n + 1);
        order_.resize(n);
        work_.resize(3 + 5 * n);
        sorted_.resize({static_cast<std::size_t>(n)});
    }

    void start(const Gfn1System& sys, int budget)
    {
        const int n = sys.n_ao;
        cuts_.clear();
        cuts_.push_back(0);
        int last = 0;
        for (int a = 0; a < sys.n_at; ++a)
        {
            const int begin = sys.sh[sys.atom_sh0[a]].ao0;
            const int end = a + 1 == sys.n_at ? n : sys.sh[sys.atom_sh0[a + 1]].ao0;
            for (int j = begin; j < end; ++j)
            {
                double weight = 0;
                for (int i = n - 1; i > last && i >= end; --i)
                {
                    const double overlap = sys.S(i, j);
                    weight += overlap * overlap;
                    if (weight > gfn1_predictor_tail_weight)
                    {
                        last = i;
                        break;
                    }
                }
            }
            if (last < end)
                cuts_.push_back(end);
        }
        // Reserve at least half the iterations for full-system refinement.
        // Bound block work by a quarter of the dense cubic cost, and fit
        // LAPACK workspace in the unused full density matrix.
        remaining_ = std::min(budget / 2, gfn1_max_history);
        for (std::size_t b = 1; b < cuts_.size(); ++b)
        {
            const int m = cuts_[b] - cuts_[b - 1];
            if (m > n / 2 || 1 + 6 * m + 2 * m * m > n * n)
                remaining_ = 0;
        }
    }

    [[nodiscard]] bool active() const { return remaining_ > 0; }

    void advance(double residual)
    {
        --remaining_;
        if (residual < 1e-9)
            remaining_ = 0;
    }

    void density(const linalg::RealMatrix& overlap, linalg::RealMatrix& h, linalg::RealVector& energies,
                 Gfn1Filling& filling, linalg::RealMatrix& p, linalg::RealMatrix& scratch)
    {
        const int n = static_cast<int>(energies.size());
        const int type = 1;
        const int lw = n * n;
        const int liw = static_cast<int>(work_.size());
        for (std::size_t b = 1; b < cuts_.size(); ++b)
        {
            const int first = cuts_[b - 1];
            const int m = cuts_[b] - first;
            for (int j = first; j < first + m; ++j)
                std::copy_n(&overlap(first, j), m, &scratch(first, j));
            int info = 0;
            dsygvd_(&type, "V", "L", &m, &h(first, first), &n, &scratch(first, first), &n, energies.data() + first,
                    p.data(), &lw, work_.data(), &liw, &info);
            if (info)
                throw std::runtime_error("GFN1: predictor diagonalization failed");
        }
        for (double e : energies)
        {
            if (!std::isfinite(e))
                throw std::runtime_error("GFN1: nonfinite predictor spectrum");
        }
        std::iota(order_.begin(), order_.end(), 0);
        std::ranges::sort(order_, [&](int a, int b) { return energies[a] < energies[b]; });
        for (int j = 0; j < n; ++j)
            sorted_[j] = energies[order_[j]];
        filling.fill(sorted_);
        // Undo the global sort for the weights. P is block diagonal even
        // when adjacent levels in energy belong to different blocks.
        for (int j = 0; j < n; ++j)
            energies[order_[j]] = std::sqrt(filling.occupations()[j]);
        p.fill(0.);
        for (std::size_t b = 1; b < cuts_.size(); ++b)
        {
            const int first = cuts_[b - 1];
            const int m = cuts_[b] - first;
            for (int j = first; j < first + m; ++j)
            {
                for (int i = first; i < first + m; ++i)
                    h(i, j) *= energies[j];
            }
            linalg::internal::syrk_lower('N', m, m, 1., &h(first, first), n, 0., &p(first, first), n);
            for (int j = first; j < first + m; ++j)
            {
                for (int i = j + 1; i < first + m; ++i)
                    p(j, i) = p(i, j);
            }
        }
    }

  private:
    int remaining_ = 0;
    std::vector<int> cuts_, order_, work_;
    linalg::RealVector sorted_;
};
} // namespace ATV::cpu::semiempirical::internal
