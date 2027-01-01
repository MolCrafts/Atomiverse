#pragma once

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "gfn1_geometry.h"
#include "gfn1_mixing.h"
#include <algorithm>
#include <numbers>
#include <numeric>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{

// Early SCC charge estimates only. Keep the full electrostatic shifts.
// Separate fragments share a global filling. Overlapping domains use
// neutral populations until the full molecular refinement.
class Gfn1Predictor
{
  public:
    void resize(int n)
    {
        cuts_.reserve(n + 1);
        domains_.reserve(n / 96 + 1);
        order_.resize(n);
        work_.resize(3 + 5 * n);
        sorted_.resize({static_cast<std::size_t>(n)});
    }

    void start(const Gfn1System& sys, int budget, int solvent_band = 0)
    {
        const int n = sys.n_ao;
        domains_.clear();
        cuts_.clear();
        cuts_.push_back(0);
        int last = 0;
        for (int a = 0; a < sys.n_at; ++a)
        {
            const int begin = sys.sh[sys.atom_sh0[a]].ao0;
            const int end = a + 1 == sys.n_at ? n : sys.sh[sys.atom_sh0[a + 1]].ao0;
            for (int j = begin; j < end; ++j)
            {
                for (int i = n - 1; i > last && i > j; --i)
                {
                    if (std::abs(sys.S(i, j)) > 0.01)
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
        if (!active() && solvent_band > 0 && !sys.unpaired && budget >= 2 * gfn1_max_history)
            partition(sys, solvent_band);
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
        if (!domains_.empty())
        {
            local_density(overlap, h, energies, p, scratch);
            return;
        }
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
    // Divide-and-conquer density estimate for a narrow overlap band. Each
    // atom belongs to one core. Include at least the full overlap support
    // on either side to insulate its populations from the artificial ends.
    struct Domain
    {
        int first, size, core, columns, electrons;
    };
    std::vector<Domain> domains_;

    void partition(const Gfn1System& sys, int band)
    {
        const int n = sys.n_ao;
        const int width = std::max(96, band);
        if (width > n / 6)
            return;
        const auto offset = [&](int atom) { return atom == sys.n_at ? n : sys.sh[sys.atom_sh0[atom]].ao0; };
        double cost = 0;
        int total = 0;
        for (int first = 0; first < sys.n_at;)
        {
            int last = first;
            while (last < sys.n_at && offset(last) - offset(first) < width)
                total += sys.el[last++]->n_val;
            int lo = first;
            int hi = last;
            while (lo > 0 && offset(first) - offset(lo) < width)
                --lo;
            while (hi < sys.n_at && offset(hi) - offset(last) < width)
                ++hi;
            int electrons = 0;
            for (int a = lo; a < hi; ++a)
                electrons += sys.el[a]->n_val;
            const int size = offset(hi) - offset(lo);
            domains_.push_back({offset(lo), size, offset(first), offset(last) - offset(first), electrons});
            cost += static_cast<double>(size) * size * size;
            first = last;
        }
        // The domain solves need two local matrices plus eigensolver work.
        // Bound total cubic work by one tenth of a dense diagonalization.
        if (total == 2 * sys.n_occ && cost * 10 < static_cast<double>(n) * n * n)
            remaining_ = gfn1_max_history;
    }

    void local_density(const linalg::RealMatrix& overlap, const linalg::RealMatrix& h, linalg::RealVector& energies,
                       linalg::RealMatrix& p, linalg::RealMatrix& scratch)
    {
        const int type = 1;
        const int n = static_cast<int>(energies.size());
        const int liw = static_cast<int>(work_.size());
        p.fill(0.);
        for (const auto& domain : domains_)
        {
            const int m = domain.size;
            const int first = domain.first;
            auto* c = scratch.data();
            auto* s = c + m * m;
            auto* work = s + m * m;
            const int lw = n * n - 2 * m * m;
            for (int j = 0; j < m; ++j)
            {
                std::copy_n(&overlap(first, first + j), m, s + j * m);
                std::copy_n(&h(first, first + j), m, c + j * m);
            }
            int info = 0;
            dsygvd_(&type, "V", "L", &m, c, &m, s, &m, energies.data(), work, &lw, work_.data(), &liw, &info);
            if (info)
                throw std::runtime_error("GFN1: domain predictor diagonalization failed");
            const int occupied = (domain.electrons + 1) / 2;
            if (domain.electrons % 2)
            {
                for (int i = 0; i < m; ++i)
                    c[(occupied - 1) * m + i] /= std::numbers::sqrt2;
            }
            // Only core columns contribute to the subsequent Mulliken sums.
            linalg::internal::gemm('N', 'T', m, domain.columns, occupied, 2., c, m, c + (domain.core - first), m, 0.,
                                   &p(first, domain.core), n);
        }
    }

    int remaining_ = 0;
    std::vector<int> cuts_, order_, work_;
    linalg::RealVector sorted_;
};
} // namespace ATV::cpu::semiempirical::internal
