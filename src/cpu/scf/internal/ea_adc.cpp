#include "atomiverse/cpu/scf/internal/ea_adc.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf::internal
{
using linalg::internal::gemm;

EaAdc::EaAdc(const Tensor& g, const Tensor& t, const xt::xtensor<double, 1>& eps)
    : o_(static_cast<int>(t.shape(0))), v_(static_cast<int>(t.shape(2))), n_(o_ * v_ * v_),
      singles_(xt::zeros<double>({v_, v_})), coupling_(xt::empty<double>({n_, v_})),
      occupied_(xt::empty<double>({o_, v_ + n_})), virtual_(xt::eye<double>(v_)), diagonal_(v_ + n_)
{
    const int o = o_;
    const int v = v_;
    // The intermediates and the transition moments share the spin-adapted
    // doubles A_ijac = 2 t_ijac - t_jiac. Contract one i at a time to keep the
    // scratch proportional to o v^2.
    Matrix aij = xt::empty<double>({v, o * v});
    Matrix tij = xt::empty<double>({v, o * v});
    Matrix eri = xt::empty<double>({v, o * v});
    Matrix delta = xt::zeros<double>({v, v});
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int c = 0; c < v; ++c)
                {
                    int k = j * v + c;
                    tij(a, k) = t(i, j, a, c);
                    aij(a, k) = 2 * t(i, j, a, c) - t(j, i, a, c);
                    eri(a, k) = g(o + c, j, a, i);
                }
            }
        }
        // Row-major panels are transposed as seen by BLAS.
        gemm('T', 'N', v, v, o * v, -0.5, eri.data(), o * v, aij.data(), o * v, 1, delta.data(), v);
        gemm('T', 'N', v, v, o * v, -0.5, tij.data(), o * v, aij.data(), o * v, 1, virtual_.data(), v);
    }
    for (int a = 0; a < v; ++a)
    {
        for (int b = 0; b < v; ++b)
            singles_(a, b) = delta(a, b) + delta(b, a);
        singles_(a, a) += eps(o + a);
        diagonal_[a] = singles_(a, a);
    }

    // S = (I+P)/2 + sqrt(3)(I-P)/2, where P exchanges the particles.
    // Pack S B for the operator and -t S for the occupied transition.
    // radc_ea.get_trans_moments_orbital adds the antisymmetric part
    // to -t before normalization, giving -t G S^-1 = -t S.
    const double minus = (1 - std::numbers::sqrt3) / 2;
    for (int i = 0; i < o; ++i)
    {
        for (int b = 0; b < v; ++b)
        {
            for (int c = 0; c < v; ++c)
            {
                const int r = (i * v + b) * v + c;
                diagonal_[v + r] = eps(o + b) + eps(o + c) - eps(i);
                for (int a = 0; a < v; ++a)
                    coupling_(r, a) = (1 - minus) * g(o + a, o + b, c, i) + minus * g(o + a, o + c, b, i);
                for (int j = 0; j < o; ++j)
                    occupied_(j, v + r) = -(1 - minus) * t(j, i, b, c) - minus * t(j, i, c, b);
            }
        }
    }
    // radc_amplitudes.compute_amplitudes: -t1^(2), using simultaneous
    // exchange of the two occupied and two virtual indices of t2.
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            double numerator = 0;
            for (int k = 0; k < o; ++k)
            {
                for (int c = 0; c < v; ++c)
                {
                    for (int d = 0; d < v; ++d)
                        numerator += g(o + a, o + c, d, k) * (2 * t(i, k, c, d) - t(k, i, c, d));
                    for (int l = 0; l < o; ++l)
                        numerator -= g(k, i, c, l) * (2 * t(k, l, a, c) - t(l, k, a, c));
                }
            }
            occupied_(i, a) = numerator / (eps(o + a) - eps(i));
        }
    }
}

void EaAdc::apply(const double* x, double* y, int count) const
{
    const int d = v_ + n_;
    gemm('N', 'N', v_, count, v_, 1, singles_.data(), v_, x, d, 0, y, d);
    gemm('N', 'N', v_, count, n_, 1, coupling_.data(), v_, x + v_, d, 1, y, d);
    gemm('T', 'N', n_, count, v_, 1, coupling_.data(), v_, x, d, 0, y + v_, d);
    for (int k = 0; k < count; ++k)
    {
        for (int i = v_; i < d; ++i)
            y[k * static_cast<std::size_t>(d) + i] += diagonal_[i] * x[k * static_cast<std::size_t>(d) + i];
    }
}

std::vector<double> EaAdc::strengths(const Matrix& vectors) const { return ea_strengths(occupied_, virtual_, vectors); }

std::vector<double> ea_strengths(const EaAdc::Matrix& occupied, const EaAdc::Matrix& particles,
                                 const EaAdc::Matrix& vectors)
{
    using Matrix = EaAdc::Matrix;
    const int count = static_cast<int>(vectors.shape(0));
    const int d = static_cast<int>(vectors.shape(1));
    const int o = static_cast<int>(occupied.shape(0));
    const int v = static_cast<int>(particles.shape(0));
    Matrix x = xt::empty<double>({count, o + v});
    gemm('T', 'N', o, count, d, 1, occupied.data(), d, vectors.data(), d, 0, x.data(), o + v);
    gemm('T', 'N', v, count, v, 1, particles.data(), v, vectors.data(), d, 0, x.data() + o, o + v);
    std::vector<double> result(count);
    for (int k = 0; k < count; ++k)
    {
        for (int p = 0; p < o + v; ++p)
            result[k] += 2 * x(k, p) * x(k, p);
    }
    return result;
}

EAADC2Result EaAdc::solve_dense_(int count) const
{
    const int d = v_ + n_;
    Matrix h = xt::zeros<double>({d, d});
    xt::view(h, xt::range(0, v_), xt::range(0, v_)) = singles_;
    xt::view(h, xt::range(v_, d), xt::range(0, v_)) = coupling_;
    for (int i = v_; i < d; ++i)
        h(i, i) = diagonal_[i];
    auto [e, u] = xt::linalg::eigh(h, 'L');
    const Matrix roots = xt::transpose(xt::view(u, xt::all(), xt::range(0, count)));
    EAADC2Result out;
    for (int k = 0; k < count; ++k)
        out.energy_ev.push_back(e(k) * units::kHartreeInEv);
    out.spec_factor = strengths(roots);
    return out;
}

namespace
{
/// Orthonormal rows [0, size) of the block Davidson iteration. Rows
/// [0, cached) have their operator image.
struct Trials
{
    using Matrix = EaAdc::Matrix;

    Trials(int limit, int length)
        : basis(xt::zeros<double>({limit, length})), image(xt::empty<double>({limit, length})), overlap(limit),
          d(length)
    {
    }

    /// Keep only the Ritz vectors.
    void restart(const Matrix& roots)
    {
        size = static_cast<int>(roots.shape(0));
        cached = 0;
        xt::view(basis, xt::range(0, size), xt::all()) = roots;
    }

    /// Orthonormalize the row after the last one and keep it, unless it depends
    /// on the others.
    void admit()
    {
        // Reproject twice before admitting a nearly dependent direction.
        auto* row = &basis(size, 0);
        for (int pass = 0; pass < 2; ++pass)
        {
            gemm('T', 'N', size, 1, d, 1, basis.data(), d, row, d, 0, overlap.data(), size);
            gemm('N', 'N', d, 1, size, -1, basis.data(), d, overlap.data(), size, 1, row, d);
        }
        const double length = std::sqrt(std::inner_product(row, row + d, row, 0.0));
        if (length < 1e-14)
            return;
        for (int i = 0; i < d; ++i)
            row[i] /= length;
        ++size;
    }

    Matrix basis;
    Matrix image;
    std::vector<double> overlap;
    int d;
    int size = 0;
    int cached = 0;
};
} // namespace

std::vector<int> EaAdc::low_doubles_(double cutoff, int count) const
{
    std::vector<int> low;
    for (int i = v_; i < v_ + n_ && static_cast<int>(low.size()) < count; ++i)
    {
        if (diagonal_[i] < cutoff)
            low.push_back(i);
    }
    return low;
}

EaAdc::Matrix EaAdc::shifted_schur_(double shift, double cutoff, int size, Matrix& scaled) const
{
    Matrix h = xt::zeros<double>({size, size});
    xt::view(h, xt::range(0, v_), xt::range(0, v_)) = singles_;
    scaled = xt::empty<double>({n_, v_});
    int next = v_;
    for (int i = v_; i < v_ + n_; ++i)
    {
        const double gap = diagonal_[i] - shift;
        if (diagonal_[i] < cutoff)
        {
            h(next, next) = diagonal_[i];
            xt::view(h, next++, xt::range(0, v_)) = xt::view(coupling_, i - v_, xt::all());
            xt::view(scaled, i - v_, xt::all()) = 0;
        }
        else
        {
            for (int a = 0; a < v_; ++a)
                scaled(i - v_, a) = coupling_(i - v_, a) / gap;
        }
    }
    gemm('N', 'T', v_, v_, n_, -1, coupling_.data(), v_, scaled.data(), v_, 1, h.data(), size);
    return h;
}

EAADC2Result EaAdc::solve(int count) const
{
    const int d = v_ + n_;
    if (count < 1 || count > d)
        throw std::invalid_argument("EA-ADC root count outside the attachment space");
    const int limit = static_cast<int>(std::min<long long>(d, std::max(48LL, 8LL * count)));
    if (limit == d)
        return solve_dense_(count);

    EAADC2Result out;
    out.energy_ev.resize(count);
    Matrix roots = xt::empty<double>({count, d});
    Matrix residual = xt::empty<double>({count, d});
    // Start block Davidson with the lowest diagonals from both sectors.
    std::vector<int> order(d);
    std::iota(order.begin(), order.end(), 0);
    Trials trials(limit, d);
    trials.size = 2 * count;
    std::partial_sort(order.begin(), order.begin() + trials.size, order.end(),
                      [&](int i, int j) { return diagonal_[i] < diagonal_[j]; });
    for (int i = 0; i < trials.size; ++i)
        trials.basis(i, order[i]) = 1;
    // Replace each residual by its preconditioned direction. True when every
    // root had converged before.
    const auto expand = [&](const auto& e) {
        bool converged = true;
        for (int k = 0; k < count; ++k)
        {
            out.energy_ev[k] = e(k) * units::kHartreeInEv;
            double norm = 0;
            for (int i = 0; i < d; ++i)
            {
                const double r = residual(k, i) - e(k) * roots(k, i);
                norm += r * r;
                const double gap = diagonal_[i] - e(k);
                trials.basis(trials.size, i) = std::abs(gap) > 1e-12 ? r / gap : r;
            }
            if (norm <= 1e-24)
                continue;
            converged = false;
            trials.admit();
        }
        return converged;
    };
    for (int cycle = 0; cycle < 150; ++cycle)
    {
        const int m = trials.size;
        apply(&trials.basis(trials.cached, 0), &trials.image(trials.cached, 0), m - trials.cached);
        trials.cached = m;
        Matrix projected = xt::empty<double>({m, m});
        gemm('T', 'N', m, m, d, 1, trials.basis.data(), d, trials.image.data(), d, 0, projected.data(), m);
        auto [e, u] = xt::linalg::eigh(projected);
        const Matrix coeff = xt::transpose(xt::view(u, xt::all(), xt::range(0, count)));
        gemm('N', 'N', d, count, m, 1, trials.basis.data(), d, coeff.data(), m, 0, roots.data(), d);
        gemm('N', 'N', d, count, m, 1, trials.image.data(), d, coeff.data(), m, 0, residual.data(), d);
        if (m + count > limit)
            trials.restart(roots);
        if (expand(e))
        {
            // Residuals certify eigenpairs, but a disconnected symmetry
            // sector can still contain a lower root. Count eigenvalues
            // below the last Ritz cluster by symmetric elimination.
            // Stay ten residual tolerances clear of the final cluster.
            const double shift = e(count - 1) - 1e-11;
            const double cutoff = std::midpoint(shift, e(count - 1));
            const int found = static_cast<int>(std::lower_bound(e.begin(), e.begin() + count, shift) - e.begin());
            const std::vector<int> low = low_doubles_(cutoff, count);
            if (static_cast<int>(low.size()) == count)
            {
                trials.restart(roots);
                // The doubles alone give count lower trial directions.
                for (const int i : low)
                {
                    xt::view(trials.basis, trials.size, xt::all()) = 0;
                    trials.basis(trials.size, i) = 1;
                    trials.admit();
                }
                continue;
            }

            // Keep low doubles explicitly, including poles at the shift.
            // The remaining diagonal block D-shift is positive definite.
            const int size = v_ + static_cast<int>(low.size());
            Matrix scaled;
            auto [values, directions] = xt::linalg::eigh(shifted_schur_(shift, cutoff, size, scaled), 'L');
            if (found >= size || values(found) >= shift)
            {
                out.spec_factor = strengths(roots);
                return out;
            }
            trials.restart(roots);
            // Lift negative directions of the shifted Schur complement
            // into the full space and restart alongside the Ritz vectors.
            for (int k = 0; k < std::min(count, size) && values(k) < shift; ++k)
            {
                double* row = &trials.basis(trials.size, 0);
                for (int a = 0; a < v_; ++a)
                    row[a] = directions(a, k);
                gemm('T', 'N', n_, 1, v_, -1, scaled.data(), v_, row, v_, 0, row + v_, n_);
                for (int a = v_; a < size; ++a)
                    row[low[a - v_]] = directions(a, k);
                trials.admit();
            }
        }
        if (trials.size == trials.cached)
            break;
    }
    throw std::runtime_error("EA-ADC(2) Davidson did not converge");
}
} // namespace ATV::cpu::scf::internal
