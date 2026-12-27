#include "atomiverse/cpu/scf/internal/ea_adc.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf::internal {
using linalg::internal::gemm;

EaAdc::EaAdc(const Tensor& g, const Tensor& t,
             const xt::xtensor<double, 1>& eps)
    : o_(t.shape(0)), v_(t.shape(2)), n_(o_ * v_ * v_),
      singles_(xt::zeros<double>({v_, v_})),
      coupling_(Matrix::from_shape({n_, v_})),
      occupied_(Matrix::from_shape({o_, v_ + n_})),
      virtual_(xt::eye<double>(v_)), diagonal_(v_ + n_) {
    const int o = o_, v = v_;
    // PySCF radc_ea.get_imds and get_trans_moments_orbital share the
    // spin-adapted doubles A_ijac = 2 t_ijac - t_jiac. Contract one i
    // at a time to keep the scratch proportional to o v^2.
    Matrix aij = Matrix::from_shape({v, o * v}),
           tij = Matrix::from_shape({v, o * v}),
           eri = Matrix::from_shape({v, o * v});
    Matrix delta = xt::zeros<double>({v, v});
    for (int i = 0; i < o; ++i) {
        for (int a = 0; a < v; ++a)
            for (int j = 0; j < o; ++j)
                for (int c = 0; c < v; ++c) {
                    int k = j * v + c;
                    tij(a, k) = t(i, j, a, c);
                    aij(a, k) = 2 * t(i, j, a, c) - t(j, i, a, c);
                    eri(a, k) = g(o + c, j, a, i);
                }
        // Row-major panels are transposed as seen by BLAS.
        gemm('T', 'N', v, v, o * v, -0.5, eri.data(), o * v, aij.data(), o * v,
             1, delta.data(), v);
        gemm('T', 'N', v, v, o * v, -0.5, tij.data(), o * v, aij.data(), o * v,
             1, virtual_.data(), v);
    }
    for (int a = 0; a < v; ++a) {
        for (int b = 0; b < v; ++b)
            singles_(a, b) = delta(a, b) + delta(b, a);
        singles_(a, a) += eps(o + a);
        diagonal_[a] = singles_(a, a);
    }

    // S = (I+P)/2 + sqrt(3)(I-P)/2, where P exchanges the particles.
    // Pack S B for the operator and -t S for the occupied transition.
    // radc_ea.get_trans_moments_orbital adds the antisymmetric part
    // to -t before normalization, giving -t G S^-1 = -t S.
    const double minus = (1 - std::sqrt(3.0)) / 2;
    for (int i = 0; i < o; ++i)
        for (int b = 0; b < v; ++b)
            for (int c = 0; c < v; ++c) {
                const int r = (i * v + b) * v + c;
                diagonal_[v + r] = eps(o + b) + eps(o + c) - eps(i);
                for (int a = 0; a < v; ++a)
                    coupling_(r, a) = (1 - minus) * g(o + a, o + b, c, i)
                                      + minus * g(o + a, o + c, b, i);
                for (int j = 0; j < o; ++j)
                    occupied_(j, v + r) =
                        -(1 - minus) * t(j, i, b, c) - minus * t(j, i, c, b);
            }
    // radc_amplitudes.compute_amplitudes: -t1^(2), using simultaneous
    // exchange of the two occupied and two virtual indices of t2.
    for (int i = 0; i < o; ++i)
        for (int a = 0; a < v; ++a) {
            double numerator = 0;
            for (int k = 0; k < o; ++k)
                for (int c = 0; c < v; ++c) {
                    for (int d = 0; d < v; ++d)
                        numerator += g(o + a, o + c, d, k)
                                     * (2 * t(i, k, c, d) - t(k, i, c, d));
                    for (int l = 0; l < o; ++l)
                        numerator -=
                            g(k, i, c, l) * (2 * t(k, l, a, c) - t(l, k, a, c));
                }
            occupied_(i, a) = numerator / (eps(o + a) - eps(i));
        }
}

void EaAdc::apply(const double* x, double* y, int count) const {
    const int d = v_ + n_;
    gemm('N', 'N', v_, count, v_, 1, singles_.data(), v_, x, d, 0, y, d);
    gemm('N', 'N', v_, count, n_, 1, coupling_.data(), v_, x + v_, d, 1, y, d);
    gemm('T', 'N', n_, count, v_, 1, coupling_.data(), v_, x, d, 0, y + v_, d);
    for (int k = 0; k < count; ++k)
        for (int i = v_; i < d; ++i)
            y[k * std::size_t(d) + i] +=
                diagonal_[i] * x[k * std::size_t(d) + i];
}

std::vector<double> EaAdc::strengths(const Matrix& vectors) const {
    const int count = vectors.shape(0), d = v_ + n_;
    Matrix x = Matrix::from_shape({count, o_ + v_});
    gemm('T', 'N', o_, count, d, 1, occupied_.data(), d, vectors.data(), d, 0,
         x.data(), o_ + v_);
    gemm('T', 'N', v_, count, v_, 1, virtual_.data(), v_, vectors.data(), d, 0,
         x.data() + o_, o_ + v_);
    std::vector<double> result(count);
    for (int k = 0; k < count; ++k)
        for (int p = 0; p < o_ + v_; ++p)
            result[k] += 2 * x(k, p) * x(k, p);
    return result;
}

EAADC2Result EaAdc::solve(int count) const {
    const int d = v_ + n_;
    if (count < 1 || count > d)
        throw std::invalid_argument(
            "EA-ADC root count outside the attachment space");
    EAADC2Result out;
    out.energy_ev.resize(count);
    Matrix roots = Matrix::from_shape({count, d});
    const int limit = std::min<long long>(d, std::max(48LL, 8LL * count));
    if (limit == d) {
        Matrix h = xt::zeros<double>({d, d});
        xt::view(h, xt::range(0, v_), xt::range(0, v_)) = singles_;
        xt::view(h, xt::range(v_, d), xt::range(0, v_)) = coupling_;
        for (int i = v_; i < d; ++i)
            h(i, i) = diagonal_[i];
        auto [e, u] = xt::linalg::eigh(h, 'L');
        roots = xt::transpose(xt::view(u, xt::all(), xt::range(0, count)));
        for (int k = 0; k < count; ++k)
            out.energy_ev[k] = e(k) * units::kHartreeInEv;
        out.spec_factor = strengths(roots);
        return out;
    }

    // Start block Davidson with the lowest diagonals from both sectors.
    std::vector<int> order(d);
    std::iota(order.begin(), order.end(), 0);
    int m = 2 * count, cached = 0;
    std::partial_sort(
        order.begin(), order.begin() + m, order.end(),
        [&](int i, int j) { return diagonal_[i] < diagonal_[j]; });
    Matrix basis = xt::zeros<double>({limit, d}),
           image = Matrix::from_shape({limit, d}),
           residual = Matrix::from_shape({count, d});
    for (int i = 0; i < m; ++i)
        basis(i, order[i]) = 1;
    std::vector<double> overlap(limit);
    const auto restart = [&] {
        xt::view(basis, xt::range(0, count), xt::all()) = roots;
        m = count;
        cached = 0;
    };
    const auto admit = [&] {
        // Reproject twice before admitting a nearly dependent direction.
        for (int pass = 0; pass < 2; ++pass) {
            gemm('T', 'N', m, 1, d, 1, basis.data(), d, &basis(m, 0), d, 0,
                 overlap.data(), m);
            gemm('N', 'N', d, 1, m, -1, basis.data(), d, overlap.data(), m, 1,
                 &basis(m, 0), d);
        }
        auto* row = &basis(m, 0);
        double length = std::sqrt(std::inner_product(row, row + d, row, 0.0));
        if (length < 1e-14)
            return;
        for (int i = 0; i < d; ++i)
            row[i] /= length;
        ++m;
    };
    for (int cycle = 0; cycle < 150; ++cycle) {
        apply(&basis(cached, 0), &image(cached, 0), m - cached);
        cached = m;
        Matrix projected = Matrix::from_shape({m, m});
        gemm('T', 'N', m, m, d, 1, basis.data(), d, image.data(), d, 0,
             projected.data(), m);
        auto [e, u] = xt::linalg::eigh(projected);
        Matrix coeff =
            xt::transpose(xt::view(u, xt::all(), xt::range(0, count)));
        gemm('N', 'N', d, count, m, 1, basis.data(), d, coeff.data(), m, 0,
             roots.data(), d);
        gemm('N', 'N', d, count, m, 1, image.data(), d, coeff.data(), m, 0,
             residual.data(), d);
        if (m + count > limit) {
            restart();
        }
        bool converged = true;
        for (int k = 0; k < count; ++k) {
            out.energy_ev[k] = e(k) * units::kHartreeInEv;
            double norm = 0;
            for (int i = 0; i < d; ++i) {
                double r = residual(k, i) - e(k) * roots(k, i);
                norm += r * r;
                double gap = diagonal_[i] - e(k);
                basis(m, i) = std::abs(gap) > 1e-12 ? r / gap : r;
            }
            if (norm <= 1e-24)
                continue;
            converged = false;
            admit();
        }
        if (converged) {
            // Residuals certify eigenpairs, but a disconnected symmetry
            // sector can still contain a lower root. Count eigenvalues
            // below the last Ritz cluster by symmetric elimination.
            // Stay ten residual tolerances clear of the final cluster.
            const double shift = e(count - 1) - 1e-11;
            const double cutoff = std::midpoint(shift, e(count - 1));
            const int found =
                std::lower_bound(e.begin(), e.begin() + count, shift)
                - e.begin();
            std::vector<int> low;
            for (int i = v_; i < d; ++i)
                if (diagonal_[i] < cutoff) {
                    low.push_back(i);
                    if (low.size() == static_cast<std::size_t>(count))
                        break;
                }

            if (low.size() >= static_cast<std::size_t>(count)) {
                restart();
                // The doubles alone give count lower trial directions.
                for (int i : low) {
                    xt::view(basis, m, xt::all()) = 0;
                    basis(m, i) = 1;
                    admit();
                }
                continue;
            }

            // Keep low doubles explicitly, including poles at the shift.
            // The remaining diagonal block D-shift is positive definite.
            const int size = v_ + low.size();
            Matrix h = xt::zeros<double>({size, size});
            xt::view(h, xt::range(0, v_), xt::range(0, v_)) = singles_;
            Matrix scaled = Matrix::from_shape({n_, v_});
            int next = v_;
            for (int i = v_; i < d; ++i) {
                const double gap = diagonal_[i] - shift;
                if (diagonal_[i] < cutoff) {
                    h(next, next) = diagonal_[i];
                    xt::view(h, next++, xt::range(0, v_)) =
                        xt::view(coupling_, i - v_, xt::all());
                    xt::view(scaled, i - v_, xt::all()) = 0;
                } else {
                    for (int a = 0; a < v_; ++a)
                        scaled(i - v_, a) = coupling_(i - v_, a) / gap;
                }
            }
            gemm('N', 'T', v_, v_, n_, -1, coupling_.data(), v_, scaled.data(),
                 v_, 1, h.data(), size);
            auto [values, directions] = xt::linalg::eigh(h, 'L');
            if (found >= size || values(found) >= shift) {
                out.spec_factor = strengths(roots);
                return out;
            }
            restart();
            // Lift negative directions of the shifted Schur complement
            // into the full space and restart alongside the Ritz vectors.
            for (int k = 0; k < std::min(count, size) && values(k) < shift;
                 ++k) {
                for (int a = 0; a < v_; ++a)
                    basis(m, a) = directions(a, k);
                gemm('T', 'N', n_, 1, v_, -1, scaled.data(), v_, &basis(m, 0),
                     v_, 0, &basis(m, v_), n_);
                for (int a = v_; a < size; ++a)
                    basis(m, low[a - v_]) = directions(a, k);
                admit();
            }
        }
        if (m == cached)
            break;
    }
    throw std::runtime_error("EA-ADC(2) Davidson did not converge");
}
} // namespace ATV::cpu::scf::internal
