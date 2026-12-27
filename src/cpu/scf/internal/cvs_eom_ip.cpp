// Restricted IP equations of Nooijen and Snijders, JCP 102, 1681.
// Index conventions follow PySCF 2.15.1 cc/rintermediates.py and
// cc/eom_rccsd.py:ipccsd_matvec. ERIs are in chemists' order.
#include "atomiverse/cpu/scf/internal/cvs_eom_ip.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include <cmath>
#include <numeric>

namespace ATV::cpu::scf::internal {
CvsEomIp::CvsEomIp(const xt::xtensor<double, 4>& e,
                   const xt::xtensor<double, 2>& s,
                   const xt::xtensor<double, 4>& doubles,
                   const xt::xtensor<double, 1>& eps, int core)
    : space(s.shape()[0], s.shape()[1], core), t(doubles), o(space.occupied()),
      v(s.shape()[1]), c(core), loo({s.shape()[0], s.shape()[0]}),
      lvv({s.shape()[1], s.shape()[1]}), f(s.shape()),
      h({s.shape()[0], s.shape()[0], s.shape()[0], s.shape()[1]}),
      w({s.shape()[0], s.shape()[0], s.shape()[0], s.shape()[0]}), a(t.shape()),
      b(t.shape()),
      q({static_cast<size_t>(c), s.shape()[1], s.shape()[0], s.shape()[0]}),
      g({static_cast<size_t>(space.dimension() - c), s.shape()[1]}),
      diagonal(space.dimension()) {
    if (c < o && eps(c) - eps(c - 1) <= 1e-9)
        throw std::invalid_argument(
            "CVS boundary splits degenerate occupied orbitals");
    auto tau = [&](int i, int j, int d, int r) {
        return t(i, j, d, r) + s(i, d) * s(j, r);
    };
    auto ov = [&](int k, int d, int l, int r) {
        return 2 * e(k, o + d, l, o + r) - e(k, o + r, l, o + d);
    };
    for (int k = 0; k < o; ++k) {
        for (int d = 0; d < v; ++d) {
            double z = 0;
            for (int l = 0; l < o; ++l)
                for (int r = 0; r < v; ++r)
                    z += ov(k, d, l, r) * s(l, r);
            f(k, d) = z;
        }
        for (int i = 0; i < o; ++i) {
            double z = k == i ? eps(i) : 0;
            for (int l = 0; l < o; ++l)
                for (int d = 0; d < v; ++d) {
                    z += (2 * e(l, o + d, k, i) - e(k, o + d, l, i)) * s(l, d);
                    for (int r = 0; r < v; ++r)
                        z += ov(k, d, l, r) * tau(i, l, d, r);
                    double y = e(l, o + d, k, i);
                    for (int r = 0; r < v; ++r)
                        y += s(i, r) * e(k, o + r, l, o + d);
                    h(k, l, i, d) = y;
                }
            loo(k, i) = z;
        }
    }
    for (int m = 0; m < v; ++m)
        for (int d = 0; d < v; ++d) {
            double z = m == d ? eps(o + d) : 0;
            for (int k = 0; k < o; ++k)
                for (int r = 0; r < v; ++r) {
                    z += (2 * e(k, o + r, o + m, o + d)
                          - e(k, o + d, o + m, o + r))
                         * s(k, r);
                    for (int l = 0; l < o; ++l)
                        z -= ov(k, d, l, r) * tau(k, l, m, r);
                }
            lvv(m, d) = z;
        }
    for (int k = 0; k < o; ++k)
        for (int l = 0; l < o; ++l)
            for (int i = 0; i < o; ++i)
                for (int j = 0; j < o; ++j) {
                    double z = e(k, i, l, j);
                    for (int d = 0; d < v; ++d) {
                        z += e(l, o + d, k, i) * s(j, d)
                             + e(k, o + d, l, j) * s(i, d);
                        for (int r = 0; r < v; ++r)
                            z += e(k, o + d, l, o + r) * tau(i, j, d, r);
                    }
                    w(k, l, i, j) = z;
                }
    // W1ovvo and W1ovov, stored as (k,i,particle,contracted virtual).
    for (int k = 0; k < o; ++k)
        for (int i = 0; i < o; ++i)
            for (int m = 0; m < v; ++m)
                for (int d = 0; d < v; ++d) {
                    double x = e(k, o + d, o + m, i), y = e(k, i, o + m, o + d);
                    for (int l = 0; l < o; ++l)
                        for (int r = 0; r < v; ++r) {
                            x += ov(k, d, l, r) * t(i, l, m, r)
                                 - e(k, o + d, l, o + r) * t(l, i, m, r);
                            y -= e(k, o + r, l, o + d) * t(i, l, r, m);
                        }
                    a(k, i, m, d) = x;
                    b(k, i, m, d) = y;
                }
    for (int k = 0; k < c; ++k)
        for (int m = 0; m < v; ++m)
            for (int i = 0; i < o; ++i)
                for (int j = 0; j < o; ++j) {
                    double z = e(j, o + m, i, k);
                    for (int l = 0; l < o; ++l) {
                        z -= w(k, l, i, j) * s(l, m);
                        for (int d = 0; d < v; ++d)
                            z += (2 * e(l, o + d, k, i) - e(k, o + d, l, i))
                                     * t(l, j, d, m)
                                 - e(l, o + d, k, i) * t(j, l, d, m)
                                 - e(k, o + d, l, j) * t(l, i, m, d);
                    }
                    for (int d = 0; d < v; ++d) {
                        z += b(k, i, m, d) * s(j, d) + a(k, j, m, d) * s(i, d)
                             + f(k, d) * t(i, j, d, m);
                        for (int r = 0; r < v; ++r)
                            z += e(k, o + d, o + m, o + r) * tau(i, j, d, r);
                    }
                    q(k, m, i, j) = z;
                }
    // Complete Wovvo and Wovov only after Wovoo has consumed W1.
    for (int k = 0; k < o; ++k)
        for (int i = 0; i < o; ++i)
            for (int m = 0; m < v; ++m)
                for (int d = 0; d < v; ++d) {
                    for (int l = 0; l < o; ++l) {
                        a(k, i, m, d) -= s(l, m) * h(l, k, i, d);
                        b(k, i, m, d) -= s(l, m) * h(k, l, i, d);
                    }
                    for (int r = 0; r < v; ++r) {
                        a(k, i, m, d) += e(k, o + d, o + m, o + r) * s(i, r);
                        b(k, i, m, d) += e(k, o + r, o + m, o + d) * s(i, r);
                    }
                }
    for (int i = 0; i < c; ++i)
        diagonal[i] = -loo(i, i);
    for (int p = c; p < space.dimension(); ++p) {
        auto [d, i, j] = space.unpack(p);
        for (int r = 0; r < v; ++r)
            g(p - c, r) = ov(j, d, i, r);
        diagonal[p] = lvv(d, d) - loo(i, i) - loo(j, j) + w(i, j, i, j)
                      + (2 - (i == j)) * a(j, j, d, d) - b(j, j, d, d)
                      - b(i, i, d, d);
        for (int r = 0; r < v; ++r)
            diagonal[p] -= g(p - c, r) * t(i, j, r, d);
    }
}

CvsEomIp::Vector CvsEomIp::apply(const Vector& x) const {
    int n = space.dimension();
    if (x.size() != static_cast<size_t>(n))
        throw std::invalid_argument("CVS vector dimension");
    Vector y(n), u(v);
    linalg::internal::gemm('N', 'N', v, 1, n - c, 1, g.data(), v, x.data() + c,
                           n - c, 0, u.data(), v);
    for (int i = 0; i < c; ++i)
        for (int k = 0; k < c; ++k)
            y[i] -= loo(k, i) * x[k];
    for (int p = c; p < n; ++p) {
        auto [m, i, j] = space.unpack(p);
        if (i < c)
            y[i] += 2 * f(j, m) * x[p];
        if (j < c)
            y[j] -= f(i, m) * x[p];
        double z = 0;
        for (int k = 0; k < c; ++k) {
            y[k] += (h(j, i, k, m) - 2 * h(i, j, k, m)) * x[p];
            z -= q(k, m, i, j) * x[k];
        }
        for (int d = 0; d < v; ++d)
            z += lvv(m, d) * x[space.index(d, i, j)] - u[d] * t(i, j, d, m);
        for (int k = 0; k < o; ++k) {
            for (int l = 0; l < (k < c ? o : c); ++l)
                z += w(k, l, i, j) * x[space.index(m, k, l)];
            if (k < c || j < c) {
                z -= loo(k, i) * x[space.index(m, k, j)];
                for (int d = 0; d < v; ++d)
                    z -= b(k, i, m, d) * x[space.index(d, k, j)];
            }
            if (k < c || i < c) {
                z -= loo(k, j) * x[space.index(m, i, k)];
                for (int d = 0; d < v; ++d) {
                    double r = x[space.index(d, i, k)];
                    z += a(k, j, m, d) * (2 * r - x[space.index(d, k, i)])
                         - b(k, j, m, d) * r;
                }
            }
        }
        y[p] = z;
    }
    return y;
}

// Block Davidson with cached images. Both borders are independent for J != J^T.
EOMIPCCSDResult CvsEomIp::solve(int roots) const {
    const int n = space.dimension();
    if (roots < 1 || roots > n)
        throw std::invalid_argument("Invalid CVS root count");
    const int limit = std::min(n, std::max(48, 8 * roots));
    std::vector<Vector> basis, images;
    auto dot = [](const Vector& x, const Vector& y) {
        return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
    };
    auto append = [&](Vector x) {
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& col : basis) {
                double scale = dot(x, col);
                for (int i = 0; i < n; ++i)
                    x[i] -= scale * col[i];
            }
        double norm = std::sqrt(dot(x, x));
        if (norm < 1e-12)
            return;
        for (auto& value : x)
            value /= norm;
        images.push_back(apply(x));
        basis.push_back(std::move(x));
    };
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int i, int j) { return diagonal[i] < diagonal[j]; });
    const int guesses = n <= limit ? n : std::min(limit / 2, 2 * roots + 8);
    for (int k = 0; k < guesses; ++k) {
        Vector x(n);
        x[order[k]] = 1;
        append(std::move(x));
    }
    for (int step = 0; step < 150; ++step) {
        int m = basis.size();
        linalg::RealMatrix matrix = xt::zeros<double>({m, m}), right;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                matrix(i, j) = dot(basis[i], images[j]);
        linalg::RealVector wr, wi;
        linalg::eig_nonsymmetric(matrix, wr, wi, &right, "CVS-IP");
        std::vector<int> real;
        for (int k = 0; k < m; ++k)
            if (wi(k) == 0)
                real.push_back(k);
        std::sort(real.begin(), real.end(),
                  [&](int i, int j) { return wr(i) < wr(j); });
        if (static_cast<int>(real.size()) < roots)
            throw std::runtime_error("Insufficient real CVS roots");
        EOMIPCCSDResult result;
        std::vector<Vector> keep, corrections;
        for (int r = 0; r < roots; ++r) {
            int k = real[r];
            Vector x(n), res(n);
            for (int j = 0; j < m; ++j)
                for (int i = 0; i < n; ++i) {
                    x[i] += right(j, k) * basis[j][i];
                    res[i] += right(j, k) * images[j][i];
                }
            for (int i = 0; i < n; ++i)
                res[i] -= wr(k) * x[i];
            double norm = std::sqrt(dot(res, res));
            if (norm <= 1e-9) {
                double length = std::sqrt(dot(x, x));
                for (auto& value : x)
                    value /= length;
                res = apply(x);
                for (int i = 0; i < n; ++i)
                    res[i] -= wr(k) * x[i];
                norm = std::sqrt(dot(res, res));
            }
            if (!std::isfinite(norm))
                throw std::runtime_error("Nonfinite CVS residual");
            result.energy_ev.push_back(wr(k) * units::kHartreeInEv);
            result.residual_norm_ha.push_back(norm);
            keep.push_back(std::move(x));
            if (norm > 1e-9) {
                for (int i = 0; i < n; ++i) {
                    double delta = wr(k) - diagonal[i];
                    if (std::abs(delta) > 1e-10)
                        res[i] /= delta;
                }
                corrections.push_back(std::move(res));
            }
        }
        if (corrections.empty()) {
            result.converged = true;
            return result;
        }
        if (m == n)
            break;
        if (m + corrections.size() > static_cast<size_t>(limit)) {
            basis.clear();
            images.clear();
            for (auto& x : keep)
                append(std::move(x));
        }
        auto before = basis.size();
        for (auto& x : corrections)
            append(std::move(x));
        if (basis.size() == before)
            break;
    }
    throw std::runtime_error("CVS-IP right residual did not converge");
}
} // namespace ATV::cpu::scf::internal
