/// @file cpu/scf/internal/stability.cpp
/// @brief StabilityAnalysis — dense and matrix-free Davidson lowest-root
///        solves of the (A + B) channel blocks.

#include "atomiverse/cpu/scf/internal/stability.h"

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {

double StabilityAnalysis::lowest(Channel ch) const {
    return lowest_pair(ch).value;
}

RealVector StabilityAnalysis::lowest_vector(Channel ch) const {
    return lowest_pair(ch).vector;
}

double StabilityAnalysis::lowest_dense(Channel ch) const {
    return solve_dense_(ch).value;
}

double StabilityAnalysis::lowest_davidson(Channel ch) const {
    return solve_davidson_(ch).value;
}

StabilityAnalysis::Root StabilityAnalysis::lowest_pair(Channel ch) const {
    return (hessian_.n_ov() <= dense_threshold) ? solve_dense_(ch)
                                                : solve_davidson_(ch);
}

StabilityAnalysis::Root StabilityAnalysis::solve_dense_(Channel ch) const {
    const RealMatrix M = hessian_.dense_plus(ch);
    auto [w, U] = xt::linalg::eigh(M); // ascending eigenvalues
    Root root;
    root.value = w(0);
    root.vector = xt::zeros<double>({M.shape()[0]});
    for (std::size_t r = 0; r < M.shape()[0]; ++r)
        root.vector(r) = U(r, 0);
    return root;
}

namespace {
template <class Apply>
StabilityAnalysis::Root davidson(const RealVector& diag, Apply apply) {
    const int n = static_cast<int>(diag.size());
    const int max_subspace = std::min(n, 80);
    const int max_iter = 500;
    const double res_tol = 1e-9;    // ‖r‖₂ threshold [Hartree]
    const double theta_tol = 1e-13; // Ritz-value stagnation [Hartree]

    std::vector<RealVector> V, W; // subspace vectors and their σ products
    RealVector b = xt::zeros<double>({static_cast<std::size_t>(n)});
    // A single coordinate cannot leave a disconnected symmetry sector.
    // Break equal-gap ties to retain projections onto antisymmetric modes.
    double norm = 0;
    for (int i = 0; i < n; ++i) {
        b(i) = (1.0 + 0.25 * std::sin(i + 1.0))
               / std::max(1e-8, std::abs(diag(i)));
        norm += b(i) * b(i);
    }
    b /= std::sqrt(norm);
    V.push_back(b);
    W.push_back(apply(b));
    RealMatrix projected = xt::zeros<double>({max_subspace, max_subspace});
    int known = 0;
    double theta_old = 0.0;
    bool have_old = false;
    for (int iter = 0; iter < max_iter; ++iter) {
        const int m = static_cast<int>(V.size());
        // Old products survive expansion. Only project the new columns.
        for (int q = known; q < m; ++q)
            for (int p = 0; p <= q; ++p) {
                double sum = 0;
                for (int r = 0; r < n; ++r)
                    sum += V[p](r) * W[q](r);
                projected(p, q) = projected(q, p) = sum;
            }
        known = m;
        const RealMatrix H =
            xt::view(projected, xt::range(0, m), xt::range(0, m));
        auto [w, S] = xt::linalg::eigh(H);
        const double theta = w(0);

        RealVector x = xt::zeros<double>({static_cast<std::size_t>(n)});
        RealVector Ax = xt::zeros<double>({static_cast<std::size_t>(n)});
        for (int p = 0; p < m; ++p) {
            const double c = S(p, 0);
            for (int r = 0; r < n; ++r) {
                x(r) += c * V[static_cast<std::size_t>(p)](r);
                Ax(r) += c * W[static_cast<std::size_t>(p)](r);
            }
        }
        RealVector rvec = Ax - theta * x;
        double rnorm = 0.0;
        for (int r = 0; r < n; ++r)
            rnorm += rvec(r) * rvec(r);
        rnorm = std::sqrt(rnorm);

        const bool stagnant =
            have_old && std::abs(theta - theta_old) < theta_tol;
        if (rnorm < res_tol || (stagnant && rnorm < 1e-7) || m == n) {
            // Normalize the Ritz vector (V is orthonormal, so ‖x‖ ≈ 1).
            double xn = 0.0;
            for (int r = 0; r < n; ++r)
                xn += x(r) * x(r);
            xn = std::sqrt(xn);
            for (int r = 0; r < n; ++r)
                x(r) /= xn;
            ATV_INFO("[stability] Davidson iterations={} residual={:.3e}",
                     iter + 1, rnorm);
            return {theta, x};
        }
        theta_old = theta;
        have_old = true;

        // Diagonal (Davidson) preconditioner with a clamped denominator.
        RealVector t = xt::zeros<double>({static_cast<std::size_t>(n)});
        for (int r = 0; r < n; ++r) {
            double denom = theta - diag(r);
            if (std::abs(denom) < 1e-8)
                denom = (denom < 0.0) ? -1e-8 : 1e-8;
            t(r) = rvec(r) / denom;
        }

        // Retain nearby Ritz pairs through restarts so clustered roots do
        // not have to be separated again from a single vector.
        if (m >= max_subspace) {
            const int keep = m / 4;
            std::vector<RealVector> next_v, next_w;
            for (int k = 0; k < keep; ++k) {
                RealVector v = xt::zeros<double>({n});
                RealVector y = xt::zeros<double>({n});
                for (int p = 0; p < m; ++p)
                    for (int r = 0; r < n; ++r) {
                        v(r) += S(p, k) * V[p](r);
                        y(r) += S(p, k) * W[p](r);
                    }
                next_v.push_back(std::move(v));
                next_w.push_back(std::move(y));
            }
            V.swap(next_v);
            W.swap(next_w);
            known = 0;
        }

        // Orthogonalize the correction against the subspace (two MGS passes).
        for (int pass = 0; pass < 2; ++pass)
            for (const RealVector& v : V) {
                double proj = 0.0;
                for (int r = 0; r < n; ++r)
                    proj += v(r) * t(r);
                for (int r = 0; r < n; ++r)
                    t(r) -= proj * v(r);
            }
        double tn = 0.0;
        for (int r = 0; r < n; ++r)
            tn += t(r) * t(r);
        tn = std::sqrt(tn);
        if (tn < 1e-12) {
            // No new direction exists at working precision — the Ritz pair
            // is converged to the representable limit.
            double xn = 0.0;
            for (int r = 0; r < n; ++r)
                xn += x(r) * x(r);
            xn = std::sqrt(xn);
            for (int r = 0; r < n; ++r)
                x(r) /= xn;
            return {theta, x};
        }
        for (int r = 0; r < n; ++r)
            t(r) /= tn;
        V.push_back(t);
        W.push_back(apply(t));
    }
    throw std::runtime_error(
        "StabilityAnalysis: Davidson lowest-root solve did not converge in "
        + std::to_string(max_iter) + " iterations (n_ov=" + std::to_string(n)
        + ") — no fallback");
}

} // namespace

StabilityAnalysis::Root StabilityAnalysis::solve_davidson_(Channel ch) const {
    return davidson(hessian_.diagonal_plus(ch), [&](const RealVector& v) {
        return hessian_.sigma_plus(v, ch);
    });
}

StabilityResponse::StabilityResponse(const SlaterDeterminant& det,
                                     const ExactJK& jk)
    : jk_(jk) {
    using Spin = SlaterDeterminant::Spin;
    const auto& c = det.coefficients(Spin::alpha);
    const auto& eps = det.orbital_energies(Spin::alpha);
    const auto& f = det.occupations(Spin::alpha);
    std::vector<std::size_t> occ, virt;
    for (std::size_t p = 0; p < f.size(); ++p) {
        if (f(p) != 0 && f(p) != 1)
            throw std::invalid_argument("Stability: fractional occupation");
        (f(p) == 1 ? occ : virt).push_back(p);
    }
    if (!det.restricted() || occ.empty() || virt.empty())
        throw std::invalid_argument(
            "Stability requires occupied and virtual RHF orbitals");
    occupied_ = xt::view(c, xt::all(), xt::keep(occ));
    virtual_ = xt::view(c, xt::all(), xt::keep(virt));
    gaps_.resize({occ.size() * virt.size()});
    for (std::size_t a = 0; a < virt.size(); ++a)
        for (std::size_t i = 0; i < occ.size(); ++i)
            gaps_(a * occ.size() + i) = eps(virt[a]) - eps(occ[i]);
}

RealVector StabilityResponse::sigma_plus(const RealVector& trial,
                                         Channel ch) const {
    if (trial.size() != gaps_.size())
        throw std::invalid_argument("Stability: wrong rotation dimension");
    using xt::linalg::dot;
    // PySCF scf/stability.py and soscf/newton_ah.py: half-density D
    // gives the normalized action 2J(D+D^T)-K(D+D^T) for singlets.
    const xt::xtensor<double, 2> x =
        xt::reshape_view(trial, {virtual_.shape()[1], occupied_.shape()[1]});
    const RealMatrix d =
        dot(RealMatrix(dot(virtual_, x)), xt::transpose(occupied_));
    const RealMatrix density = d + xt::transpose(d);
    RealMatrix j, k;
    const JKRequest request{&density, ch == Channel::singlet ? &j : nullptr, &k,
                            -1.0};
    jk_.compute({&request, 1});
    if (ch == Channel::singlet)
        k += 2.0 * j;
    const xt::xtensor<double, 2> response =
        dot(xt::transpose(virtual_), RealMatrix(dot(k, occupied_)));
    return gaps_ * trial + xt::flatten(response);
}

StabilityAnalysis::Root StabilityResponse::lowest_pair(Channel ch) const {
    return davidson(gaps_,
                    [&](const RealVector& v) { return sigma_plus(v, ch); });
}

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
