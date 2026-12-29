/// @file src/cpu/gpw/internal/ot.cpp
/// @brief OT parameterization, full-single-inverse preconditioner, OT-DIIS.

#include "atomiverse/cpu/gpw/internal/ot.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::gpw::internal
{

namespace
{

using xt::linalg::dot;

double frob(const RealMatrix& a, const RealMatrix& b) { return xt::sum(a * b)(); }

double sinc(double u)
{
    if (std::abs(u) < 1e-4)
    {
        const double u2 = u * u;
        return 1.0 - u2 / 6.0 + u2 * u2 / 120.0;
    }
    return std::sin(u) / u;
}

/// Dense symmetric linear solve via eigendecomposition (SPD / PSD pseudo-inv).
RealMatrix sym_inverse(const RealMatrix& M)
{
    return linalg::sym_function(M, [](double t) { return t > 1e-10 ? 1.0 / t : 0.0; });
}

} // namespace

RealMatrix ot_parameterize(const RealMatrix& C0, const RealMatrix& x, const RealMatrix& S)
{
    const RealMatrix G = dot(xt::transpose(x), dot(S, x));
    const RealMatrix cosU = linalg::sym_function(G, [](double t) { return std::cos(std::sqrt(std::max(t, 0.0))); });
    const RealMatrix sincU = linalg::sym_function(G, [](double t) { return sinc(std::sqrt(std::max(t, 0.0))); });
    return dot(C0, cosU) + dot(x, sincU);
}

OtPrecond::OtPrecond(const RealMatrix& T, const RealMatrix& S) { m_inv_ = sym_inverse(T + S); }

RealMatrix OtPrecond::apply(const RealMatrix& g) const { return dot(m_inv_, g); }

// Full-single-inverse preconditioner:
//   M = H
//   cThc ← Cᵀ H C; ε_HOMO = max eig(cThc)
//   cThc ← cThc − ½ I
//   M ← M − 2 (S C) cThc (S C)ᵀ ε_min ← min generalized eig of (M, S) (dense
//   dsygvd) σ ← max(1.5 (ε_min − ε_HOMO), energy_gap) if ε_min < σ: M ← M + (σ
//   − ε_min) S
// Dense inverse via symmetric eigendecomposition (PSD guard).
OtPrecondSingleInverse::OtPrecondSingleInverse(const RealMatrix& H, const RealMatrix& S, const RealMatrix& C,
                                               double energy_gap)
{
    const int nb = static_cast<int>(H.shape(0));
    const int no = static_cast<int>(C.shape(1));
    // The default energy gap is 0.08 Ha. No artificial floor: the occupied
    // projector + min-ev shift keep M PD on water RKS and O₂ UKS.
    const double gap = std::max(energy_gap, 0.0);

    if (no <= 0 || nb <= 0)
    {
        m_inv_ = sym_inverse(H + std::max(gap, 0.08) * S);
        return;
    }

    const RealMatrix HC = dot(H, C);
    RealMatrix cThc = dot(xt::transpose(C), HC);
    auto [theta_occ, Vocc] = xt::linalg::eigh(cThc);
    (void)Vocc;
    double max_ev = theta_occ(0);
    for (double t : theta_occ)
        max_ev = std::max(max_ev, t);
    for (int i = 0; i < no; ++i)
        cThc(i, i) -= 0.5;

    // M = H − 2 (S C) cThc (S C)ᵀ
    const RealMatrix SC = dot(S, C);
    RealMatrix M = H - 2.0 * dot(SC, dot(cThc, xt::transpose(SC)));

    // Lowest generalized eigenvalue of (M, S) — dense stand-in for Arnoldi.
    double min_ev = 0.0;
    try
    {
        auto [evals, evecs] = linalg::diagonalize_fock_generalized(M, S);
        (void)evecs;
        min_ev = evals(0);
        for (double t : evals)
            min_ev = std::min(min_ev, t);
    }
    catch (...)
    {
        try
        {
            const RealMatrix Sh =
                linalg::sym_function(S, [](double t) { return t > 1e-12 ? 1.0 / std::sqrt(t) : 0.0; });
            const RealMatrix Morth = dot(Sh, dot(M, Sh));
            auto [evals, evecs] = xt::linalg::eigh(Morth);
            (void)evecs;
            min_ev = evals(0);
            for (double t : evals)
                min_ev = std::min(min_ev, t);
        }
        catch (...)
        {
            min_ev = max_ev;
        }
    }

    // Shift the virtual floor.
    double pre_shift = std::max(1.5 * (min_ev - max_ev), gap);
    if (min_ev < pre_shift)
    {
        pre_shift = pre_shift - min_ev;
    }
    else
    {
        pre_shift = 0.0;
    }
    if (pre_shift != 0.0)
        M = M + pre_shift * S;

    m_inv_ = sym_inverse(M);
}

RealMatrix OtPrecondSingleInverse::apply(const RealMatrix& g) const { return dot(m_inv_, g); }

RealMatrix occupied_eigenvectors(const RealMatrix& H, const RealMatrix& S, int n_occ)
{
    const RealMatrix C = linalg::diagonalize_fock_generalized(H, S).second;
    return linalg::lowdin_orthonormalize(RealMatrix(xt::view(C, xt::all(), xt::range(0, n_occ))), S);
}

// ── OT orbital DIIS ─────────────────────────
//
// DIIS B matrix uses the g·e metric:
//   when adding history index j, B_ij = −s ⟨g_j, e_i⟩ for i ≤ j, then B_ji =
//   B_ij. The e·e Pulay form converges more slowly.

OtOrbitalDiis::OtOrbitalDiis(int depth, double stepsize) : depth_(std::max(1, depth)), stepsize_(stepsize) {}

void OtOrbitalDiis::reset()
{
    hist_x_.clear();
    hist_e_.clear();
    hist_g_.clear();
}

namespace
{

/// Rebuild B from a sliding window with column-j g·e fills.
void fill_diis_B_ge(RealMatrix& B, const std::vector<RealMatrix>& hist_g, const std::vector<RealMatrix>& hist_e,
                    double s, int m)
{
    for (int j = 0; j < m; ++j)
    {
        for (int i = 0; i <= j; ++i)
        {
            // B_ij = −s ⟨g_j, e_i⟩
            const double bij = -s * frob(hist_g[static_cast<std::size_t>(j)], hist_e[static_cast<std::size_t>(i)]);
            B(i, j) = bij;
            B(j, i) = bij;
        }
    }
}

} // namespace

RealMatrix OtOrbitalDiis::step(const RealMatrix& x, const RealMatrix& g, const RealMatrix& precond_g)
{
    // Error vector e = −stepsize · P⁻¹ g
    RealMatrix e = -stepsize_ * precond_g;

    hist_x_.push_back(x);
    hist_e_.push_back(e);
    hist_g_.push_back(g);
    if (static_cast<int>(hist_x_.size()) > depth_)
    {
        hist_x_.erase(hist_x_.begin());
        hist_e_.erase(hist_e_.begin());
        hist_g_.erase(hist_g_.begin());
    }
    const int m = static_cast<int>(hist_x_.size());

    // First vector / m=1: pure SD step x + e
    auto sd = [&]() -> RealMatrix { return x + e; };

    if (m == 1)
        return sd();

    // Solve [B 1] [c] = [0] with the g·e B
    //        [1ᵀ 0] [λ]   [1]
    const int nsys = m + 1;
    RealMatrix B = xt::zeros<double>({nsys, nsys});
    RealMatrix rhs = xt::zeros<double>({nsys, 1});
    fill_diis_B_ge(B, hist_g_, hist_e_, stepsize_, m);
    for (int i = 0; i < m; ++i)
    {
        B(i, m) = 1.0;
        B(m, i) = 1.0;
    }
    B(m, m) = 0.0;
    rhs(m, 0) = 1.0;

    // Solve B c = rhs (small dense system; depth ≤ 7 → nsys ≤ 8).
    bool do_sd = false;
    RealMatrix coeffs;
    try
    {
        coeffs = xt::linalg::solve(B, rhs);
    }
    catch (...)
    {
        do_sd = true;
    }

    RealMatrix x_new = xt::zeros<double>(x.shape());
    if (!do_sd)
    {
        for (int i = 0; i < m; ++i)
        {
            const double ci = coeffs(i, 0);
            if (!std::isfinite(ci))
            {
                do_sd = true;
                break;
            }
            x_new = x_new + ci * (hist_x_[static_cast<std::size_t>(i)] + hist_e_[static_cast<std::size_t>(i)]);
        }
        if (!do_sd)
        {
            // SAFE_DIIS: step must be a descent direction: g · Δx < 0
            const double overlap = frob(g, x_new - x);
            if (overlap > 0.0)
                do_sd = true;
        }
    }
    if (do_sd)
        x_new = sd();
    return x_new;
}

RealMatrix OtOrbitalDiis::direction(const RealMatrix& g, const RealMatrix& precond_g)
{
    // Error = −P⁻¹ g (unit-scale; Armijo chooses the actual step length).
    // Metric uses s=1 so B_ij = −⟨g_j, e_i⟩ = ⟨g_j, P⁻¹ g_i⟩.
    RealMatrix e = -precond_g;
    hist_e_.push_back(e);
    hist_g_.push_back(g);
    // Keep x-history as zeros so step() and direction() share the same
    // ring buffer length discipline.
    hist_x_.emplace_back(xt::zeros<double>(g.shape()));
    if (static_cast<int>(hist_e_.size()) > depth_)
    {
        hist_e_.erase(hist_e_.begin());
        hist_g_.erase(hist_g_.begin());
        hist_x_.erase(hist_x_.begin());
    }
    const int m = static_cast<int>(hist_e_.size());
    auto sd = [&]() -> RealMatrix { return e; };
    if (m == 1)
        return sd();

    const int nsys = m + 1;
    RealMatrix B = xt::zeros<double>({nsys, nsys});
    RealMatrix rhs = xt::zeros<double>({nsys, 1});
    fill_diis_B_ge(B, hist_g_, hist_e_, /*s=*/1.0, m);
    for (int i = 0; i < m; ++i)
    {
        B(i, m) = 1.0;
        B(m, i) = 1.0;
    }
    B(m, m) = 0.0;
    rhs(m, 0) = 1.0;

    bool do_sd = false;
    RealMatrix coeffs;
    try
    {
        coeffs = xt::linalg::solve(B, rhs);
    }
    catch (...)
    {
        do_sd = true;
    }

    RealMatrix d = xt::zeros<double>(g.shape());
    if (!do_sd)
    {
        for (int i = 0; i < m; ++i)
        {
            const double ci = coeffs(i, 0);
            if (!std::isfinite(ci))
            {
                do_sd = true;
                break;
            }
            d = d + ci * hist_e_[static_cast<std::size_t>(i)];
        }
        // The direction must go downhill.
        if (frob(g, d) >= 0.0)
            do_sd = true;
    }
    if (do_sd)
        d = sd();
    return d;
}

double OtLineSearch::minimize(double start, double slope, double band_step, const std::function<double(double)>& energy)
{
    constexpr double kLongest = 2.0;
    constexpr double kDecrease = 1e-4;
    constexpr double kAccuracy = 0.3;     // of the step
    constexpr double kResolution = 1e-10; // Changes of the energy below it are noise [Ha].
    constexpr int kTrials = 50;
    double step = std::min(ratio_ * band_step, kLongest);
    for (int trial = 1;; ++trial)
    {
        const double e = energy(step);
        const double curvature = 2.0 * (e - start - slope * step) / (step * step);
        const double predicted = curvature > 0.0 ? -slope / curvature : kLongest;
        const double best = std::min(std::clamp(predicted, 0.1 * step, 4.0 * step), kLongest);
        const bool lower = e <= start + kDecrease * slope * step;
        const bool close = std::abs(best - step) <= kAccuracy * step || -slope * step < kResolution;
        if ((lower && (close || trial > 1)) || trial == kTrials)
        {
            ratio_ = std::clamp(step / band_step, 0.05, 4.0);
            return e;
        }
        step = lower ? best : std::min(best, 0.5 * step);
    }
}

// ── Complex (Bloch) OT ─────────────────────────────────────────────────────

namespace
{

using Cplx = std::complex<double>;

double c_sinc(double u)
{
    if (std::abs(u) < 1e-4)
    {
        const double u2 = u * u;
        return 1.0 - u2 / 6.0 + u2 * u2 / 120.0;
    }
    return std::sin(u) / u;
}

} // namespace

linalg::CplxMatrix ot_parameterize_k(const linalg::CplxMatrix& C0, const linalg::CplxMatrix& x,
                                     const linalg::CplxMatrix& S)
{
    const linalg::CplxMatrix G = linalg::c_dagger_mul(x, linalg::c_mul(S, x));
    const linalg::CplxMatrix cosU =
        linalg::herm_function(G, [](double t) { return std::cos(std::sqrt(std::max(t, 0.0))); });
    const linalg::CplxMatrix sincU =
        linalg::herm_function(G, [](double t) { return c_sinc(std::sqrt(std::max(t, 0.0))); });
    return linalg::c_mul(C0, cosU) + linalg::c_mul(x, sincU);
}

OtPrecondSingleInverseK::OtPrecondSingleInverseK(const linalg::CplxMatrix& H, const linalg::CplxMatrix& S,
                                                 const linalg::CplxMatrix& C)
{
    // Simplified H + a S form for multi-k (FULL_KINETIC path preferred there).
    const linalg::CplxMatrix eps = linalg::c_dagger_mul(C, linalg::c_mul(H, C));
    std::vector<double> theta;
    linalg::CplxMatrix V;
    linalg::eigh_hermitian(eps, theta, V);
    double lambda_lo = theta.empty() ? 0.0 : theta[0];
    for (double t : theta)
        lambda_lo = std::min(lambda_lo, t);
    const double a = -lambda_lo + 1.0;
    const linalg::CplxMatrix M = H + a * S;
    m_inv_ = linalg::herm_function(M, [](double t) { return t > 1e-8 ? 1.0 / t : 0.0; });
}

linalg::CplxMatrix OtPrecondSingleInverseK::apply(const linalg::CplxMatrix& g) const
{
    return linalg::c_mul(m_inv_, g);
}

} // namespace ATV::cpu::gpw::internal
