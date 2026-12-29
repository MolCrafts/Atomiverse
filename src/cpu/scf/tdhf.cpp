#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/tdhf.cpp
/// @brief TDHFPack plus the response objects that are not mean-field methods:
///        `TDA`, `TDHF`, `TDDFT` (`rks.TDDFT` / `uks.TDDFT`), `SfTDA` /
///        `SfTDHF`. @see internal/tdhf_pack.h, tdhf.h.

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/tdhf_pack.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/basis_eval.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "atomiverse/cpu/scf/internal/stability.h"
#include "atomiverse/cpu/scf/internal/tda_gradient.h"
#include "atomiverse/cpu/scf/internal/tda_nac.h"
#include "atomiverse/cpu/scf/internal/unrestricted_casida.h"
#include "atomiverse/cpu/scf/internal/xc_response_kernel.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/scf/uks.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace ATV::cpu::scf
{
namespace internal
{

namespace
{

/// Negative-ω² guard [Hartree²]: a reduced-RPA eigenvalue below −kOmega2Tol
/// is a genuine channel instability (imaginary ω) and throws; the band
/// [−kOmega2Tol, +kOmega2Tol] is a numerically-zero root whose ω^{∓1/2}
/// back-substitution is ill-conditioned and throws too. No fallback.
constexpr double kOmega2Tol = 1e-10;

/// Positive-definiteness floor on (A − B) eigenvalues [Hartree]: the
/// Hermitian reduction needs (A − B)^{±1/2}.
constexpr double kAmBFloor = 1e-10;

/// Davidson residual threshold ‖r‖₂ [Hartree] per root.
constexpr double kDavidsonResTol = 1e-9;

/// Davidson expansion-vector survival threshold after orthogonalization.
constexpr double kNewDirTol = 1e-10;

double vdot(const auto& a, const auto& b)
{
    double s = 0.0;
    for (std::size_t r = 0; r < a.size(); ++r)
        s += a(r) * b(r);
    return s;
}

/// Two modified-Gram-Schmidt passes of t against the orthonormal set V;
/// returns the surviving norm (0 ⇒ no new direction) and normalizes t.
double orthonormalize_against(RealVector& t, auto&& V)
{
    for (int pass = 0; pass < 2; ++pass)
    {
        for (const auto& v : V)
        {
            const double proj = vdot(v, t);
            for (std::size_t r = 0; r < t.size(); ++r)
                t(r) -= proj * v(r);
        }
    }
    const double tn = std::sqrt(vdot(t, t));
    if (tn < kNewDirTol)
        return 0.0;
    for (std::size_t r = 0; r < t.size(); ++r)
        t(r) /= tn;
    return tn;
}

void append_direction(RealMatrix& V, int& m, RealVector& t)
{
    auto basis = std::views::iota(0, m) | std::views::transform([&](int j) { return xt::view(V, xt::all(), j); });
    if (orthonormalize_against(t, basis) > 0.)
    {
        xt::view(V, xt::all(), m) = t;
        ++m;
    }
}

void complete_xc_span(RealMatrix& V, int& m)
{
    const int n = static_cast<int>(V.shape(0));
    const int first = m;
    // A finite-difference XC residual can lie entirely in the span.
    // Complete its symmetric projection with independent coordinates.

    RealVector t = xt::zeros<double>({n});
    for (int r = 0; r < n && m == first; ++r)
    {
        t.fill(0.);
        t(r) = 1.;
        append_direction(V, m, t);
    }
}

/// Deterministic Davidson seeds: coordinate vectors of the k smallest
/// entries of `diag` (ties break to the lowest index).
std::vector<int> seed_indices(const RealVector& diag, int k)
{
    const int n = static_cast<int>(diag.size());
    std::vector<int> order(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        order[static_cast<std::size_t>(i)] = i;
    std::ranges::stable_sort(order, [&](int p, int q) { return diag(p) < diag(q); });
    order.resize(static_cast<std::size_t>(k));
    return order;
}

/// @brief Rotations that seed a Davidson space.
///
/// A single coordinate can converge in the wrong symmetry sector, so the whole near-degenerate frontier of the
/// independent-particle gaps is included. Interactions can push a frontier excitation above an uncoupled state
/// outside the gap window, so the lowest rotations of the coupled diagonal are included too.
/// @param gaps Triplet diagonal without exchange: exactly the independent-particle gaps [Ha].
/// @param diag Coupled diagonal [Ha].
xt::xtensor<bool, 1> seed_rotations(const RealVector& gaps, const RealVector& diag, int k, const std::string& what)
{
    for (std::size_t r = 0; r < gaps.size(); ++r)
    {
        if (!std::isfinite(gaps(r)) || !std::isfinite(diag(r)))
            throw std::runtime_error(what + ": nonfinite diagonal");
    }
    const double cutoff = gaps(seed_indices(gaps, k).back()) + 1e-3; // Ha
    xt::xtensor<bool, 1> seeds = gaps <= cutoff;
    for (int r : seed_indices(diag, k))
        seeds(r) = true;
    return seeds;
}

/// @brief Write one unit vector per seed into V and return their number.
int place_seeds(const xt::xtensor<bool, 1>& seeds, RealMatrix& V)
{
    int m = 0;
    for (std::size_t r = 0; r < seeds.size(); ++r)
    {
        if (seeds(r))
            V(r, m++) = 1.0;
    }
    return m;
}

/// @brief Divide a residual by ω minus the diagonal, kept away from zero.
void precondition_residual(RealVector& t, double omega, const RealVector& diag)
{
    for (std::size_t r = 0; r < t.size(); ++r)
    {
        double denom = omega - diag(r);
        if (std::abs(denom) < 1e-8)
            denom = denom < 0.0 ? -1e-8 : 1e-8;
        t(r) /= denom;
    }
}

/// @brief One unconverged residual and the excitation energy it belongs to.
struct Residual
{
    double omega;
    RealVector vector;
};

/// @brief Add the preconditioned residuals to the first m columns of V, or the
///        plain ones when no preconditioned one is independent.
void expand_basis(RealMatrix& V, int& m, const std::vector<Residual>& residuals, const RealVector& diag)
{
    const int cap = static_cast<int>(V.shape()[1]);
    const int first = m;
    for (const bool precondition : {true, false})
    {
        for (const Residual& residual : residuals)
        {
            if (m == cap)
                break;
            RealVector t = residual.vector;
            if (precondition)
                precondition_residual(t, residual.omega, diag);
            append_direction(V, m, t);
        }
        if (m > first)
            break;
    }
}

/// @brief Mirror columns first to m of a projected matrix, averaged with their rows when both are known.
void symmetrize_columns(RealMatrix& projected, int first, int m, bool average)
{
    for (int j = first; j < m; ++j)
    {
        for (int i = 0; i <= j; ++i)
        {
            double value = projected(i, j);
            if (average)
                value = 0.5 * (value + projected(j, i));
            if (!std::isfinite(value))
                throw std::runtime_error("TDHFPack::tda: nonfinite projection");
            projected(i, j) = projected(j, i) = value;
        }
    }
}

// The Hermitian reduction requires a positive definite A−B even when
// the lowest eigenvalue is close to zero. Never clamp an unstable mode.
auto checked_modes(const RealMatrix& M, const char* what)
{
    auto modes = xt::linalg::eigh(M);
    const auto& s = std::get<0>(modes);
    if (s(0) <= kAmBFloor)
    {
        throw std::runtime_error(std::string(what) +
                                 ": (A - B) is not positive definite "
                                 "(lowest eigenvalue = " +
                                 std::to_string(s(0)) +
                                 " Ha) — the Hermitian RPA reduction is undefined for this "
                                 "reference (no fallback)");
    }
    return modes;
}

/// The reduced-RPA ω² gate: negative beyond tolerance ⇒ channel instability
/// (imaginary ω), |ω²| ≈ 0 ⇒ ill-conditioned back-substitution. Throws.
void check_omega2(double w2, int root)
{
    if (w2 < -kOmega2Tol)
    {
        throw std::runtime_error("TDHFPack::rpa: reduced RPA eigenvalue omega^2 = " + std::to_string(w2) +
                                 " Ha^2 (root " + std::to_string(root) +
                                 ") is negative — the channel's (A + B) block is unstable and "
                                 "the full RPA excitation energy is imaginary; use tda() or "
                                 "reconverge the reference along the instability mode "
                                 "(no fallback)");
    }
    if (w2 <= kOmega2Tol)
    {
        throw std::runtime_error("TDHFPack::rpa: reduced RPA eigenvalue omega^2 = " + std::to_string(w2) +
                                 " Ha^2 (root " + std::to_string(root) +
                                 ") is numerically zero — the (X, Y) back-substitution is "
                                 "ill-conditioned (no fallback)");
    }
}

} // namespace

void TDHFPack::Roots::pack(ExcitedStatesResult& result, int no, int nv) const
{
    auto& [x, y] = result.amplitudes.emplace();
    const auto k = omega.size();
    const std::array shape{k, static_cast<std::size_t>(no), static_cast<std::size_t>(nv)};
    for (auto& block : x)
        block.resize(shape);
    for (auto& block : y)
        block = xt::zeros<double>(shape);
    const double sign = result.channel == ExcitationChannel::singlet ? 1.0 : -1.0;
    // Read adjacent roots in the column-major panels while keeping a small
    // set of destination rows hot during the occupied/virtual permutation.
    constexpr std::size_t tile = 8;
    for (std::size_t first = 0; first < k; first += tile)
        for (int i = 0; i < no; ++i)
            for (int a = 0; a < nv; ++a)
            {
                const int p = a * no + i;
                for (std::size_t s = first; s < std::min(k, first + tile); ++s)
                {
                    x[0](s, i, a) = X(s, p) / std::numbers::sqrt2;
                    x[1](s, i, a) = sign * x[0](s, i, a);
                    if (!result.tda)
                    {
                        y[0](s, i, a) = Y(s, p) / std::numbers::sqrt2;
                        y[1](s, i, a) = sign * y[0](s, i, a);
                    }
                }
            }
}

void TDHFPack::Roots::pack(ExcitedStatesResult& result, std::array<int, 2> no, std::array<int, 2> nv) const
{
    auto& [x, y] = result.amplitudes.emplace();
    int offset = 0;
    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const int end = offset + no[spin] * nv[spin];
        const std::array shape{omega.size(), static_cast<std::size_t>(no[spin]), static_cast<std::size_t>(nv[spin])};
        x[spin] = xt::reshape_view(xt::view(X, xt::all(), xt::range(offset, end)), shape);
        y[spin] = xt::reshape_view(xt::view(Y, xt::all(), xt::range(offset, end)), shape);
        offset = end;
    }
}

bool TdhfResidual::converged(bool singlet, int root, int count) const
{
    const double plus = std::sqrt(plus_squared);
    const double minus = std::sqrt(minus_squared);
    const double full = std::sqrt(0.5 * (plus_squared + minus_squared));
    const double scaled = full / std::sqrt(norm_squared);
    ATV_SCF_DEBUG("TDHF residual {} {}/{} metric={:.17g} plus={:.17g} "
                  "minus={:.17g} full={:.17g} scaled={:.17g} Ha",
                  singlet ? "singlet" : "triplet", root, count, metric, plus, minus, full, scaled);
    return std::abs(metric - 1) <= 1e-10 && plus < 1e-9 && minus < 1e-9 && full < 1e-9 && scaled < 1e-9;
}

void TDHFPack::set_dense_threshold(int n_rotations)
{
    if (n_rotations < 0)
        throw std::invalid_argument("TDHFPack: dense_threshold must be >= 0");
    dense_threshold_ = n_rotations;
}

void TDHFPack::check_n_states_(int n_states) const
{
    if (n_states < 1 || n_states > hessian_.n_ov())
    {
        throw std::invalid_argument("TDHFPack: n_states = " + std::to_string(n_states) +
                                    " outside [1, n_ov = " + std::to_string(hessian_.n_ov()) +
                                    "] — the rotation space has only n_ov roots (no fallback)");
    }
}

TDHFPack::Roots TDHFPack::tda(int n_states) const
{
    check_n_states_(n_states);
    return (hessian_.n_ov() <= dense_threshold_) ? tda_dense_(n_states) : tda_davidson_(n_states);
}

TDHFPack::Roots TDHFPack::rpa(int n_states, std::span<const Transition> pairs) const
{
    if (!pairs.empty() && pairs.size() != static_cast<std::size_t>(hessian_.n_ov()))
    {
        if (n_states < 1 || n_states > static_cast<int>(pairs.size()))
            throw std::invalid_argument("TDDFT: n_states outside selected transition space");
        auto compact = rpa_dense_(n_states, pairs);
        Roots out;
        out.omega = std::move(compact.omega);
        out.X = xt::zeros<double>({n_states, hessian_.n_ov()});
        out.Y = xt::zeros<double>({n_states, hessian_.n_ov()});
        for (std::size_t p = 0; p < pairs.size(); ++p)
        {
            const int index = pairs[p].a * hessian_.n_occ() + pairs[p].i;
            for (int s = 0; s < n_states; ++s)
            {
                out.X(s, index) = compact.X(s, p);
                out.Y(s, index) = compact.Y(s, p);
            }
        }
        return out;
    }
    check_n_states_(n_states);
    // A complete spectrum would seed Davidson with the entire basis.
    return (n_states == hessian_.n_ov() || hessian_.n_ov() <= dense_threshold_) ? rpa_dense_(n_states)
                                                                                : rpa_davidson_(n_states);
}

TDHFPack::Roots TDHFPack::tda_dense_(int n_states) const
{
    RealMatrix A = hessian_.dense_A(ch_, alpha_hf_);
    if (fxc_)
        A += fxc_->dense();
    auto [w, U] = xt::linalg::eigh(A); // ascending
    const std::size_t n = A.shape()[0];
    const auto k = static_cast<std::size_t>(n_states);
    Roots out;
    out.omega = xt::zeros<double>({k});
    out.X = xt::zeros<double>({k, n});
    out.Y = xt::zeros<double>({k, n});
    for (std::size_t s = 0; s < k; ++s)
    {
        out.omega(s) = w(s);
        for (std::size_t r = 0; r < n; ++r)
            out.X(s, r) = U(r, s);
    }
    return out;
}

TDHFPack::Roots TDHFPack::rpa_dense_(int n_states, std::span<const Transition> pairs) const
{
    RealMatrix Mp = hessian_.dense_plus(ch_, alpha_hf_, pairs);
    if (fxc_)
        Mp += 2.0 * fxc_->dense(pairs);
    // With A−B = U D Uᵀ, solve in its eigenbasis. Batching all roots
    // needs only the factors U√D and U/√D, never a full inverse.
    using linalg::internal::gemm;
    const int n = static_cast<int>(Mp.shape()[0]);
    const bool diagonal = !pairs.empty() && alpha_hf_ == 0;
    RealMatrix factor;
    RealMatrix U;
    RealVector scale_gap;
    if (diagonal)
    {
        // Pure KS: A-B is exactly the selected gap diagonal.
        scale_gap.resize({pairs.size()});
        for (int i = 0; i < n; ++i)
        {
            if (!(pairs[i].gap > kAmBFloor))
                throw std::runtime_error("TDDFT: nonpositive or singular selected orbital gap");
            scale_gap(i) = std::sqrt(pairs[i].gap);
        }
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
                Mp(i, j) *= scale_gap(i) * scale_gap(j);
        }
    }
    else
    {
        auto [d, modes] = checked_modes(hessian_.dense_minus(ch_, alpha_hf_, pairs), "TDHFPack::rpa");
        U = std::move(modes);
        factor = U;
        for (int j = 0; j < n; ++j)
        {
            const double scale = std::sqrt(d(j));
            for (int i = 0; i < n; ++i)
            {
                factor(i, j) *= scale;
                U(i, j) /= scale;
            }
        }
        RealMatrix M = RealMatrix::from_shape(Mp.shape());
        gemm('N', 'N', n, n, n, 1., Mp.data(), n, factor.data(), n, 0., M.data(), n);
        gemm('T', 'N', n, n, n, 1., factor.data(), n, M.data(), n, 0., Mp.data(), n);
    }
    for (int r = 0; r < n; ++r)
    {
        for (int c = r + 1; c < n; ++c)
        {
            const double v = 0.5 * (Mp(r, c) + Mp(c, r));
            Mp(r, c) = v;
            Mp(c, r) = v;
        }
    }
    auto [w2, Z] = xt::linalg::eigh(Mp); // ascending ω²

    Roots out;
    out.omega = xt::zeros<double>({n_states});
    const std::array<std::size_t, 2> shape{static_cast<std::size_t>(n_states), Mp.shape(0)};
    out.X.resize(shape);
    out.Y.resize(shape);
    // Store (X±Y)ᵀ in the output buffers before combining the two.
    if (!diagonal)
    {
        gemm('T', 'T', n_states, n, n, 1., Z.data(), n, factor.data(), n, 0., out.X.data(), n_states);
        gemm('T', 'T', n_states, n, n, 1., Z.data(), n, U.data(), n, 0., out.Y.data(), n_states);
    }
    for (int s = 0; s < n_states; ++s)
    {
        check_omega2(w2(s), s);
        out.omega(s) = std::sqrt(w2(s));
        const double scale = std::sqrt(out.omega(s));
        for (int r = 0; r < n; ++r)
        {
            const double xpy = (diagonal ? Z(r, s) * scale_gap(r) : out.X(s, r)) / scale;
            const double xmy = (diagonal ? Z(r, s) / scale_gap(r) : out.Y(s, r)) * scale;
            out.X(s, r) = 0.5 * (xpy + xmy);
            out.Y(s, r) = 0.5 * (xpy - xmy);
        }
    }
    return out;
}

TDHFPack::Roots TDHFPack::tda_davidson_(int n_states) const
{
    const int n = hessian_.n_ov();
    const int k = n_states;
    const RealVector diag = hessian_.tda_diagonal(ch_, alpha_hf_);
    const xt::xtensor<bool, 1> seeds =
        seed_rotations(hessian_.diagonal_plus(Channel::triplet, 0.0), diag, k, "TDHFPack::tda");
    const int max_iter = 300;

    using linalg::internal::gemm;
    const int seed_count = static_cast<int>(std::count(seeds.begin(), seeds.end(), true));
    const int cap = std::min(n, std::max(60, seed_count + 11 * k));
    const int guards = cap < n ? std::min(cap - k, std::max(2 * k, cap / 4)) : k;
    RealMatrix V = xt::zeros<double>({n, cap});
    RealMatrix W = xt::empty<double>({n, cap});
    RealMatrix projected = xt::zeros<double>({cap, cap});
    RealMatrix X = xt::empty<double>({n, guards});
    RealMatrix AX = xt::empty<double>({n, guards});
    std::vector<double> norms(k);
    int m = place_seeds(seeds, V);
    int first = 0;

    for (int iter = 0; iter < max_iter; ++iter)
    {
        hessian_.sigma_A(V, W, first, m, ch_, alpha_hf_);
        if (fxc_)
        {
            for (int j = first; j < m; ++j)
                xt::view(W, xt::all(), j) += fxc_->apply(xt::view(V, xt::all(), j));
        }

        // Only the new columns of VᵀW change. Symmetrize explicitly for
        // finite-difference XC, where the two projections can differ.
        gemm('T', 'N', m, m - first, n, 1., V.data(), n, &W(0, first), n, 0., &projected(0, first), cap);
        if (fxc_)
            gemm('T', 'N', m - first, first, n, 1., &V(0, first), n, W.data(), n, 0., &projected(first, 0), cap);
        symmetrize_columns(projected, first, m, fxc_ != nullptr);
        RealMatrix H = xt::view(projected, xt::range(0, m), xt::range(0, m));
        // In a complete basis the symmetric finite-difference XC operator
        // is V H Vᵀ. Test its residual using V H in place of the raw,
        // slightly nonsymmetric products. RHF always checks the direct A·X.
        if (fxc_ && m == n)
            gemm('N', 'N', n, n, n, 1., V.data(), n, H.data(), n, 0., W.data(), n);
        auto [w, S] = xt::linalg::eigh(H);
        const bool restart = cap < n && m + k > cap;
        const int keep = restart ? guards : k;
        gemm('N', 'N', n, keep, m, 1., V.data(), n, S.data(), m, 0., X.data(), n);
        gemm('N', 'N', n, keep, m, 1., W.data(), n, S.data(), m, 0., AX.data(), n);

        double worst = 0.;
        for (int s = 0; s < k; ++s)
        {
            double squared = 0.;
            for (int r = 0; r < n; ++r)
            {
                const double residual = AX(r, s) - w(s) * X(r, s);
                squared += residual * residual;
            }
            if (!std::isfinite(squared))
                throw std::runtime_error("TDHFPack::tda: nonfinite residual");
            norms[s] = std::sqrt(squared);
            worst = std::max(worst, norms[s]);
        }
        if (worst < kDavidsonResTol)
        {
            Roots out;
            out.omega = xt::view(w, xt::range(0, k));
            out.X = xt::transpose(xt::view(X, xt::all(), xt::range(0, k)));
            out.Y = xt::zeros<double>({k, n});
            return out;
        }

        if (restart)
        {
            // A(VS) = (AV)S. The retained projection is diagonal in the
            // Ritz basis, and there is room for a full correction block.
            m = keep;
            std::copy_n(X.data(), X.size(), V.data());
            std::copy_n(AX.data(), AX.size(), W.data());
            projected.fill(0.);
            for (int j = 0; j < m; ++j)
                projected(j, j) = w(j);
        }
        first = m;
        // Try unpreconditioned residuals if the projected corrections
        // collapse. Each surviving direction joins both Gram-Schmidt passes.
        std::vector<Residual> pending;
        for (int s = 0; s < k; ++s)
        {
            if (norms[s] >= kDavidsonResTol)
                pending.push_back({w(s), xt::view(AX, xt::all(), s) - w(s) * xt::view(X, xt::all(), s)});
        }
        expand_basis(V, m, pending, diag);
        if (fxc_ && m == first && m < cap)
            complete_xc_span(V, m);
        if (m == first)
        {
            throw std::runtime_error("TDHFPack::tda: Davidson stagnated above "
                                     "residual tolerance at dimension " +
                                     std::to_string(m) + " of " + std::to_string(n));
        }
    }
    throw std::runtime_error("TDHFPack::tda: Davidson did not converge in 300 iterations "
                             "(n_ov = " +
                             std::to_string(hessian_.n_ov()) + ") — no fallback");
}

namespace
{

/// @brief Extend H = VᵀWV by the columns from `border` on and return its symmetric part.
RealMatrix extend_projection(const RealMatrix& V, const RealMatrix& W, RealMatrix& H, int border, int m)
{
    using linalg::internal::gemm;
    const int n = static_cast<int>(V.shape()[0]);
    const int cap = static_cast<int>(H.shape()[0]);
    gemm('T', 'N', m, m - border, n, 1., V.data(), n, &W(0, border), n, 0., &H(0, border), cap);
    if (border)
        gemm('T', 'N', m - border, border, n, 1., &V(0, border), n, W.data(), n, 0., &H(border, 0), cap);
    for (int j = border; j < m; ++j)
    {
        for (int i = 0; i <= j; ++i)
        {
            const double a = .5 * (H(i, j) + H(j, i));
            if (!std::isfinite(a))
                throw std::runtime_error("TDHFPack::rpa: nonfinite projection");
            H(i, j) = H(j, i) = a;
        }
    }
    return {xt::view(H, xt::range(0, m), xt::range(0, m))};
}

/// Back-substituted Ritz pairs of one reduced RPA problem and the two residuals of each root:
///   r₁ = (A+B)(X+Y) − ω(X−Y),  r₂ = (A−B)(X−Y) − ω(X+Y).
struct RpaRitzPairs
{
    RealMatrix C, D;           ///< X+Y and X−Y of every mode in the Davidson basis.
    std::vector<double> omega; ///< [Ha]
    std::vector<RealVector> xpy, xmy, r1, r2;
    int pending = 0;                 ///< Residuals above the tolerance.
    double worst1 = 0., worst2 = 0.; ///< Largest residual norms of the requested roots.

    /// @brief Form root s from the basis V and its products with A±B.
    void resolve(int s, double w2, const RealMatrix& V, const RealMatrix& Wp, const RealMatrix& Wm, bool requested)
    {
        check_omega2(w2, s);
        const double om = std::sqrt(w2);
        if (!(om > 0.) || !std::isfinite(om))
            throw std::runtime_error("TDHFPack::rpa: invalid frequency");
        omega.push_back(om);
        auto c = xt::view(C, xt::all(), s);
        auto d = xt::view(D, xt::all(), s);
        c /= std::sqrt(om);
        d *= std::sqrt(om);
        const std::size_t n = V.shape()[0];
        RealVector xp = xt::zeros<double>({n});
        RealVector xm = xp;
        RealVector s1 = xp;
        RealVector s2 = xp;
        for (std::size_t p = 0; p < C.shape()[0]; ++p)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                xp(r) += c(p) * V(r, p);
                xm(r) += d(p) * V(r, p);
                s1(r) += c(p) * Wp(r, p);
                s2(r) += d(p) * Wm(r, p);
            }
        }
        RealVector rr1 = s1 - om * xm;
        RealVector rr2 = s2 - om * xp;
        const double norm1 = std::sqrt(vdot(rr1, rr1));
        const double norm2 = std::sqrt(vdot(rr2, rr2));
        if (!std::isfinite(norm1) || !std::isfinite(norm2))
            throw std::runtime_error("TDHFPack::rpa: nonfinite residual");
        if (requested)
        {
            worst1 = std::max(worst1, norm1);
            worst2 = std::max(worst2, norm2);
        }
        pending += static_cast<int>(norm1 >= kDavidsonResTol) + static_cast<int>(norm2 >= kDavidsonResTol);
        xpy.push_back(std::move(xp));
        xmy.push_back(std::move(xm));
        r1.push_back(std::move(rr1));
        r2.push_back(std::move(rr2));
    }

    /// @brief X and Y of the k lowest roots.
    [[nodiscard]] TDHFPack::Roots lowest(int k) const
    {
        const std::size_t n = xpy.front().size();
        TDHFPack::Roots out;
        out.omega = xt::zeros<double>({static_cast<std::size_t>(k)});
        out.X = xt::zeros<double>({static_cast<std::size_t>(k), n});
        out.Y = xt::zeros<double>({static_cast<std::size_t>(k), n});
        for (int s = 0; s < k; ++s)
        {
            out.omega(s) = omega[s];
            for (std::size_t r = 0; r < n; ++r)
            {
                out.X(s, r) = 0.5 * (xpy[s](r) + xmy[s](r));
                out.Y(s, r) = 0.5 * (xpy[s](r) - xmy[s](r));
            }
        }
        return out;
    }

    /// @brief Orthonormal coefficients of a restarted basis with at most `limit` vectors.
    ///
    /// Keeps both Ritz coordinates of the active roots before the guards.
    [[nodiscard]] RealMatrix restart_basis(int limit) const
    {
        const int active = static_cast<int>(omega.size());
        const int modes = static_cast<int>(C.shape()[1]);
        std::vector<RealVector> basis;
        for (int begin : {0, active})
        {
            const int end = begin == 0 ? active : modes;
            for (const RealMatrix* panel : {&C, &D})
            {
                for (int j = begin; j < end && static_cast<int>(basis.size()) < limit; ++j)
                {
                    RealVector t = xt::view(*panel, xt::all(), j);
                    if (orthonormalize_against(t, basis) > 0.)
                        basis.push_back(std::move(t));
                }
            }
        }
        RealMatrix S = xt::empty<double>({C.shape()[0], basis.size()});
        for (std::size_t j = 0; j < basis.size(); ++j)
            xt::view(S, xt::all(), j) = basis[j];
        return S;
    }
};

} // namespace

TDHFPack::Roots TDHFPack::rpa_davidson_(int n_states) const
{
    // Reduced-subspace RPA (Stratmann-Scuseria-Frisch 1998): expand ONE
    // orthonormal subspace V, project P = Vᵀ(A+B)V and Q = Vᵀ(A−B)V via σ±
    // products, and solve the ω² problem Q^{1/2} P Q^{1/2} z = ω² z densely
    // in the m-dimensional subspace only.
    const int n = hessian_.n_ov();
    const int k = n_states;
    const RealVector diag = hessian_.diagonal_plus(ch_, alpha_hf_);
    // Coupled residuals can add two directions per root and iteration.
    // Keep room for the low-root triplet expansion on the water trimer.
    const int max_subspace = std::min(n, std::max(128, 12 * k));
    const int max_iter = 300;

    using linalg::internal::gemm;
    const int cap = max_subspace;
    RealMatrix V = xt::zeros<double>({n, cap});
    RealMatrix Wp = V;
    RealMatrix Wm = V;
    RealMatrix projected_p = xt::zeros<double>({cap, cap});
    RealMatrix projected_q = projected_p;
    const RealVector gaps = hessian_.diagonal_plus(Channel::triplet, 0.);
    auto seeds = seed_rotations(gaps, diag, k, "TDHFPack::rpa");
    auto count = std::count(seeds.begin(), seeds.end(), true);
    if (count > cap)
        throw std::runtime_error("TDHFPack::rpa: frontier seed block exceeds Davidson capacity");
    // A residual cannot discover an orthogonal symmetry sector. Seed the
    // low-gap neighbours retained by thick restart as well as the requested
    // frontier, leaving space for a pair of corrections per active root.
    const int guards = std::min(n, std::max(16, 2 * k));
    for (int r : seed_indices(gaps, guards))
    {
        if (count >= cap - 2 * std::max(k, 4) && cap < n)
            break;
        if (!seeds(r))
        {
            seeds(r) = true;
            ++count;
        }
    }
    int m = place_seeds(seeds, V);
    int first = 0;
    int restarts = 0;
    bool rebuild = false;
    for (int iter = 0; iter < max_iter; ++iter)
    {
        hessian_.sigma_pair(V, Wp, Wm, first, m, ch_, alpha_hf_);
        if (fxc_)
        {
            for (int j = first; j < m; ++j)
                xt::view(Wp, xt::all(), j) += 2. * fxc_->apply(xt::view(V, xt::all(), j));
        }
        const int border = rebuild ? 0 : first;
        rebuild = false;
        const RealMatrix P = extend_projection(V, Wp, projected_p, border, m);
        const RealMatrix Q = extend_projection(V, Wm, projected_q, border, m);
        // As in TDA, the finite-difference XC response is defined by
        // its symmetric part. At full rank V P is its exact action.
        if (fxc_ && m == n)
            gemm('N', 'N', n, n, n, 1., V.data(), n, P.data(), n, 0., Wp.data(), n);
        checked_modes(Q, "TDHFPack::rpa(davidson)");
        const RealMatrix Qh = linalg::sym_power(Q, 0.5, kAmBFloor, "TDHFPack::rpa(davidson)");
        const RealMatrix Qih = linalg::sym_power(Q, -0.5, kAmBFloor, "TDHFPack::rpa(davidson)");
        RealMatrix M = xt::linalg::dot(Qh, RealMatrix(xt::linalg::dot(P, Qh)));
        for (int r = 0; r < m; ++r)
        {
            for (int c = r + 1; c < m; ++c)
            {
                const double v = 0.5 * (M(r, c) + M(c, r));
                M(r, c) = v;
                M(c, r) = v;
            }
        }
        auto [w2, Z] = xt::linalg::eigh(M);

        // A single unconverged sector can descend below an already
        // converged neighbour. Expand a small block around the target.
        // Two corrections per mode leave only six expansions between
        // restarts at eight modes. Expand four for small requests while
        // retaining the wider guard space for clustered roots.
        const int active = cap < n ? std::min(m, std::max(k, 4)) : k;
        const int modes = std::min(m, guards);
        RpaRitzPairs ritz;
        ritz.C = xt::empty<double>({m, modes});
        ritz.D = xt::empty<double>({m, modes});
        gemm('N', 'N', m, modes, m, 1., Qh.data(), m, Z.data(), m, 0., ritz.C.data(), m);
        gemm('N', 'N', m, modes, m, 1., Qih.data(), m, Z.data(), m, 0., ritz.D.data(), m);
        for (int s = 0; s < active; ++s)
            ritz.resolve(s, w2(s), V, Wp, Wm, s < k);

        ATV_SCF_DEBUG("RPA Davidson iter={} size={} pending={} plus={} minus={}", iter + 1, m, ritz.pending,
                      ritz.worst1, ritz.worst2);
        if (std::max(ritz.worst1, ritz.worst2) < kDavidsonResTol)
            return ritz.lowest(k);

        if (m + ritz.pending > cap && cap < n)
        {
            // A common rotation preserves the metric of both Ritz coordinates
            // and both cached Hessian actions.
            const RealMatrix S = ritz.restart_basis(std::min({2 * modes, cap - 2 * active, m}));
            const int kept = static_cast<int>(S.shape()[1]);
            if (kept < k)
                throw std::runtime_error("TDHFPack::rpa: lost Ritz rank");
            RealMatrix scratch = xt::empty<double>({n, kept});
            for (RealMatrix* panel : {&V, &Wp, &Wm})
            {
                gemm('N', 'N', n, kept, m, 1., panel->data(), n, S.data(), m, 0., scratch.data(), n);
                xt::view(*panel, xt::all(), xt::range(0, kept)) = scratch;
            }
            ++restarts;
            ATV_SCF_DEBUG("RPA restart={} old={} pending={} kept={} plus={} minus={}", restarts, m, ritz.pending, kept,
                          ritz.worst1, ritz.worst2);
            m = kept;
            rebuild = true;
        }
        first = m;
        std::vector<Residual> pending;
        for (int s = 0; s < active; ++s)
        {
            for (const RealVector* r : {&ritz.r1[s], &ritz.r2[s]})
            {
                if (std::sqrt(vdot(*r, *r)) >= kDavidsonResTol)
                    pending.push_back({ritz.omega[s], *r});
            }
        }
        expand_basis(V, m, pending, diag);
        if (fxc_ && m == first && m < cap)
            complete_xc_span(V, m);
        if (m == first)
        {
            throw std::runtime_error("TDHFPack::rpa: unresolved residuals with "
                                     "no independent correction");
        }
    }
    throw std::runtime_error("TDHFPack::rpa: Davidson did not converge in 300 iterations "
                             "(n_ov = " +
                             std::to_string(hessian_.n_ov()) + ") — no fallback");
}

} // namespace internal

// ── TDA / TDHF / TDDFT / SfTDA (not members of the mean field) ───────────

namespace
{

internal::Channel internal_channel(ExcitationChannel ch)
{
    return (ch == ExcitationChannel::triplet) ? internal::Channel::triplet : internal::Channel::singlet;
}

/// Exact-exchange fraction of a closed-shell KS reference, after rejecting
/// functionals whose response kernel is not implemented. Checked before the
/// SCF-result gate so an unsupported request fails without a reference.
xc::RshExchangeParams rks_response_exchange(const RKS& mf, bool tda)
{
    if (mf.vv10())
        throw std::invalid_argument("TDDFT/TDA: the VV10 response kernel is not implemented");
    if (mf.xc() == xc::XCType::Custom)
    {
        throw std::invalid_argument("TDDFT/TDA: custom XC second-derivative "
                                    "kernels are not implemented");
    }
    auto rsh = xc::rsh_exchange_params(mf.xc());
    if (rsh.beta != 0.0 && !(tda && mf.xc() == xc::XCType::CAMB3LYP))
    {
        throw std::invalid_argument(std::string(tda ? "TDA<RKS>::solve" : "TDDFT<RKS>::solve") +
                                    ": range-separated exact exchange (erf-attenuated K) has no "
                                    "response kernel; refusing to drop it (no fallback)");
    }
    if (mf.exact_exchange())
        rsh.alpha = *mf.exact_exchange();
    return rsh;
}

/// Dense Hermitian RPA from explicit A, B (Casida full LR-TDDFT). Same
/// reduction as TDHFPack::rpa_dense_: (A−B)^{±1/2} factors + ω² gate.
internal::TDHFPack::Roots rpa_from_ab(const RealMatrix& A, const RealMatrix& B, int n_states)
{
    constexpr double kFloor = 1e-10;
    constexpr double kW2Tol = 1e-10;
    const std::size_t n = A.shape()[0];
    if (A.shape()[1] != n || B.shape()[0] != n || B.shape()[1] != n)
        throw std::invalid_argument("rpa_from_ab: A/B must be square and equal");
    if (n_states < 1 || static_cast<std::size_t>(n_states) > n)
        throw std::invalid_argument("rpa_from_ab: n_states outside [1, n]");

    RealMatrix Mp = A + B;
    RealMatrix Mm = A - B;
    for (std::size_t r = 0; r < n; ++r)
    {
        for (std::size_t c = r + 1; c < n; ++c)
        {
            const double vp = 0.5 * (Mp(r, c) + Mp(c, r));
            Mp(r, c) = vp;
            Mp(c, r) = vp;
            const double vm = 0.5 * (Mm(r, c) + Mm(c, r));
            Mm(r, c) = vm;
            Mm(c, r) = vm;
        }
    }

    // (A−B)^{p} via the shared linalg::sym_power, guarding positive-
    // definiteness first (the primitive CLAMPS; keep the throw so behavior is
    // unchanged — see the file-scope sym_power note above).
    auto make_power = [&](const RealMatrix& M, double p) {
        auto [s, U] = xt::linalg::eigh(M);
        (void)U;
        if (s(0) <= kFloor)
        {
            throw std::runtime_error("TDDFT<UKS>::solve: (A - B) is not positive definite "
                                     "(lowest eigenvalue = " +
                                     std::to_string(s(0)) + " Ha) — Hermitian RPA reduction undefined (no fallback)");
        }
        return linalg::sym_power(M, p, kFloor, "TDDFT<UKS>::solve");
    };

    const RealMatrix T = make_power(Mm, 0.5);
    const RealMatrix Ti = make_power(Mm, -0.5);
    RealMatrix M = xt::linalg::dot(T, RealMatrix(xt::linalg::dot(Mp, T)));
    for (std::size_t r = 0; r < n; ++r)
    {
        for (std::size_t c = r + 1; c < n; ++c)
        {
            const double v = 0.5 * (M(r, c) + M(c, r));
            M(r, c) = v;
            M(c, r) = v;
        }
    }
    auto [w2, Z] = xt::linalg::eigh(M);

    const auto k = static_cast<std::size_t>(n_states);
    internal::TDHFPack::Roots out;
    out.omega = xt::zeros<double>({k});
    out.X = xt::zeros<double>({k, n});
    out.Y = xt::zeros<double>({k, n});
    for (std::size_t s = 0; s < k; ++s)
    {
        if (w2(s) < -kW2Tol)
        {
            throw std::runtime_error("TDDFT<UKS>::solve: reduced RPA omega^2 = " + std::to_string(w2(s)) +
                                     " Ha^2 (root " + std::to_string(s) +
                                     ") is negative — imaginary excitation energy (no fallback)");
        }
        if (w2(s) <= kW2Tol)
        {
            throw std::runtime_error("TDDFT<UKS>::solve: reduced RPA omega^2 = " + std::to_string(w2(s)) +
                                     " Ha^2 (root " + std::to_string(s) + ") is numerically zero (no fallback)");
        }
        const double omega = std::sqrt(w2(s));
        out.omega(s) = omega;
        for (std::size_t r = 0; r < n; ++r)
        {
            double xpy = 0.0;
            double xmy = 0.0;
            for (std::size_t c = 0; c < n; ++c)
            {
                xpy += T(r, c) * Z(c, s);
                xmy += Ti(r, c) * Z(c, s);
            }
            xpy /= std::sqrt(omega);
            xmy *= std::sqrt(omega);
            out.X(s, r) = 0.5 * (xpy + xmy);
            out.Y(s, r) = 0.5 * (xpy - xmy);
        }
    }
    return out;
}

/// Package pack roots into the public result: eV energies for both
/// channels; singlet channel adds length-gauge transition dipoles through
/// the MultipoleIntegrals kernel (μ_0n = √2 Σ_ia (X+Y)_ia ⟨i|r|a⟩)
/// and f = (2/3)·ω[Ha]·|μ|²; the triplet channel is spin-forbidden (μ = 0,
/// f = 0).
ExcitedStatesResult excited_states_result(const SlaterDeterminant& det, const internal::IntegralView& pack,
                                          const internal::TDHFPack::Roots& roots, ExcitationChannel channel,
                                          bool tda_flag)
{
    const std::size_t k = roots.omega.size();
    ExcitedStatesResult out;
    out.channel = channel;
    out.tda = tda_flag;
    out.energy_ev.resize(k);
    out.oscillator_strength.assign(k, 0.0);
    out.transition_dipole_au = xt::zeros<double>({k, static_cast<std::size_t>(3)});
    for (std::size_t s = 0; s < k; ++s)
        out.energy_ev[s] = roots.omega(s) * units::kHartreeInEv;
    // occ/virt split by occupation (f = 1 ⇔ occupied) — the same
    // convention as OrbitalHessian's composite index p = a·n_occ + i.
    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const RealVector& f = det.occupations(SlaterDeterminant::Spin::alpha);
    const std::size_t n_ao = C.shape()[0];
    const int n_mo = static_cast<int>(C.shape()[1]);
    std::vector<int> occ;
    std::vector<int> virt;
    for (int p = 0; p < n_mo; ++p)
        (f(p) > 0.0 ? occ : virt).push_back(p);
    const int no = static_cast<int>(occ.size());
    const int nv = static_cast<int>(virt.size());

    roots.pack(out, no, nv);
    if (channel == ExcitationChannel::triplet)
        return out; // spin-forbidden from the singlet ground state

    // AO dipole matrices (engine Cartesian convention; spherical bases
    // sandwich with the pack's c2s), origin at 0 — transition moments
    // between orthogonal states are origin-independent.
    const double origin[3] = {0.0, 0.0, 0.0};
    const MultipoleIntegrals mi{pack.shells.data(), static_cast<int>(pack.shells.size()), origin};

    RealMatrix Co = xt::zeros<double>({n_ao, static_cast<std::size_t>(no)});
    RealMatrix Cv = xt::zeros<double>({n_ao, static_cast<std::size_t>(nv)});
    for (int i = 0; i < no; ++i)
    {
        for (std::size_t mu = 0; mu < n_ao; ++mu)
            Co(mu, static_cast<std::size_t>(i)) = C(mu, static_cast<std::size_t>(occ[static_cast<std::size_t>(i)]));
    }
    for (int a = 0; a < nv; ++a)
    {
        for (std::size_t mu = 0; mu < n_ao; ++mu)
            Cv(mu, static_cast<std::size_t>(a)) = C(mu, static_cast<std::size_t>(virt[static_cast<std::size_t>(a)]));
    }

    for (int axis = 0; axis < 3; ++axis)
    {
        xt::xtensor<double, 2> D = mi.dipole(axis);
        if (pack.spherical())
        {
            const auto& c2s = pack.c2s;
            D = xt::linalg::dot(xt::transpose(c2s), xt::xtensor<double, 2>(xt::linalg::dot(D, c2s)));
        }
        // ⟨φ_i|r_axis|φ_a⟩ = (C_occᵀ D C_virt)_(i,a).
        const RealMatrix d_mo = xt::linalg::dot(xt::transpose(Co), RealMatrix(xt::linalg::dot(D, Cv)));
        for (std::size_t s = 0; s < k; ++s)
        {
            double mu_s = 0.0;
            for (int a = 0; a < nv; ++a)
            {
                for (int i = 0; i < no; ++i)
                {
                    const auto p = static_cast<std::size_t>(a) * no + i;
                    mu_s += (roots.X(s, p) + roots.Y(s, p)) * d_mo(i, a);
                }
            }
            out.transition_dipole_au(s, axis) = std::numbers::sqrt2 * mu_s;
        }
    }
    for (std::size_t s = 0; s < k; ++s)
    {
        const double mu2 = out.transition_dipole_au(s, 0) * out.transition_dipole_au(s, 0) +
                           out.transition_dipole_au(s, 1) * out.transition_dipole_au(s, 1) +
                           out.transition_dipole_au(s, 2) * out.transition_dipole_au(s, 2);
        out.oscillator_strength[s] = (2.0 / 3.0) * roots.omega(s) * mu2;
    }
    return out;
}

} // namespace

template <typename Method>
TDA<Method>::TDA(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
ExcitedStatesResult TDA<Method>::solve(int n_states, ExcitationChannel channel) const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("TDA::solve: no SCF result — call calc_energy(frame) first");
    const SlaterDeterminant& det = mf.determinant();
    const internal::IntegralView pack = mf.integral_view_();
    const auto* cache = pack.spherical() ? nullptr : mf.post_hf_coulomb_cache_();
    xt::xtensor<double, 4> scratch;
    if (!cache && !pack.ERI.size())
        scratch = pack.eri_working();
    const internal::OrbitalHessian hessian{det, pack.ERI.size() ? pack.ERI : scratch, cache};
    const internal::TDHFPack tdhf_pack{hessian, internal_channel(channel)};
    return excited_states_result(det, pack, tdhf_pack.tda(n_states), channel,
                                 /*tda_flag=*/true);
}

template <>
ExcitedStatesResult TDA<RKS>::solve(int n_states, ExcitationChannel channel) const
{
    const RKS& mf = *mf_;
    const auto exchange = rks_response_exchange(mf, true);
    if (!mf.has_result())
        throw std::runtime_error("TDA::solve: no SCF result — call calc_energy(frame) first");
    const SlaterDeterminant& det = mf.determinant();
    const internal::IntegralView pack = mf.integral_view_();
    const auto* cache = pack.spherical() ? nullptr : mf.post_hf_coulomb_cache_();
    xt::xtensor<double, 4> scratch;
    if (!cache && !pack.ERI.size())
        scratch = pack.eri_working();
    const internal::OrbitalHessian hessian{
        det, pack.ERI.size() ? pack.ERI : scratch, cache, mf.response_exchange_(), exchange.beta, exchange.mu};
    const internal::Channel ch = internal_channel(channel);

    // Casida TDA on the KS reference (Hirata & Head-Gordon 1999; Dreuw &
    // Head-Gordon 2005): Both channels additionally subtract β(ij|ab)μ for
    // CAM-B3LYP.
    //   ¹A = δε + 2(ia|jb) − α_hf (ij|ab) + (ia|f_αα+f_αβ|jb)
    //   ³A = δε            − α_hf (ij|ab) + (ia|f_αα−f_αβ|jb)
    const auto grid_atoms = pack.elemental_atoms();
    const MolecularGrid grid(grid_atoms.data(), static_cast<int>(grid_atoms.size()), mf.grid_level(), mf.n_radial(),
                             mf.n_angular());
    const internal::XcResponseKernel fxc{det, pack, mf.xc(), grid, ch};
    const internal::TDHFPack solver{hessian, ch, exchange.alpha, &fxc};
    auto out = excited_states_result(det, pack, solver.tda(n_states), channel,
                                     /*tda_flag=*/true);
    out.alda = mf.xc() == xc::XCType::LSDA;
    return out;
}

template <>
ExcitedStatesResult TDDFT<RKS>::solve(int n_states, ExcitationChannel channel) const
{
    return restricted(n_states, channel, {}, {});
}

template <>
ExcitedStatesResult TDDFT<RKS>::cvs(int n_states, int n_core, ExcitationChannel channel) const
{
    return restricted(n_states, channel, n_core, {});
}

template <>
ExcitedStatesResult TDDFT<RKS>::rew(int n_states, double min_ev, double max_ev, ExcitationChannel channel) const
{
    return restricted(n_states, channel, {}, std::array{min_ev, max_ev});
}

template <typename Method>
ExcitedStatesResult TDDFT<Method>::restricted(int n_states, ExcitationChannel channel, std::optional<int> core,
                                              std::optional<std::array<double, 2>> window) const
    requires std::same_as<Method, RKS>
{
    const RKS& mf = *mf_;
    const double alpha_hf = rks_response_exchange(mf, false).alpha;
    if (!mf.has_result())
        throw std::runtime_error("TDDFT::solve: no SCF result — call calc_energy(frame) first");
    if ((core || window) && !mf.converged())
        throw std::runtime_error("Selected TDDFT requires a converged RKS solve");
    const SlaterDeterminant& det = mf.determinant();
    const internal::IntegralView pack = mf.integral_view_();
    const xt::xtensor<double, 4> eri = (pack.ERI.size() > 0) ? pack.ERI : pack.eri_working();
    const internal::OrbitalHessian hessian{det, eri};
    std::optional<internal::TransitionSpace> selection;
    if (core)
        selection.emplace(hessian.occupied_energies(), hessian.virtual_energies(), *core);
    if (window)
        selection.emplace(hessian.occupied_energies(), hessian.virtual_energies(), (*window)[0], (*window)[1]);
    const auto pairs = selection ? selection->pairs() : std::span<const internal::Transition>{};
    const internal::Channel ch = internal_channel(channel);

    // Full Casida A/B with exact-exchange fraction α_hf and the adiabatic
    // kernel on both A and B.
    const auto grid_atoms = pack.elemental_atoms();
    const MolecularGrid grid(grid_atoms.data(), static_cast<int>(grid_atoms.size()), mf.grid_level(), mf.n_radial(),
                             mf.n_angular());
    const internal::XcResponseKernel fxc{det, pack, mf.xc(), grid, ch};
    const internal::TDHFPack solver{hessian, ch, alpha_hf, &fxc};
    auto out = excited_states_result(det, pack, solver.rpa(n_states, pairs), channel,
                                     /*tda_flag=*/false);
    out.alda = mf.xc() == xc::XCType::LSDA;
    return out;
}

template <>
std::vector<double> TDA<RHF>::calc_forces(cpu::Frame& frame, int state, double h, bool analytic) const
{
    if (state < 0 || state == std::numeric_limits<int>::max())
        throw std::invalid_argument("TDA::calc_forces: state out of range");
    if (!analytic && (!(h > 0) || !std::isfinite(h)))
        throw std::invalid_argument("TDA::calc_forces: h must be finite and positive");
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        const units::Conversion length(source.length(), native.length());
        auto result = units::evaluate_in(frame, "electronic",
                                         [&](Frame& work) { return calc_forces(work, state, length(h), analytic); });
        const units::Conversion force(native.force(), source.force());
        for (auto& value : result)
            value = force(value);
        return result;
    }
    const RHF& src = *mf_;

    if (src.periodic() || src.solvent_eps_ > 0 || src.x2c() || !src.ghost_atoms().empty() || !src.ecp().empty() ||
        src.density_fitting() != RI::None || src.coulomb() != Coulomb::Direct || src.mom() != MomStyle::Off ||
        !src.point_charges().empty() || src.dispersion() || src.external_field() != std::array<double, 3>{} ||
        src.is_cpmd() || src.is_xl_bomd())
        throw std::invalid_argument("TDA::calc_forces requires canonical all-electron vacuum RHF");

    auto converge = [&src](RHF& probe, const Frame& geometry) {
        probe.copy_settings_(src);
        probe.calc_energy(geometry);
        if (probe.integral_view_().has_ecp)
            throw std::invalid_argument("TDA::calc_forces requires an all-electron basis");
        if (!probe.converged())
            throw std::runtime_error("TDA::calc_forces: SCF did not converge");
    };
    if (analytic)
    {
        RHF probe{src.basis(), src.charge()};
        converge(probe, frame);
        const auto pack = probe.integral_view_();
        internal::ExactJK local;
        const auto* jk = probe.post_hf_coulomb_cache_();
        if (!jk)
        {
            local.prepare(pack, src.max_memory_mb());
            if (!local.cached())
            {
                throw std::runtime_error("TDA::calc_forces needs packed "
                                         "Coulomb integrals. Increase RHF "
                                         "max_memory_mb.");
            }
            jk = &local;
        }
        return internal::tda_analytic_forces(pack, *jk, probe.determinant(), state);
    }
    Frame work(frame);
    auto energy = [&] {
        RHF probe{src.basis(), src.charge()};
        converge(probe, work);
        return probe.energy() * units::kHartreeInEv + TDA<RHF>{probe}.solve(state + 1).energy_ev.at(state);
    };
    std::vector<double> forces(std::size_t{3} * frame.nlocal());
    StorageReal* coords[3] = {work.span(kAtom_x), work.span(kAtom_y), work.span(kAtom_z)};
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        for (int d = 0; d < 3; ++d)
        {
            const double x = coords[d][a];
            coords[d][a] = x + h;
            const double plus = energy();
            coords[d][a] = x - h;
            const double minus = energy();
            coords[d][a] = x;
            forces[3 * a + d] = (minus - plus) / (2 * h);
        }
    }
    return forces;
}

namespace
{
/// @brief Make the first component above 1e-8 positive: the sign of an ordered pair of states is free.
void fix_pair_phase(std::vector<double>& d)
{
    const auto first = std::ranges::find_if(d, [](double v) { return std::fabs(v) > 1e-8; });
    if (first == d.end() || !(*first < 0.0))
        return;
    for (double& w : d)
        w = -w;
}
} // namespace

template <>
std::vector<double> TDA<RHF>::nac_vectors(cpu::Frame& frame, int state_i, int state_j) const
{
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        auto work = units::convert(frame, "electronic");
        auto result = nac_vectors(work, state_i, state_j);
        const auto one = native.length() / native.length();
        const units::Conversion inverse_length(one / native.length(), one / source.length());
        for (auto& value : result)
            value = inverse_length(value);
        return result;
    }
    const RHF& src = *mf_;

    const int lo = std::min(state_i, state_j);
    const int hi = std::max(state_i, state_j);
    const bool swap = state_i > state_j;
    if (lo < 0 || lo == hi)
        throw std::invalid_argument("TDA NAC: distinct nonnegative roots required");
    if (src.periodic() || src.density_fitting() != RI::None || src.coulomb() != Coulomb::Direct ||
        src.mom() != MomStyle::Off || src.is_cpmd() || src.is_xl_bomd() || src.solvent_eps_ != 0 || src.mpi())
        throw std::invalid_argument("TDA NAC requires molecular exact-integral Aufbau RHF");

    // Keep the central shell storage alive. Each displaced solve owns its
    // history, so neither a failed solve nor a prior run affects the next.
    Frame work(frame);
    int occupied = 0;
    auto solve = [&](RHF& r) {
        r.copy_settings_(src);
        r.set_compute_force(false);
        r.calc_energy(work);
        if (!r.converged())
            throw std::runtime_error("TDA NAC: RHF did not converge");
        // Use the same packed Coulomb integrals as this geometry's RHF
        // solve. Direct builds without a cache still need the dense ERIs.
        const auto* cache = r.post_hf_coulomb_cache_();
        if (!cache)
            r.materialize_eri_();
        const auto pack = r.integral_view_();
        const auto& det = r.determinant();
        const internal::OrbitalHessian hessian{det, pack.ERI, cache};
        if (hi >= hessian.n_ov())
            throw std::invalid_argument("TDA NAC: root out of range");
        if (occupied && occupied != hessian.n_occ())
            throw std::runtime_error("TDA NAC: occupations changed");
        occupied = hessian.n_occ();
        const internal::TDHFPack solver{hessian, internal::Channel::singlet};
        const auto roots = solver.tda(hi + 1 + std::min(2, hessian.n_ov() - hi - 1));
        for (size_t k = 0; k < roots.omega.size(); ++k)
        {
            if (!(roots.omega(k) > 0.001) || (k && !(roots.omega(k) - roots.omega(k - 1) > 1e-6)))
                throw std::runtime_error("TDA NAC: unstable or unresolved roots");
        }
        const auto spin = SlaterDeterminant::Spin::alpha;
        const auto& f = det.occupations(spin);
        const auto& c = det.coefficients(spin);
        RealMatrix ordered = xt::empty_like(c);
        int i = 0;
        int a = occupied;
        for (size_t k = 0; k < f.size(); ++k)
        {
            int col = f(k) > 0 ? i++ : a++;
            for (size_t mu = 0; mu < c.shape()[0]; ++mu)
                ordered(mu, col) = c(mu, k);
        }
        if (pack.spherical())
            ordered = xt::linalg::dot(pack.c2s, ordered);
        return std::pair{std::move(ordered), roots.X};
    };
    RHF center{src.basis(), src.charge()};
    const auto [c, x] = solve(center);
    const auto central = center.integral_view_();
    auto difference = [&] {
        RHF displaced{src.basis(), src.charge()};
        displaced.central_jk_ = center.post_hf_coulomb_cache_();
        const auto [other, y] = solve(displaced);
        const auto pack = displaced.integral_view_();
        RealMatrix cross = xt::empty<double>({central.shells.size(), pack.shells.size()});
        for (size_t i = 0; i < central.shells.size(); ++i)
        {
            for (size_t j = 0; j < pack.shells.size(); ++j)
                cross(i, j) = native::overlap(central.shells[i], pack.shells[j]);
        }
        const RealMatrix m = xt::linalg::dot(xt::transpose(c), RealMatrix(xt::linalg::dot(cross, other)));
        return internal::aligned_difference(internal::cis_overlap(m, occupied, x, y), lo, hi);
    };
    constexpr double h = 0.002;
    std::vector<double> d;
    d.reserve(std::size_t{3} * work.nlocal());
    for (int atom = 0; atom < work.nlocal(); ++atom)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto x0 = frame.span(key)[atom];
            work.span(key)[atom] = x0 + h;
            const double plus = difference();
            work.span(key)[atom] = x0 - h;
            d.push_back((plus - difference()) / (4 * h));
            work.span(key)[atom] = x0;
        }
    }
    fix_pair_phase(d);
    if (swap)
    {
        for (double& w : d)
            w = -w; // d_hi,lo = −d_lo,hi
    }
    return d;
}

template <>
double TDA<RHF>::nac_strength(cpu::Frame& frame, int state_i, int state_j) const
{
    auto d = nac_vectors(frame, state_i, state_j);
    double n2 = 0.0;
    for (double v : d)
        n2 += v * v;
    return std::sqrt(n2);
}

template <typename Method>
ExcitedStatesResult TDHF<Method>::solve(int n_states, ExcitationChannel channel) const
{
    const Method& mf = *mf_;

    if (!mf.has_result())
        throw std::runtime_error("TDHF::solve: no SCF result — call calc_energy(frame) first");
    const SlaterDeterminant& det = mf.determinant();
    const internal::IntegralView pack = mf.integral_view_();
    const auto* cache = pack.spherical() ? nullptr : mf.post_hf_coulomb_cache_();
    xt::xtensor<double, 4> scratch;
    if (!cache && !pack.ERI.size())
        scratch = pack.eri_working();
    const internal::OrbitalHessian hessian{det, pack.ERI.size() ? pack.ERI : scratch, cache};
    const internal::Channel ch = internal_channel(channel);

    // Stability check: an unstable (A + B) block makes the full
    // RPA ω imaginary in this channel — fail loudly before solving.
    const internal::StabilityAnalysis analysis{hessian};
    const double lowest = analysis.lowest(ch);
    if (lowest < -1e-8)
    {
        throw std::runtime_error(std::string("TDHF::solve: the ") +
                                 (channel == ExcitationChannel::triplet ? "triplet" : "singlet") +
                                 " (A + B) block of the reference is unstable (lowest "
                                 "eigenvalue = " +
                                 std::to_string(lowest) +
                                 " Ha) — full RPA would give imaginary excitation energies; "
                                 "use TDA<RHF>::solve or reconverge the reference along the "
                                 "instability mode (Stability<RHF>::run().rotated_C) first "
                                 "(no fallback)");
    }

    const internal::TDHFPack tdhf_pack{hessian, ch};
    const auto roots = tdhf_pack.rpa(n_states);
    if (cat_logger("scf")->should_log(spdlog::level::debug))
    {
        // Reapply both Hessian actions to the returned amplitudes, independently
        // of the reduced eigenproblem and any cached Davidson products.
        for (int s = 0; s < n_states; ++s)
        {
            const auto x = xt::view(roots.X, s, xt::all());
            const auto y = xt::view(roots.Y, s, xt::all());
            const RealVector p = x + y;
            const RealVector q = x - y;
            const RealVector rp = hessian.sigma_plus(p, ch) - roots.omega(s) * q;
            const RealVector rm = hessian.sigma_minus(q, ch) - roots.omega(s) * p;
            const internal::TdhfResidual residual{internal::vdot(p, q), internal::vdot(rp, rp), internal::vdot(rm, rm),
                                                  0.5 * (internal::vdot(p, p) + internal::vdot(q, q))};
            // Only the line that it logs is wanted here.
            static_cast<void>(residual.converged(channel == ExcitationChannel::singlet, s + 1, n_states));
        }
    }
    return excited_states_result(det, pack, roots, channel,
                                 /*tda_flag=*/false);
}

// ── UKS open-shell spin-conserving TDA ───────────────────────────────────

namespace
{

/// @brief Four-index MO transform: out[p,q,r,s] = Σ C0(μ,p) C1(ν,q) C2(λ,r)
///        C3(σ,s) T[μνλσ] (chemist order). Same reshape/dot pattern as
///        OrbitalHessian::transform_block_.
xt::xtensor<double, 4> mo_transform_eri(const xt::xtensor<double, 4>& eri_ao, const RealMatrix& C0,
                                        const RealMatrix& C1, const RealMatrix& C2, const RealMatrix& C3)
{
    xt::xtensor<double, 4> cur;
    const RealMatrix* Cs[4] = {&C3, &C2, &C1, &C0};
    for (int round = 0; round < 4; ++round)
    {
        const auto& input = round == 0 ? eri_ao : cur;
        const auto sh = input.shape();
        auto flat = xt::reshape_view(input, {sh[0] * sh[1] * sh[2], sh[3]});
        xt::xtensor<double, 2> h = xt::linalg::dot(flat, *Cs[round]);
        auto next = xt::reshape_view(h, {sh[0], sh[1], sh[2], Cs[round]->shape()[1]});
        cur.assign(xt::transpose(next, {3, 0, 1, 2}));
    }
    return cur;
}

/// @brief Occupied / virtual column indices for integer occupations on one
///        spin channel (f = 1 ⇔ occupied, f = 0 ⇔ virtual).
void split_occ_virt(const RealVector& f, std::vector<int>& occ, std::vector<int>& virt)
{
    occ.clear();
    virt.clear();
    const int n_mo = static_cast<int>(f.size());
    for (int p = 0; p < n_mo; ++p)
    {
        const double fp = f(static_cast<std::size_t>(p));
        if (fp == 1.0)
        {
            occ.push_back(p);
        }
        else if (fp == 0.0)
        {
            virt.push_back(p);
        }
        else
        {
            throw std::invalid_argument("TDA::solve: fractional occupation f[" + std::to_string(p) +
                                        "] = " + std::to_string(fp) + " — open-shell TDA requires integer occupations");
        }
    }
}

/// @brief Extract occupied / virtual coefficient blocks from C.
void coeff_blocks(const RealMatrix& C, const std::vector<int>& occ, const std::vector<int>& virt, RealMatrix& Co,
                  RealMatrix& Cv)
{
    const std::size_t n_ao = C.shape()[0];
    const int no = static_cast<int>(occ.size());
    const int nv = static_cast<int>(virt.size());
    Co = xt::zeros<double>({n_ao, static_cast<std::size_t>(no)});
    Cv = xt::zeros<double>({n_ao, static_cast<std::size_t>(nv)});
    for (int i = 0; i < no; ++i)
    {
        for (std::size_t mu = 0; mu < n_ao; ++mu)
            Co(mu, static_cast<std::size_t>(i)) = C(mu, static_cast<std::size_t>(occ[static_cast<std::size_t>(i)]));
    }
    for (int a = 0; a < nv; ++a)
    {
        for (std::size_t mu = 0; mu < n_ao; ++mu)
            Cv(mu, static_cast<std::size_t>(a)) = C(mu, static_cast<std::size_t>(virt[static_cast<std::size_t>(a)]));
    }
}

/// @brief Spin-resolved ALDA \(f^{\mathrm{xc}}\) second derivatives of LSDA
///        (Slater + VWN5) at one density via central FD of \(v_{\mathrm{xc}}\).
/// @param ra Alpha density [a.u.⁻³].
/// @param rb Beta density [a.u.⁻³].
/// @param[out] faa ∂v_α/∂ρ_α [Hartree·Bohr³].
/// @param[out] fab ∂v_α/∂ρ_β [Hartree·Bohr³].
/// @param[out] fbb ∂v_β/∂ρ_β [Hartree·Bohr³].
void lsda_fxc_fd(double ra, double rb, double& faa, double& fab, double& fbb)
{
    // Density floor and FD step chosen so ra±h and rb±h stay positive
    // (pow(ρ,…) in Slater/VWN5 NaNs on negative samples).
    constexpr double kFloor = 1e-12;
    constexpr double kH = 1e-6;
    if (!(ra > kFloor) && !(rb > kFloor))
    {
        faa = fab = fbb = 0.0;
        return;
    }
    ra = std::max(ra, kFloor);
    rb = std::max(rb, kFloor);
    const double h_a = std::min(kH, 0.1 * ra);
    const double h_b = std::min(kH, 0.1 * rb);
    const xc::XCOutput xp = xc::evaluate_xc(xc::XCType::LSDA, ra + h_a, rb);
    const xc::XCOutput xm = xc::evaluate_xc(xc::XCType::LSDA, ra - h_a, rb);
    const xc::XCOutput yp = xc::evaluate_xc(xc::XCType::LSDA, ra, rb + h_b);
    const xc::XCOutput ym = xc::evaluate_xc(xc::XCType::LSDA, ra, rb - h_b);
    faa = (xp.vrho_alpha - xm.vrho_alpha) / (2.0 * h_a);
    fab = (yp.vrho_alpha - ym.vrho_alpha) / (2.0 * h_b);
    fbb = (yp.vrho_beta - ym.vrho_beta) / (2.0 * h_b);
    if (!std::isfinite(faa))
        faa = 0.0;
    if (!std::isfinite(fab))
        fab = 0.0;
    if (!std::isfinite(fbb))
        fbb = 0.0;
}

} // namespace

namespace internal
{

UnrestrictedCasida::UnrestrictedCasida(const SlaterDeterminant& det, const IntegralView& pack, int n_states,
                                       Kernel interaction)
    : count(n_states), kernel(interaction)
{
    if (det.restricted() || det.generalized())
        throw std::invalid_argument("Unrestricted response requires separate spin orbitals");
    using Spin = SlaterDeterminant::Spin;
    const RealMatrix& Ca = det.coefficients(Spin::alpha);
    const RealMatrix& Cb = det.coefficients(Spin::beta);
    const RealVector& ea = det.orbital_energies(Spin::alpha);
    const RealVector& eb = det.orbital_energies(Spin::beta);
    const RealVector& fa = det.occupations(Spin::alpha);
    const RealVector& fb = det.occupations(Spin::beta);

    const auto finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); });
    };
    if (!finite(Ca) || !finite(Cb) || !finite(ea) || !finite(eb))
        throw std::invalid_argument("Unrestricted response: nonfinite orbitals");
    const auto n = Ca.shape()[0];
    split_occ_virt(fa, occ_a, virt_a);
    split_occ_virt(fb, occ_b, virt_b);
    if (kernel == Kernel::Coulomb && (occ_a.empty() || occ_b.empty()))
        throw std::runtime_error("UKS response: empty occupied manifold");
    const auto dim = occ_a.size() * virt_a.size() + occ_b.size() * virt_b.size();
    if (dim == 0)
        throw std::runtime_error("Unrestricted response: no occupied-virtual singles");
    if (dim > 512)
        throw std::runtime_error("Unrestricted response exceeds dense threshold 512");
    if (count < 1 || static_cast<std::size_t>(count) > dim)
        throw std::invalid_argument("Unrestricted response: n_states outside singles space");
    noa = static_cast<int>(occ_a.size());
    nva = static_cast<int>(virt_a.size());
    nob = static_cast<int>(occ_b.size());
    nvb = static_cast<int>(virt_b.size());
    na = noa * nva;
    nb = nob * nvb;
    nov = na + nb;
    xt::xtensor<double, 4> scratch;
    if (!pack.ERI.size())
        scratch = pack.eri_working();
    const auto& eri = pack.ERI.size() ? pack.ERI : scratch;
    if (eri.shape() != std::array<std::size_t, 4>{n, n, n, n})
        throw std::invalid_argument("Unrestricted response: inconsistent AO dimensions");
    coeff_blocks(Ca, occ_a, virt_a, Coa, Cva);
    coeff_blocks(Cb, occ_b, virt_b, Cob, Cvb);
    A = xt::zeros<double>({dim, dim});
    de.resize(dim);

    // The last AO index is contiguous. Read it as the rows of T and
    // write T^T C directly with the new orbital as the slowest index.
    using Tensor = xt::xtensor<double, 4>;
    const auto contract = [](const Tensor& t, const RealMatrix& c) {
        const auto& sh = t.shape();
        const auto cols = c.shape()[1];
        const int rows = static_cast<int>(sh[0] * sh[1] * sh[2]);
        const int inner = static_cast<int>(sh[3]);
        auto out = Tensor::from_shape({cols, sh[0], sh[1], sh[2]});
        linalg::internal::gemm('T', 'N', rows, static_cast<int>(cols), inner, 1., t.data(), inner, c.data(), inner, 0.,
                               out.data(), rows);
        return out;
    };

    // (ia|jb) - (ij|ab) within each spin. Release the transformed blocks before
    // the next spin.
    auto spin_blocks = [&](int offset, const RealVector& eps, const std::vector<int>& occ, const std::vector<int>& virt,
                           const RealMatrix& Co, const RealMatrix& Cv) {
        const auto nv = virt.size();
        const auto size = occ.size() * nv;
        if (!size)
            return;
        const auto v_last = contract(eri, Cv);
        Tensor J;
        Tensor K;
        {
            const auto ov = contract(v_last, Co);
            // The beta half also supplies (ia_alpha | jb_beta). Keep
            // this order even when the input lacks pair symmetry.
            if (offset != 0)
            {
                const auto mixed = contract(contract(ov, Cva), Coa);
                for (int p = 0; p < na; ++p)
                {
                    for (int q = 0; q < nb; ++q)
                        A(p, na + q) = A(na + q, p) = mixed(p / nva, p % nva, q / nvb, q % nvb);
                }
            }
            J = contract(contract(ov, Cv), Co);
        }
        if (kernel == Kernel::HartreeFock)
            K = contract(contract(contract(v_last, Cv), Co), Co);
        for (std::size_t p = 0; p < size; ++p)
        {
            const auto i = p / nv;
            const auto a = p % nv;
            const auto row = offset + p;
            for (std::size_t q = 0; q <= p; ++q)
            {
                const auto j = q / nv;
                const auto b = q % nv;
                const auto col = offset + q;
                double v = J(i, a, j, b);
                if (kernel == Kernel::HartreeFock)
                    v -= K(i, j, a, b);
                A(row, col) = A(col, row) = v;
            }
            de[row] = eps(virt[a]) - eps(occ[i]);
            A(row, row) += de[row];
        }
    };
    spin_blocks(0, ea, occ_a, virt_a, Coa, Cva);
    spin_blocks(na, eb, occ_b, virt_b, Cob, Cvb);
}

TDHFPack::Roots UnrestrictedCasida::tda() const
{
    if (!std::ranges::all_of(A, [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("Nonfinite unrestricted response matrix");
    auto [evals, U] = xt::linalg::eigh(A);
    int first = 0;
    if (kernel == Kernel::HartreeFock)
    {
        while (first < nov && evals(first) <= 1e-3)
            ++first;
    }
    if (first + count > nov)
        throw std::runtime_error("UHF-TDA: insufficient positive roots above 0.001 Ha");
    TDHFPack::Roots roots;
    roots.omega = xt::view(evals, xt::range(first, first + count));
    roots.X = xt::transpose(xt::view(U, xt::all(), xt::range(first, first + count)));
    roots.Y = xt::zeros<double>({count, nov});
    return roots;
}

RealMatrix UnrestrictedCasida::transition_dipoles(const TDHFPack::Roots& roots, const RealMatrix& position)
{
    return xt::linalg::dot(RealMatrix(roots.X + roots.Y), position);
}

} // namespace internal

namespace
{

/// @brief Spin density [a.u.⁻³] of P at one point from its basis values; never negative.
double density_at(const RealMatrix& P, const double* chi)
{
    const std::size_t n = P.shape()[0];
    double rho = 0.0;
    for (std::size_t mu = 0; mu < n; ++mu)
    {
        if (!(std::fabs(chi[mu]) > 1e-20))
            continue;
        double row = 0.0;
        for (std::size_t nu = 0; nu < n; ++nu)
            row += P(mu, nu) * chi[nu];
        rho += chi[mu] * row;
    }
    return rho < 0.0 ? 0.0 : rho;
}

/// @brief Build spin-conserving Casida A for UKS/LSDA (pure, α_hf = 0).
internal::UnrestrictedCasida build_uks_lsda_casida_A(const SlaterDeterminant& det, const internal::IntegralView& pack,
                                                     GridLevel grid_level, int n_radial, int n_angular, int n_states,
                                                     const char* tag)
{
    using Spin = SlaterDeterminant::Spin;
    const auto& Ca = det.coefficients(Spin::alpha);
    const auto& Cb = det.coefficients(Spin::beta);
    internal::UnrestrictedCasida w(det, pack, n_states, internal::UnrestrictedCasida::Kernel::Coulomb);
    auto Coa = w.Coa;
    auto Cva = w.Cva;
    auto Cob = w.Cob;
    auto Cvb = w.Cvb;
    if (pack.shells.empty())
        throw std::runtime_error(std::string(tag) + ": internal::IntegralWorkspace has no shells (no fallback)");
    const auto grid_atoms = pack.elemental_atoms();
    const MolecularGrid grid(grid_atoms.data(), static_cast<int>(grid_atoms.size()), grid_level, n_radial, n_angular);

    RealMatrix Pa = det.density(Spin::alpha);
    RealMatrix Pb = det.density(Spin::beta);
    RealMatrix Ca_work = Ca;
    RealMatrix Cb_work = Cb;
    if (pack.spherical())
    {
        const auto& c2s = pack.c2s;
        Pa = xt::linalg::dot(c2s, RealMatrix(xt::linalg::dot(Pa, xt::transpose(c2s))));
        Pb = xt::linalg::dot(c2s, RealMatrix(xt::linalg::dot(Pb, xt::transpose(c2s))));
        Ca_work = xt::linalg::dot(c2s, Ca);
        Cb_work = xt::linalg::dot(c2s, Cb);
        coeff_blocks(Ca_work, w.occ_a, w.virt_a, Coa, Cva);
        coeff_blocks(Cb_work, w.occ_b, w.virt_b, Cob, Cvb);
    }
    const int n_basis = static_cast<int>(Pa.shape()[0]);
    const int G = static_cast<int>(grid.points.size());

    using linalg::internal::gemm;
    constexpr int tile = XCGridBasis::kBlockSize;
    RealMatrix ao = RealMatrix::from_shape({static_cast<std::size_t>(n_basis), tile});
    RealMatrix occupied = RealMatrix::from_shape({tile, static_cast<std::size_t>(std::max(w.noa, w.nob))});
    RealMatrix virt = RealMatrix::from_shape({tile, static_cast<std::size_t>(std::max(w.nva, w.nvb))});
    RealMatrix alpha = RealMatrix::from_shape({tile, static_cast<std::size_t>(w.na)});
    RealMatrix beta = RealMatrix::from_shape({tile, static_cast<std::size_t>(w.nb)});
    RealMatrix weighted = RealMatrix::from_shape({tile, static_cast<std::size_t>(std::max(w.na, w.nb))});
    double aa[tile];
    double ab[tile];
    double bb[tile];

    for (int g = 0; g < G;)
    {
        int rows = 0;
        while (g < G && rows < tile)
        {
            double* chi = ao.data() + static_cast<std::ptrdiff_t>(rows) * n_basis;
            const auto& pt = grid.points[static_cast<std::size_t>(g++)];
            const double weight = pt.weight;
            if (!(std::fabs(weight) > 0.0))
                continue;
            for (int mu = 0; mu < n_basis; ++mu)
            {
                chi[static_cast<std::size_t>(mu)] =
                    eval_basis(pack.shells[static_cast<std::size_t>(mu)], pt.x, pt.y, pt.z);
            }

            const double ra = density_at(Pa, chi);
            const double rb = density_at(Pb, chi);
            double faa = 0.0;
            double fab = 0.0;
            double fbb = 0.0;
            lsda_fxc_fd(ra, rb, faa, fab, fbb);
            if (!(std::fabs(faa) > 0.0 || std::fabs(fab) > 0.0 || std::fabs(fbb) > 0.0))
                continue;

            aa[rows] = weight * faa;
            ab[rows] = weight * fab;
            bb[rows] = weight * fbb;
            ++rows;
        }
        if (!rows)
            continue;

        // Each column is one transition density P[g,ia] on the active points.
        auto project = [&](const RealMatrix& Co, const RealMatrix& Cv, int no, int nv, RealMatrix& P) {
            if (!nv)
                return;
            gemm('T', 'N', rows, no, n_basis, 1, ao.data(), n_basis, Co.data(), n_basis, 0, occupied.data(), tile);
            gemm('T', 'N', rows, nv, n_basis, 1, ao.data(), n_basis, Cv.data(), n_basis, 0, virt.data(), tile);
            for (int i = 0; i < no; ++i)
            {
                for (int a = 0; a < nv; ++a)
                {
                    for (int r = 0; r < rows; ++r)
                        P(r, i * nv + a) = occupied(r, i) * virt(r, a);
                }
            }
        };
        project(Coa, Cva, w.noa, w.nva, alpha);
        project(Cob, Cvb, w.nob, w.nvb, beta);

        // P_s^T diag(weight * f_st) P_t. The weights can have either sign.
        auto accumulate = [&](const RealMatrix& left, const RealMatrix& right, const double* weights, int offset) {
            const int m = static_cast<int>(left.shape()[1]);
            const int n = static_cast<int>(right.shape()[1]);
            if (!m || !n)
                return;
            for (int j = 0; j < n; ++j)
            {
                for (int r = 0; r < rows; ++r)
                    weighted(r, j) = weights[r] * right(r, j);
            }
            gemm('T', 'N', m, n, rows, 1, left.data(), tile, weighted.data(), tile, 1, w.A.data() + offset, w.nov);
        };
        accumulate(alpha, alpha, aa, 0);
        accumulate(beta, alpha, ab, w.na);
        accumulate(beta, beta, bb, w.na * (w.nov + 1));
    }

    // The Coulomb term is already symmetric. Copy the lower triangle once.
    for (int p = 0; p < w.nov; ++p)
    {
        for (int q = p + 1; q < w.nov; ++q)
            w.A(p, q) = w.A(q, p);
    }
    return w;
}

/// Package open-shell (X,Y) into ExcitedStatesResult with length-gauge μ, f.
/// Full RPA uses X+Y; TDA uses X only (Y = 0). No √2 closed-shell factor.
ExcitedStatesResult package_unrestricted(const internal::IntegralView& pack, const internal::UnrestrictedCasida& w,
                                         const internal::TDHFPack::Roots& roots, bool tda_flag)
{
    const std::size_t k = roots.omega.size();
    ExcitedStatesResult out;
    out.channel = ExcitationChannel::singlet; // no closed-shell S/T split
    out.tda = tda_flag;
    roots.pack(out, {w.noa, w.nob}, {w.nva, w.nvb});
    out.alda = w.kernel == internal::UnrestrictedCasida::Kernel::Coulomb;
    out.energy_ev.resize(k);
    out.oscillator_strength.assign(k, 0.0);
    RealMatrix position = xt::zeros<double>({w.nov, 3});
    for (std::size_t s = 0; s < k; ++s)
        out.energy_ev[s] = roots.omega(s) * units::kHartreeInEv;

    const double origin[3] = {0.0, 0.0, 0.0};
    const MultipoleIntegrals mi{pack.shells.data(), static_cast<int>(pack.shells.size()), origin};
    for (int axis = 0; axis < 3; ++axis)
    {
        xt::xtensor<double, 2> D = mi.dipole(axis);
        if (pack.spherical())
        {
            const auto& c2s = pack.c2s;
            D = xt::linalg::dot(xt::transpose(c2s), xt::xtensor<double, 2>(xt::linalg::dot(D, c2s)));
        }
        RealMatrix d_mo_a = xt::zeros<double>({static_cast<std::size_t>(w.noa), static_cast<std::size_t>(w.nva)});
        RealMatrix d_mo_b = xt::zeros<double>({static_cast<std::size_t>(w.nob), static_cast<std::size_t>(w.nvb)});
        if (w.na > 0)
            d_mo_a = xt::linalg::dot(xt::transpose(w.Coa), RealMatrix(xt::linalg::dot(D, w.Cva)));
        if (w.nb > 0)
            d_mo_b = xt::linalg::dot(xt::transpose(w.Cob), RealMatrix(xt::linalg::dot(D, w.Cvb)));
        for (int p = 0; p < w.na; ++p)
            position(p, axis) = d_mo_a(p / w.nva, p % w.nva);
        for (int p = 0; p < w.nb; ++p)
            position(w.na + p, axis) = d_mo_b(p / w.nvb, p % w.nvb);
    }
    out.transition_dipole_au = ATV::cpu::scf::internal::UnrestrictedCasida::transition_dipoles(roots, position);
    for (std::size_t s = 0; s < k; ++s)
    {
        const double mu2 = out.transition_dipole_au(s, 0) * out.transition_dipole_au(s, 0) +
                           out.transition_dipole_au(s, 1) * out.transition_dipole_au(s, 1) +
                           out.transition_dipole_au(s, 2) * out.transition_dipole_au(s, 2);
        out.oscillator_strength[s] = (2.0 / 3.0) * roots.omega(s) * mu2;
    }
    return out;
}

} // namespace

ExcitedStatesResult TDA<UHF>::solve(int n_states)
{
    if (!mf_.has_result() || !mf_.converged())
        throw std::runtime_error("TDA<UHF>: converge UHF with calc_energy(frame) first");
    const auto& det = mf_.determinant();
    const auto pack = mf_.integral_view_();
    const internal::UnrestrictedCasida w(det, pack, n_states, internal::UnrestrictedCasida::Kernel::HartreeFock);
    const auto roots = w.tda();
    auto result = package_unrestricted(pack, w, roots, true);
    for (double f : result.oscillator_strength)
    {
        if (!std::isfinite(f))
            throw std::runtime_error("UHF-TDA: nonfinite transition strength");
    }
    x_ = result.amplitudes->x;
    return result;
}

template <>
ExcitedStatesResult TDA<UKS>::solve(int n_states, ExcitationChannel /*unused*/) const
{
    const UKS& mf = *mf_;
    if (mf.vv10())
        throw std::invalid_argument("TDDFT/TDA: the VV10 response kernel is not implemented");
    if (mf.xc() == xc::XCType::Custom)
    {
        throw std::invalid_argument("TDDFT/TDA: custom XC second-derivative "
                                    "kernels are not implemented");
    }

    if (!mf.has_result())
        throw std::runtime_error("TDA::solve: no SCF result — call calc_energy(frame) first");
    const SlaterDeterminant& det = mf.determinant();
    if (det.restricted() || det.generalized())
        throw std::runtime_error("TDA::solve: requires an unrestricted (UKS) determinant");
    if (mf.xc() != xc::XCType::LSDA)
    {
        throw std::runtime_error("TDA::solve: only LSDA is implemented (pure open-shell ALDA); "
                                 "requested functional is not LSDA (no fallback)");
    }

    const internal::IntegralView pack = mf.integral_view_();
    const internal::UnrestrictedCasida w =
        build_uks_lsda_casida_A(det, pack, mf.grid_level(), mf.n_radial(), mf.n_angular(), n_states, "TDA::solve");

    const auto roots = w.tda();
    return package_unrestricted(pack, w, roots, /*tda_flag=*/true);
}

template <>
ExcitedStatesResult TDDFT<UKS>::solve(int n_states, ExcitationChannel /*unused*/) const
{
    const UKS& mf = *mf_;
    if (mf.vv10())
        throw std::invalid_argument("TDDFT/TDA: the VV10 response kernel is not implemented");
    if (mf.xc() == xc::XCType::Custom)
    {
        throw std::invalid_argument("TDDFT/TDA: custom XC second-derivative "
                                    "kernels are not implemented");
    }

    if (!mf.has_result())
        throw std::runtime_error("TDDFT::solve: no SCF result — call calc_energy(frame) first");
    const SlaterDeterminant& det = mf.determinant();
    if (det.restricted() || det.generalized())
        throw std::runtime_error("TDDFT::solve: requires an unrestricted (UKS) determinant");
    if (mf.xc() != xc::XCType::LSDA)
    {
        throw std::runtime_error("TDDFT::solve: only LSDA is implemented (pure open-shell ALDA); "
                                 "requested functional is not LSDA (no fallback)");
    }

    const internal::IntegralView pack = mf.integral_view_();
    const internal::UnrestrictedCasida w =
        build_uks_lsda_casida_A(det, pack, mf.grid_level(), mf.n_radial(), mf.n_angular(), n_states, "TDDFT::solve");

    // Pure LSDA, real MOs: B = Coulomb + fxc = A − diag(ε_a − ε_i).
    RealMatrix B = w.A;
    for (int p = 0; p < w.nov; ++p)
        B(static_cast<std::size_t>(p), static_cast<std::size_t>(p)) -= w.de[static_cast<std::size_t>(p)];

    const internal::TDHFPack::Roots roots = rpa_from_ab(w.A, B, n_states);
    return package_unrestricted(pack, w, roots, /*tda_flag=*/false);
}

namespace
{

struct SfIdx
{
    bool alpha_to_beta = false;
    int no = 0;
    int nv = 0;
    int nov = 0;
    std::vector<int> occ_a, virt_a, occ_b, virt_b;
    RealMatrix Ca, Cb;
    RealVector ea, eb;
};

template <typename Method>
SfIdx sf_indices(const Method& mf, int n_states, int nov_cap, const char* entry, const char* cap_tail)
{
    if (!mf.has_result())
        throw std::runtime_error(std::string(entry) + ": no SCF result — call calc_energy(frame) first");
    const SlaterDeterminant& det = mf.determinant();
    if (det.restricted() || det.generalized())
        throw std::runtime_error(std::string(entry) + ": requires an unrestricted (UHF) determinant");

    using Spin = SlaterDeterminant::Spin;
    SfIdx s;
    s.Ca = det.coefficients(Spin::alpha);
    s.Cb = det.coefficients(Spin::beta);
    s.ea = det.orbital_energies(Spin::alpha);
    s.eb = det.orbital_energies(Spin::beta);
    split_occ_virt(det.occupations(Spin::alpha), s.occ_a, s.virt_a);
    split_occ_virt(det.occupations(Spin::beta), s.occ_b, s.virt_b);
    const int noa = static_cast<int>(s.occ_a.size());
    const int nva = static_cast<int>(s.virt_a.size());
    const int nob = static_cast<int>(s.occ_b.size());
    const int nvb = static_cast<int>(s.virt_b.size());
    s.alpha_to_beta = (noa >= nob);
    s.no = s.alpha_to_beta ? noa : nob;
    s.nv = s.alpha_to_beta ? nvb : nva;
    if (s.no == 0 || s.nv == 0)
    {
        throw std::runtime_error(std::string(entry) + ": empty SF manifold (need majority occupied and "
                                                      "minority virtual orbitals — no fallback)");
    }
    s.nov = s.no * s.nv;
    if (n_states < 1 || n_states > s.nov)
    {
        throw std::invalid_argument(std::string(entry) + ": n_states = " + std::to_string(n_states) +
                                    " outside [1, n_ov = " + std::to_string(s.nov) + "]");
    }
    if (s.nov > nov_cap)
        throw std::runtime_error(std::string(entry) + ": n_ov = " + std::to_string(s.nov) + cap_tail);
    return s;
}

void sf_mo_blocks(const SfIdx& s, RealMatrix& Co, RealMatrix& Cv)
{
    if (s.alpha_to_beta)
    {
        RealMatrix dummy_v;
        RealMatrix dummy_o;
        coeff_blocks(s.Ca, s.occ_a, s.virt_a, Co, dummy_v);
        coeff_blocks(s.Cb, s.occ_b, s.virt_b, dummy_o, Cv);
    }
    else
    {
        RealMatrix dummy_v;
        RealMatrix dummy_o;
        coeff_blocks(s.Cb, s.occ_b, s.virt_b, Co, dummy_v);
        coeff_blocks(s.Ca, s.occ_a, s.virt_a, dummy_o, Cv);
    }
}

void symmetrize_matrix(RealMatrix& M)
{
    const int n = static_cast<int>(M.shape()[0]);
    for (int p = 0; p < n; ++p)
    {
        for (int q = p + 1; q < n; ++q)
        {
            const double avg = 0.5 * (M(static_cast<std::size_t>(p), static_cast<std::size_t>(q)) +
                                      M(static_cast<std::size_t>(q), static_cast<std::size_t>(p)));
            M(static_cast<std::size_t>(p), static_cast<std::size_t>(q)) = avg;
            M(static_cast<std::size_t>(q), static_cast<std::size_t>(p)) = avg;
        }
    }
}

RealMatrix sf_cis_A(const SfIdx& s, const xt::xtensor<double, 4>& ijab)
{
    const int no = s.no;
    const int nv = s.nv;
    const int nov = s.nov;
    RealMatrix A = xt::zeros<double>({static_cast<std::size_t>(nov), static_cast<std::size_t>(nov)});
    for (int i = 0; i < no; ++i)
    {
        for (int a = 0; a < nv; ++a)
        {
            const int p = i * nv + a;
            const int ii =
                s.alpha_to_beta ? s.occ_a[static_cast<std::size_t>(i)] : s.occ_b[static_cast<std::size_t>(i)];
            const int aa =
                s.alpha_to_beta ? s.virt_b[static_cast<std::size_t>(a)] : s.virt_a[static_cast<std::size_t>(a)];
            const double e_virt =
                s.alpha_to_beta ? s.eb(static_cast<std::size_t>(aa)) : s.ea(static_cast<std::size_t>(aa));
            const double e_occ =
                s.alpha_to_beta ? s.ea(static_cast<std::size_t>(ii)) : s.eb(static_cast<std::size_t>(ii));
            A(static_cast<std::size_t>(p), static_cast<std::size_t>(p)) = e_virt - e_occ;
            for (int j = 0; j < no; ++j)
            {
                for (int b = 0; b < nv; ++b)
                {
                    const int q = j * nv + b;
                    A(static_cast<std::size_t>(p), static_cast<std::size_t>(q)) -=
                        ijab(static_cast<std::size_t>(i), static_cast<std::size_t>(j), static_cast<std::size_t>(a),
                             static_cast<std::size_t>(b));
                }
            }
        }
    }
    symmetrize_matrix(A);
    return A;
}

RealMatrix sf_cis_B(const SfIdx& s, const xt::xtensor<double, 4>& ibaj)
{
    const int no = s.no;
    const int nv = s.nv;
    const int nov = s.nov;
    RealMatrix B = xt::zeros<double>({static_cast<std::size_t>(nov), static_cast<std::size_t>(nov)});
    for (int i = 0; i < no; ++i)
    {
        for (int a = 0; a < nv; ++a)
        {
            const int p = i * nv + a;
            for (int j = 0; j < no; ++j)
            {
                for (int b = 0; b < nv; ++b)
                {
                    const int q = j * nv + b;
                    // B_ia,jb = -(ib|aj)
                    B(static_cast<std::size_t>(p), static_cast<std::size_t>(q)) -=
                        ibaj(static_cast<std::size_t>(i), static_cast<std::size_t>(b), static_cast<std::size_t>(a),
                             static_cast<std::size_t>(j));
                }
            }
        }
    }
    symmetrize_matrix(B);
    return B;
}

} // namespace

template <typename Method>
ExcitedStatesResult SfTDA<Method>::solve(int n_states) const
{
    const Method& mf = *mf_;
    const SfIdx ix =
        sf_indices(mf, n_states, /*nov_cap=*/512, "SfTDA::solve", " exceeds dense threshold 512 (no fallback)");
    const internal::IntegralView pack = mf.integral_view_();
    const xt::xtensor<double, 4> eri = (pack.ERI.size() > 0) ? pack.ERI : pack.eri_working();
    RealMatrix Co;
    RealMatrix Cv;
    sf_mo_blocks(ix, Co, Cv);
    const RealMatrix A = sf_cis_A(ix, mo_transform_eri(eri, Co, Co, Cv, Cv));

    auto [w, U] = xt::linalg::eigh(A);
    (void)U;
    const auto k = static_cast<std::size_t>(n_states);
    ExcitedStatesResult out;
    // No closed-shell S/T split; SF roots are Ms-changing. Reuse `triplet` as
    // the spin-forbidden channel tag (μ = 0).
    out.channel = ExcitationChannel::triplet;
    out.tda = true;
    out.alda = false;
    out.energy_ev.resize(k);
    out.oscillator_strength.assign(k, 0.0);
    out.transition_dipole_au = xt::zeros<double>({k, static_cast<std::size_t>(3)});
    for (std::size_t s = 0; s < k; ++s)
        out.energy_ev[s] = w(s) * units::kHartreeInEv;
    return out;
}

namespace
{

/// Dense non-symmetric eigenproblem via the shared `linalg::eig_nonsymmetric`.
/// Returns real eigenvalues with wr > 0 and |wi| ≤ imag_tol, sorted ascending.
std::vector<double> sf_rpa_positive_roots_(const RealMatrix& A, const RealMatrix& B, double imag_tol = 1e-8)
{
    const int nov = static_cast<int>(A.shape()[0]);
    if (static_cast<int>(A.shape()[1]) != nov || static_cast<int>(B.shape()[0]) != nov ||
        static_cast<int>(B.shape()[1]) != nov)
        throw std::invalid_argument("SfTDHF::solve: A/B must be square and equal size");
    // Non-Hermitian RPA: [[A, B], [-B, -A]] (X;Y) = ω (X;Y). Spectrum is
    // ± pairs when stable; collinear SF may leave (A−B) indefinite so the
    // Hermitian Casida reduction is not used. RealMatrix is column-major, as dgeev expects.
    const auto n = std::size_t{2} * nov;
    RealMatrix M = xt::zeros<double>({n, n});
    for (int i = 0; i < nov; ++i)
    {
        for (int j = 0; j < nov; ++j)
        {
            const double aij = A(static_cast<std::size_t>(i), static_cast<std::size_t>(j));
            const double bij = B(static_cast<std::size_t>(i), static_cast<std::size_t>(j));
            M(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) = aij;
            M(i, j + nov) = bij;
            M(i + nov, j) = -bij;
            M(i + nov, j + nov) = -aij;
        }
    }
    RealVector wr;
    RealVector wi;
    linalg::eig_nonsymmetric(M, wr, wi, nullptr, "SfTDHF::solve");
    std::vector<double> pos;
    pos.reserve(static_cast<std::size_t>(nov));
    for (std::size_t i = 0; i < n; ++i)
    {
        if (std::abs(wi(i)) <= imag_tol && wr(i) > 1e-8)
            pos.push_back(wr(i));
    }
    std::ranges::sort(pos);
    return pos;
}

} // namespace

template <typename Method>
ExcitedStatesResult SfTDHF<Method>::solve(int n_states) const
{
    const Method& mf = *mf_;
    const SfIdx ix =
        sf_indices(mf, n_states, /*nov_cap=*/256, "SfTDHF::solve", " exceeds dense SF-RPA threshold 256 (no fallback)");
    const internal::IntegralView pack = mf.integral_view_();
    const xt::xtensor<double, 4> eri = (pack.ERI.size() > 0) ? pack.ERI : pack.eri_working();
    RealMatrix Co;
    RealMatrix Cv;
    sf_mo_blocks(ix, Co, Cv);
    const RealMatrix A = sf_cis_A(ix, mo_transform_eri(eri, Co, Co, Cv, Cv));
    const RealMatrix B = sf_cis_B(ix, mo_transform_eri(eri, Co, Cv, Cv, Co));

    const std::vector<double> pos = sf_rpa_positive_roots_(A, B);
    if (static_cast<int>(pos.size()) < n_states)
    {
        throw std::runtime_error("SfTDHF::solve: only " + std::to_string(pos.size()) +
                                 " positive real RPA roots (need " + std::to_string(n_states) +
                                 ") — possible SF-RPA instability or complex spectrum "
                                 "(no fallback)");
    }

    const auto k = static_cast<std::size_t>(n_states);
    ExcitedStatesResult out;
    out.channel = ExcitationChannel::triplet;
    out.tda = false;
    out.alda = false;
    out.energy_ev.resize(k);
    out.oscillator_strength.assign(k, 0.0);
    out.transition_dipole_au = xt::zeros<double>({k, static_cast<std::size_t>(3)});
    for (std::size_t s = 0; s < k; ++s)
        out.energy_ev[s] = pos[s] * units::kHartreeInEv;
    return out;
}

template <typename Method>
std::vector<double> TDA<Method>::calc_forces(cpu::Frame& /*unused*/, int /*unused*/, double /*unused*/,
                                             bool /*unused*/) const
{
    throw std::logic_error("TDA::calc_forces: CIS nuclear forces are closed-shell RHF only "
                           "(TDA<RHF>)");
}

template <typename Method>
std::vector<double> TDA<Method>::nac_vectors(cpu::Frame& /*unused*/, int /*unused*/, int /*unused*/) const
{
    throw std::logic_error("TDA::nac_vectors: NAC vectors are closed-shell RHF only (TDA<RHF>)");
}

template <typename Method>
double TDA<Method>::nac_strength(cpu::Frame& /*unused*/, int /*unused*/, int /*unused*/) const
{
    throw std::logic_error("TDA::nac_strength: NAC strength is closed-shell RHF only (TDA<RHF>)");
}

template <typename Method>
TDHF<Method>::TDHF(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
TDDFT<Method>::TDDFT(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
SfTDA<Method>::SfTDA(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
SfTDHF<Method>::SfTDHF(const Method& mf) : mf_(&mf)
{
}

template class TDA<RHF>;
template class TDA<RKS>;
template class TDA<UKS>;
template class TDHF<RHF>;
template class TDDFT<RKS>;
template class TDDFT<UKS>;
template class SfTDA<UHF>;
template class SfTDHF<UHF>;

} // namespace ATV::cpu::scf
