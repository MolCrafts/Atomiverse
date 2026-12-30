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
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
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
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/excited_states_result.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "atomiverse/cpu/scf/internal/spin_flip_response.h"
#include "atomiverse/cpu/scf/internal/stability.h"
#include "atomiverse/cpu/scf/internal/tda_gradient.h"
#include "atomiverse/cpu/scf/internal/tda_nac.h"
#include "atomiverse/cpu/scf/internal/uks_tddft_gradient.h"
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
    {
        for (int i = 0; i < no; ++i)
        {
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
    }
}

void TDHFPack::Roots::pack(ExcitedStatesResult& result, std::array<int, 2> no, std::array<int, 2> nv,
                           std::array<std::span<const Transition>, 2> pairs) const
{
    auto& [x, y] = result.amplitudes.emplace();
    std::size_t p = 0;
    for (std::size_t spin = 0; spin < pairs.size(); ++spin)
    {
        const std::array shape{omega.size(), static_cast<std::size_t>(no[spin]), static_cast<std::size_t>(nv[spin])};
        x[spin] = xt::zeros<double>(shape);
        y[spin] = xt::zeros<double>(shape);
        for (const auto& pair : pairs[spin])
        {
            for (std::size_t s = 0; s < omega.size(); ++s)
            {
                x[spin](s, pair.i, pair.a) = X(s, p);
                y[spin](s, pair.i, pair.a) = Y(s, p);
            }
            ++p;
        }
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

namespace
{
TDHFPack::Roots tda_iteration(const RealVector& gaps, const RealVector& diag, int k, bool xc, auto&& apply)
{
    const int n = static_cast<int>(gaps.size());
    const auto seeds = seed_rotations(gaps, diag, k, "TDHFPack::tda");
    const int max_iter = 300;

    using linalg::internal::gemm;
    const int seed_count = static_cast<int>(std::count(seeds.begin(), seeds.end(), true));
    const int cap = static_cast<int>(std::min<long long>(n, std::max(60LL, seed_count + 11LL * k)));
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
        apply(V, W, first, m);
        // Only the new columns of VᵀW change. Symmetrize explicitly for
        // finite-difference XC, where the two projections can differ.
        gemm('T', 'N', m, m - first, n, 1., V.data(), n, &W(0, first), n, 0., &projected(0, first), cap);
        if (xc)
            gemm('T', 'N', m - first, first, n, 1., &V(0, first), n, W.data(), n, 0., &projected(first, 0), cap);
        symmetrize_columns(projected, first, m, xc);
        RealMatrix H = xt::view(projected, xt::range(0, m), xt::range(0, m));
        // In a complete basis the symmetric finite-difference XC operator
        // is V H Vᵀ. Test its residual using V H in place of the raw,
        // slightly nonsymmetric products. RHF always checks the direct A·X.
        if (xc && m == n)
            gemm('N', 'N', n, n, n, 1., V.data(), n, H.data(), n, 0., W.data(), n);
        auto [w, S] = xt::linalg::eigh(H);
        const bool restart = cap < n && m > cap - k;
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
            TDHFPack::Roots out;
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
        if (xc && m == first && m < cap)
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
                             std::to_string(n) + ") — no fallback");
}
} // namespace

TDHFPack::Roots TDHFPack::tda_davidson_(int n_states) const
{
    return tda_iteration(hessian_.diagonal_plus(Channel::triplet, 0.0), hessian_.tda_diagonal(ch_, alpha_hf_), n_states,
                         fxc_ != nullptr, [&](const RealMatrix& V, RealMatrix& W, int first, int m) {
                             hessian_.sigma_A(V, W, first, m, ch_, alpha_hf_);
                             if (fxc_)
                             {
                                 for (int j = first; j < m; ++j)
                                     xt::view(W, xt::all(), j) += fxc_->apply(xt::view(V, xt::all(), j));
                             }
                         });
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
    const int block = std::max(k, 8);
    const int guards = std::min(n, 2 * block);
    for (int r : seed_indices(gaps, guards))
    {
        if (count >= cap - 2 * block && cap < n)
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

        // Let the lower half of the guard space descend together. Even
        // when the target residuals are small, unexpanded Ritz values
        // in a different symmetry sector can still lie too high.
        const int active = std::min(m, block);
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

namespace
{

// Keep each basis column in a single sector so that QᵀJQ remains a diagonal
// signature even for unequal forward and reverse dimensions.
struct SfRoots
{
    RealVector omega;
    RealMatrix vectors;
    std::vector<int> widths;
};

SfRoots sf_selected(const SpinFlipModes& modes, int k, const RealMatrix* basis)
{
    if (static_cast<int>(modes.physical.size()) < k)
    {
        throw std::runtime_error("SfTDHF::solve: only " + std::to_string(modes.physical.size()) +
                                 " positive real roots of positive norm (need " + std::to_string(k) + ")");
    }
    const int m = static_cast<int>(modes.real.size());
    const int n = basis ? static_cast<int>(basis->shape(0)) : m;
    SfRoots roots;
    roots.omega.resize({static_cast<std::size_t>(k)});
    int columns = 0;
    for (int j = 0; j < k; ++j)
    {
        const int col = modes.physical[j];
        roots.omega(j) = modes.real(col);
        roots.widths.push_back(modes.width(col));
        columns += roots.widths.back();
    }
    RealMatrix coeff = xt::empty<double>({m, columns});
    int dest = 0;
    for (int j = 0; j < k; ++j)
    {
        for (int t = 0; t < roots.widths[j]; ++t)
            std::copy_n(&modes.vectors(0, modes.physical[j] + t), m, &coeff(0, dest++));
    }
    if (basis)
    {
        roots.vectors = xt::empty<double>({n, columns});
        linalg::internal::gemm('N', 'N', n, columns, m, 1., basis->data(), n, coeff.data(), m, 0., roots.vectors.data(),
                               n);
    }
    else
    {
        roots.vectors = std::move(coeff);
    }
    return roots;
}

// Resolve both parts of every conjugate pair before excluding unstable poles.
bool sf_corrections(const SpinFlipModes& modes, const RealMatrix& V, const RealMatrix& W, int p,
                    std::span<const int> nearby, double edge, int frontier, std::vector<Residual>& pending)
{
    using linalg::internal::gemm;
    const int n = static_cast<int>(V.shape(0));
    const int m = static_cast<int>(modes.real.size());
    const bool enough = std::isfinite(edge);
    bool resolved = enough;
    int guards = 0;
    for (int j : nearby)
    {
        const double omega = modes.real(j);
        const bool required = std::abs(omega) <= edge + 1e-8;
        if ((!required && ++guards > 2) || (!enough && static_cast<int>(pending.size()) >= frontier))
            break;
        const int width = modes.width(j);
        RealMatrix z = xt::empty<double>({n, width});
        RealMatrix hz = xt::empty<double>({n, width});
        for (auto pair : {std::pair{&V, &z}, std::pair{&W, &hz}})
            gemm('N', 'N', n, width, m, 1., pair.first->data(), n, &modes.vectors(0, j), m, 0., pair.second->data(), n);
        double squared = 0.;
        for (int t = 0; t < width; ++t)
        {
            for (int i = 0; i < n; ++i)
            {
                double target = omega * z(i, t);
                if (width == 2)
                    target += (t == 0 ? -1. : 1.) * modes.imag(j) * z(i, 1 - t);
                hz(i, t) -= (i < p ? target : -target);
                squared += hz(i, t) * hz(i, t);
            }
        }
        if (!std::isfinite(squared))
            throw std::runtime_error("SfTDHF: nonfinite Ritz residual");
        if (std::sqrt(squared) >= kDavidsonResTol)
        {
            if (required)
                resolved = false;
            for (int t = 0; t < width; ++t)
                pending.push_back({omega, xt::view(hz, xt::all(), t)});
        }
    }
    return resolved;
}

void sf_restart(const SpinFlipModes& modes, std::span<const int> nearby, RealMatrix& V, RealMatrix& W,
                RealMatrix& projection, std::vector<int>& signs, int& m)
{
    using linalg::internal::gemm;
    const int n = static_cast<int>(V.shape(0));
    const int cap = static_cast<int>(V.shape(1));
    // Thick restart. Rotate both Q and HQ with identical coefficients.
    const int limit = cap / 2;
    RealMatrix rotation = xt::zeros<double>({m, limit});
    std::vector<int> retained;
    int keep = 0;
    for (int j : nearby)
    {
        if (keep == limit)
            break;
        const int width = modes.width(j);
        for (int t = 0; t < width; ++t)
        {
            for (int sign : {1, -1})
            {
                if (keep == limit)
                    break;
                RealVector c = xt::view(modes.vectors, xt::all(), j + t);
                for (int i = 0; i < m; ++i)
                {
                    if (signs[i] != sign)
                        c(i) = 0.;
                }
                append_direction(rotation, keep, c);
                if (keep > static_cast<int>(retained.size()))
                    retained.push_back(sign);
            }
        }
    }
    RealMatrix tmp = xt::empty<double>({n, keep});
    for (auto* block : {&V, &W})
    {
        gemm('N', 'N', n, keep, m, 1., block->data(), n, rotation.data(), m, 0., tmp.data(), n);
        std::copy_n(tmp.data(), tmp.size(), block->data());
    }
    signs = std::move(retained);
    m = keep;
    gemm('T', 'N', m, m, n, 1., V.data(), n, W.data(), n, 0., projection.data(), cap);
    symmetrize_columns(projection, 0, m, true);
}

// Split each preconditioned residual along the two eigenspaces of J.
void sf_expand(RealMatrix& V, int& m, std::vector<int>& signs, int p, const RealVector& diag,
               std::span<const Residual> pending)
{
    const int n = static_cast<int>(V.shape(0));
    const int cap = static_cast<int>(V.shape(1));
    for (const auto& residual : pending)
    {
        for (int sign : {1, -1})
        {
            if (m == cap)
                break;
            RealVector t = residual.vector;
            for (int i = 0; i < n; ++i)
            {
                if ((i < p ? 1 : -1) != sign)
                    t(i) = 0.;
            }
            precondition_residual(t, sign * residual.omega, diag);
            append_direction(V, m, t);
            if (m > static_cast<int>(signs.size()))
                signs.push_back(sign);
        }
    }
}

SfRoots sf_rpa_davidson(const SpinFlipResponse& action, const RealVector& gaps, int p, int k)
{
    const int n = static_cast<int>(gaps.size());
    const RealVector diag = action.diagonal();
    const RealVector magnitude = xt::abs(diag);
    const int frontier = static_cast<int>(std::min<long long>(n, 2LL * k + 6));
    auto seeds = seed_rotations(gaps, magnitude, frontier, "SfTDHF");
    // Include the forward frontier even if the smallest absolute entries
    // happen to all lie in the reverse sector.
    for (int i : seed_indices(xt::view(diag, xt::range(0, p)), k + std::min(3, p - k)))
        seeds(i) = true;
    const int initial = static_cast<int>(std::count(seeds.begin(), seeds.end(), true));
    const int cap = static_cast<int>(std::min<long long>(n, std::max(96LL, initial + 24LL * k)));
    RealMatrix V = xt::zeros<double>({n, cap});
    RealMatrix W = xt::empty<double>({n, cap});
    RealMatrix projection = xt::zeros<double>({cap, cap});
    std::vector<int> signs;
    signs.reserve(cap);
    for (int i = 0; i < n; ++i)
    {
        if (seeds(i))
            signs.push_back(i < p ? 1 : -1);
    }
    int m = place_seeds(seeds, V);
    int first = 0;
    for (int iter = 0; iter < 300; ++iter)
    {
        action.apply(V, W, first, m);
        SpinFlipModes modes(extend_projection(V, W, projection, first, m), signs);
        if (m == n)
            return sf_selected(modes, k, &V);

        // Include the spin rotation and unresolved low complex modes. Otherwise a
        // spurious small positive Ritz value can displace a physical pole.
        const bool enough = static_cast<int>(modes.physical.size()) >= k;
        const double edge = enough ? modes.real(modes.physical[k - 1]) : std::numeric_limits<double>::infinity();
        std::vector<int> nearby;
        for (int i = 0; i < m; ++i)
        {
            if (modes.imag(i) >= 0.)
                nearby.push_back(i);
        }
        std::ranges::stable_sort(nearby,
                                 [&](int i, int j) { return std::abs(modes.real(i)) < std::abs(modes.real(j)); });
        std::vector<Residual> pending;
        if (sf_corrections(modes, V, W, p, nearby, edge, frontier, pending))
            return sf_selected(modes, k, &V);

        if (2 * pending.size() >= static_cast<std::size_t>(cap - m) && cap < n)
        {
            sf_restart(modes, nearby, V, W, projection, signs, m);
        }
        first = m;
        sf_expand(V, m, signs, p, diag, pending);
        if ((m == first || !enough) && m < cap)
        {
            for (int i : seed_indices(magnitude, n))
            {
                RealVector t = xt::zeros<double>({n});
                t(i) = 1.;
                append_direction(V, m, t);
                if (m > static_cast<int>(signs.size()))
                {
                    signs.push_back(i < p ? 1 : -1);
                    break;
                }
            }
        }
        if (m == first)
            throw std::runtime_error("SfTDHF: no independent Davidson direction");
    }
    throw std::runtime_error("SfTDHF: Davidson did not converge in 300 iterations");
}
} // namespace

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

} // namespace

namespace internal
{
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

} // namespace internal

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

template <typename Method>
ExcitedStatesResult TDDFT<Method>::cvs(int n_states, int n_core, ExcitationChannel channel) const
    requires(std::same_as<Method, RKS> || std::same_as<Method, UKS>)
{
    if constexpr (std::same_as<Method, RKS>)
    {
        return restricted(n_states, channel, n_core, {});
    }
    else
    {
        return unrestricted(n_states, n_core);
    }
}

template <typename Method>
ExcitedStatesResult TDDFT<Method>::rew(int n_states, double min_ev, double max_ev, ExcitationChannel channel) const
    requires(std::same_as<Method, RKS> || std::same_as<Method, UKS>)
{
    if constexpr (std::same_as<Method, RKS>)
    {
        return restricted(n_states, channel, {}, std::array{min_ev, max_ev});
    }
    else
    {
        return unrestricted(n_states, std::array{min_ev, max_ev});
    }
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
internal::CisSnapshot TDA<RHF>::snapshot(Frame& work, int hi, const internal::CisSnapshot* center) const
{
    const RHF& src = *mf_;
    if (src.periodic() || src.density_fitting() != RI::None || src.coulomb() != Coulomb::Direct ||
        src.mom() != MomStyle::Off || src.is_cpmd() || src.is_xl_bomd() || src.solvent_eps_ != 0 || src.mpi())
        throw std::invalid_argument("TDA NAC requires molecular exact-integral Aufbau RHF");

    auto owner = std::make_unique<RHF>(src.basis(), src.charge());
    auto& r = *owner;
    if (center)
        r.central_jk_ = center->owner->post_hf_coulomb_cache_();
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
    const int occupied = hessian.n_occ();
    const internal::TDHFPack solver{hessian, internal::Channel::singlet};
    auto roots = solver.tda(hi + 1 + std::min(2, hessian.n_ov() - hi - 1));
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
    return {std::move(owner), occupied, std::move(ordered), std::move(roots.X), std::move(roots.omega)};
}

template <>
RealMatrix TDA<RHF>::overlap(const internal::CisSnapshot& left, const internal::CisSnapshot& right)
{
    if (left.occupied != right.occupied)
        throw std::runtime_error("TDA NAC: occupations changed");
    if (left.orbitals.shape() != right.orbitals.shape())
        throw std::runtime_error("TDA NAC: basis changed");
    const auto central = left.owner->integral_view_();
    const auto pack = right.owner->integral_view_();
    RealMatrix cross = xt::empty<double>({central.shells.size(), pack.shells.size()});
    for (size_t i = 0; i < central.shells.size(); ++i)
    {
        for (size_t j = 0; j < pack.shells.size(); ++j)
            cross(i, j) = native::overlap(central.shells[i], pack.shells[j]);
    }
    const RealMatrix m =
        xt::linalg::dot(xt::transpose(left.orbitals), RealMatrix(xt::linalg::dot(cross, right.orbitals)));
    return internal::cis_overlap(m, left.occupied, left.amplitudes, right.amplitudes);
}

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
    const int lo = std::min(state_i, state_j);
    const int hi = std::max(state_i, state_j);
    const bool swap = state_i > state_j;
    if (lo < 0 || lo == hi)
        throw std::invalid_argument("TDA NAC: distinct nonnegative roots required");
    Frame work(frame);
    const auto center = snapshot(work, hi);
    auto difference = [&] {
        return internal::aligned_difference(overlap(center, snapshot(work, hi, &center)), lo, hi);
    };
    constexpr double h = internal::nac_step;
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
template <typename Matrix>
void coeff_blocks(const RealMatrix& C, const std::vector<int>& occ, const std::vector<int>& virt, Matrix& Co,
                  Matrix& Cv)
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

} // namespace

namespace internal
{

namespace
{
// Restricted selectors emit virtual-major pairs. A stable sort by occupied
// index restores the order used by the unrestricted amplitudes and gradients.
std::vector<Transition> spin_transitions(const RealVector& eps, const std::vector<int>& occ,
                                         const std::vector<int>& virt, const TransitionSelection& selection)
{
    std::vector<Transition> pairs;
    if (std::holds_alternative<std::monostate>(selection))
    {
        if (occ.size() * virt.size() > 512)
            throw std::runtime_error("Unrestricted response exceeds dense threshold 512");
        pairs.reserve(occ.size() * virt.size());
        for (int i = 0; i < static_cast<int>(occ.size()); ++i)
        {
            for (int a = 0; a < static_cast<int>(virt.size()); ++a)
                pairs.push_back({a, i, eps(virt[a]) - eps(occ[i])});
        }
        return pairs;
    }
    const RealVector eo = xt::view(eps, xt::keep(occ));
    const RealVector ev = xt::view(eps, xt::keep(virt));
    const auto* window = std::get_if<std::array<double, 2>>(&selection);
    const auto space = window ? TransitionSpace(eo, ev, (*window)[0], (*window)[1], TransitionSpace::Empty::Allow)
                              : TransitionSpace(eo, ev, std::get<int>(selection));
    pairs.assign(space.pairs().begin(), space.pairs().end());
    std::ranges::stable_sort(pairs, {}, &Transition::i);
    return pairs;
}

} // namespace

UnrestrictedCasida::UnrestrictedCasida(const SlaterDeterminant& det, const IntegralView& pack, int n_states,
                                       Kernel interaction, TransitionSelection selection, const ExactJK* cache)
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
    if (kernel != Kernel::Coulomb && !std::holds_alternative<std::monostate>(selection))
        throw std::invalid_argument("Selected response requires LSDA");
    alpha_pairs = spin_transitions(ea, occ_a, virt_a, selection);
    beta_pairs = spin_transitions(eb, occ_b, virt_b, selection);
    const auto dim = alpha_pairs.size() + beta_pairs.size();
    if (!dim && std::holds_alternative<std::array<double, 2>>(selection))
        throw std::invalid_argument("TDDFT::rew window contains no transitions");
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
    na = static_cast<int>(alpha_pairs.size());
    nb = static_cast<int>(beta_pairs.size());
    nov = na + nb;
    const bool projected = dim != occ_a.size() * virt_a.size() + occ_b.size() * virt_b.size();
    xt::xtensor<double, 4> scratch;
    if (!pack.ERI.size() && !(projected && cache))
        scratch = pack.eri_working();
    const auto& eri = pack.ERI.size() ? pack.ERI : scratch;
    if (!(projected && cache) && eri.shape() != std::array<std::size_t, 4>{n, n, n, n})
        throw std::invalid_argument("Unrestricted response: inconsistent AO dimensions");
    coeff_blocks(Ca, occ_a, virt_a, Coa, Cva);
    coeff_blocks(Cb, occ_b, virt_b, Cob, Cvb);
    A = xt::zeros<double>({dim, dim});
    de.reserve(dim);
    for (const auto* spin : {&alpha_pairs, &beta_pairs})
    {
        for (const auto& pair : *spin)
            de.push_back(pair.gap);
    }

    if (projected)
    {
        projected_coulomb(eri, cache);
        for (int p = 0; p < nov; ++p)
            A(p, p) += de[p];
        return;
    }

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
    auto spin_blocks = [&](int offset, const std::vector<int>& occ, const std::vector<int>& virt, const RealMatrix& Co,
                           const RealMatrix& Cv) {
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
            A(row, row) += de[row];
        }
    };
    spin_blocks(0, occ_a, virt_a, Coa, Cva);
    spin_blocks(na, occ_b, virt_b, Cob, Cvb);
}

void UnrestrictedCasida::projected_coulomb(const xt::xtensor<double, 4>& eri, const ExactJK* cache)
{
    const auto dim = de.size();
    // A compact rectangle needs one half transform per spin block. Gather
    // the actual pairs afterwards, including the rectangular alpha-beta block.
    struct Block
    {
        xt::xtensor<double, 2> occupied, virtuals;
        std::vector<std::size_t> index;
        [[nodiscard]] std::size_t size() const { return occupied.shape(1) * virtuals.shape(1); }
    };
    const auto compact = [](const RealMatrix& co, const RealMatrix& cv, const std::vector<Transition>& pairs) {
        std::vector<int> oi(co.shape(1), -1);
        std::vector<int> va(cv.shape(1), -1);
        std::vector<int> o;
        std::vector<int> v;
        for (const auto& pair : pairs)
        {
            if (oi[pair.i] < 0)
            {
                oi[pair.i] = static_cast<int>(o.size());
                o.push_back(pair.i);
            }
            if (va[pair.a] < 0)
            {
                va[pair.a] = static_cast<int>(v.size());
                v.push_back(pair.a);
            }
        }
        Block block{xt::view(co, xt::all(), xt::keep(o)), xt::view(cv, xt::all(), xt::keep(v)), {}};
        for (const auto& pair : pairs)
            block.index.push_back(oi[pair.i] * v.size() + va[pair.a]);
        return block;
    };
    const auto alpha = compact(Coa, Cva, alpha_pairs);
    const auto beta = compact(Cob, Cvb, beta_pairs);
    // Limit the rectangle's O(n² * area) intermediate and O(area²)
    // output. Sparse windows instead pay O(n⁴ m + n² m²) for m pairs.
    if (alpha.size() + beta.size() <= 2 * dim)
    {
        const auto add = [&](const Block& left, const Block& right, int row, int col) {
            if (left.index.empty() || right.index.empty())
                return;
            const auto j = cache ? ao2mo_cached_ov(*cache, left.occupied, left.virtuals, right.occupied, right.virtuals)
                                 : ao2mo_block(eri, left.occupied, left.virtuals, right.occupied, right.virtuals);
            for (std::size_t p = 0; p < left.index.size(); ++p)
            {
                for (std::size_t q = 0; q < right.index.size(); ++q)
                    A(row + p, col + q) = j.data()[left.index[p] * right.size() + right.index[q]];
            }
        };
        add(alpha, alpha, 0, 0);
        add(alpha, beta, 0, na);
        add(beta, beta, na, na);
    }
    else
    {
        sparse_coulomb(eri, cache);
    }
    for (int p = na; p < nov; ++p)
    {
        for (int q = 0; q < na; ++q)
            A(p, q) = A(q, p);
    }
}

void UnrestrictedCasida::sparse_coulomb(const xt::xtensor<double, 4>& eri, const ExactJK* cache)
{
    const auto dim = de.size();
    const auto n = Coa.shape(0);
    // U_(mu nu),p = C_mu,i C_nu,a. Fold both orders into each
    // packed pair once, then form U^T (ERI U) in tiles of bra rows.
    const auto width = cache ? n * (n + 1) / 2 : n * n;
    if (width > std::numeric_limits<int>::max())
        throw std::overflow_error("UKS response exceeds BLAS dimensions");
    const auto stride = static_cast<int>(width);
    auto u = RealMatrix::from_shape({width, dim});
    for (int p = 0; p < nov; ++p)
    {
        const auto& co = p < na ? Coa : Cob;
        const auto& cv = p < na ? Cva : Cvb;
        const auto& pair = p < na ? alpha_pairs[p] : beta_pairs[p - na];
        std::size_t k = 0;
        for (std::size_t mu = 0; mu < n; ++mu)
        {
            for (std::size_t nu = 0; nu < (cache ? mu + 1 : n); ++nu)
            {
                double v = co(mu, pair.i) * cv(nu, pair.a);
                if (cache && nu != mu)
                    v += co(nu, pair.i) * cv(mu, pair.a);
                u(k++, p) = v;
            }
        }
    }
    constexpr int tile = 128;
    std::vector<double> ao(cache ? n * n : 0);
    std::vector<double> slab(cache ? width * tile : 0);
    auto tmp = RealMatrix::from_shape({tile, dim});
    for (int start = 0; start < stride; start += tile)
    {
        const int rows = std::min(tile, stride - start);
        if (cache)
        {
            for (int r = 0; r < rows; ++r)
            {
                cache->unpack_coulomb_cache_row(start + r, ao.data());
                auto* dst = slab.data() + r * width;
                for (std::size_t mu = 0; mu < n; ++mu)
                    dst = std::copy_n(ao.data() + mu * n, mu + 1, dst);
            }
        }
        const auto* data = cache ? slab.data() : eri.data() + start * width;
        linalg::internal::gemm('T', 'N', rows, nov, stride, 1., data, stride, u.data(), stride, 0., tmp.data(), tile);
        linalg::internal::gemm('T', 'N', nov, nov, rows, 1., u.data() + start, stride, tmp.data(), tile, 1., A.data(),
                               nov);
    }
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

// Integer occupations give rho_s = sum_i phi_si^2. Reuse the occupied
// projections needed for transitions, including a fully occupied spin.
void occupied_density(const RealMatrix& ao, const RealMatrix& co, int rows, RealMatrix& occupied, double* rho)
{
    const int n_basis = static_cast<int>(ao.shape()[0]);
    const int no = static_cast<int>(co.shape()[1]);
    constexpr int tile = XCGridBasis::kBlockSize;
    linalg::internal::gemm('T', 'N', rows, no, n_basis, 1, ao.data(), n_basis, co.data(), n_basis, 0, occupied.data(),
                           tile);
    std::fill_n(rho, rows, 0.);
    for (int i = 0; i < no; ++i)
    {
        for (int r = 0; r < rows; ++r)
            rho[r] += occupied(r, i) * occupied(r, i);
    }
}

// The density includes every occupied orbital, even when this spin
// contributes no transition. Only the selected products enter the kernel.
void transition_products(const RealMatrix& ao, const RealMatrix& occupied, const RealMatrix& Cv, int rows,
                         std::span<const internal::Transition> pairs, RealMatrix& virt, RealMatrix& P)
{
    if (pairs.empty())
        return;
    const int n_basis = static_cast<int>(ao.shape()[0]);
    const int nv = static_cast<int>(Cv.shape()[1]);
    constexpr int tile = XCGridBasis::kBlockSize;
    linalg::internal::gemm('T', 'N', rows, nv, n_basis, 1, ao.data(), n_basis, Cv.data(), n_basis, 0, virt.data(),
                           tile);
    for (std::size_t p = 0; p < pairs.size(); ++p)
    {
        for (int r = 0; r < rows; ++r)
            P(r, p) = occupied(r, pairs[p].i) * virt(r, pairs[p].a);
    }
}

// P^T diag(w f_ss) P = W+^T W+ - W-^T W-. Pack by sign once
// per tile and form only the lower triangle of each Gram matrix.
void add_same_spin(const RealMatrix& p, double* weights, int rows, RealMatrix& weighted, RealMatrix& a, int offset)
{
    const int n = static_cast<int>(p.shape()[1]);
    const int dim = static_cast<int>(a.shape()[0]);
    constexpr int tile = XCGridBasis::kBlockSize;
    if (!n)
        return;
    int order[tile];
    int positive = 0;
    int negative = 0;
    for (int r = 0; r < rows; ++r)
    {
        const double v = weights[r];
        if (v < 0)
        {
            order[negative++] = r;
        }
        else
        {
            order[rows - ++positive] = r;
        }
        weights[r] = std::sqrt(std::abs(v));
    }
    for (int j = 0; j < n; ++j)
    {
        for (int r = 0; r < rows; ++r)
            weighted(r, j) = weights[order[r]] * p(order[r], j);
    }
    double* block = a.data() + offset;
    if (positive)
        linalg::internal::syrk_lower('T', n, positive, 1., weighted.data() + negative, tile, 1., block, dim);
    if (negative)
        linalg::internal::syrk_lower('T', n, negative, -1., weighted.data(), tile, 1., block, dim);
}

/// @brief Build spin-conserving Casida A for UKS/LSDA (pure, α_hf = 0).
internal::UnrestrictedCasida build_uks_lsda_casida_A(const SlaterDeterminant& det, const internal::IntegralView& pack,
                                                     const UKS& mf, int n_states, MolecularGrid& grid,
                                                     internal::TransitionSelection selection = {},
                                                     const internal::ExactJK* cache = nullptr)
{
    internal::UnrestrictedCasida w(det, pack, n_states, internal::UnrestrictedCasida::Kernel::Coulomb, selection,
                                   cache);
    if (pack.shells.empty())
        throw std::runtime_error("UKS response requires AO shells");
    if (mf.exact_exchange().value_or(0) != 0)
        throw std::invalid_argument("UKS response requires pure LSDA");
    const auto grid_atoms = pack.elemental_atoms();
    grid = MolecularGrid(grid_atoms.data(), static_cast<int>(grid_atoms.size()), mf.grid_level(), mf.n_radial(),
                         mf.n_angular());

    // Grid basis values are Cartesian even for a spherical working basis.
    const auto cartesian = [&](const RealMatrix& c) -> RealMatrix {
        if (pack.spherical())
            return xt::linalg::dot(pack.c2s, c);
        return c;
    };
    const auto Coa = cartesian(w.Coa);
    const auto Cva = cartesian(w.Cva);
    const auto Cob = cartesian(w.Cob);
    const auto Cvb = cartesian(w.Cvb);
    const int n_basis = static_cast<int>(Coa.shape()[0]);
    const int G = static_cast<int>(grid.points.size());

    using linalg::internal::gemm;
    constexpr int tile = XCGridBasis::kBlockSize;
    RealMatrix ao = RealMatrix::from_shape({static_cast<std::size_t>(n_basis), tile});
    RealMatrix occ_a = RealMatrix::from_shape({tile, static_cast<std::size_t>(w.noa)});
    RealMatrix occ_b = RealMatrix::from_shape({tile, static_cast<std::size_t>(w.nob)});
    RealMatrix virt = RealMatrix::from_shape({tile, static_cast<std::size_t>(std::max(w.nva, w.nvb))});
    RealMatrix alpha = RealMatrix::from_shape({tile, static_cast<std::size_t>(w.na)});
    RealMatrix beta = RealMatrix::from_shape({tile, static_cast<std::size_t>(w.nb)});
    RealMatrix weighted = RealMatrix::from_shape({tile, static_cast<std::size_t>(std::max(w.na, w.nb))});
    double quadrature[tile];
    double rho_a[tile];
    double rho_b[tile];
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
            quadrature[rows++] = weight;
        }
        if (!rows)
            continue;

        occupied_density(ao, Coa, rows, occ_a, rho_a);
        occupied_density(ao, Cob, rows, occ_b, rho_b);
        int active = 0;
        for (int r = 0; r < rows; ++r)
        {
            const auto [faa, fab, fbb] = internal::lsda_derivatives(rho_a[r], rho_b[r]).f;
            if (!(std::fabs(faa) > 0.0 || std::fabs(fab) > 0.0 || std::fabs(fbb) > 0.0))
                continue;
            const double weight = quadrature[r];
            aa[active] = weight * faa;
            ab[active] = weight * fab;
            bb[active] = weight * fbb;
            if (active != r)
            {
                std::copy_n(&ao(0, r), n_basis, &ao(0, active));
                for (int i = 0; i < w.noa; ++i)
                    occ_a(active, i) = occ_a(r, i);
                for (int i = 0; i < w.nob; ++i)
                    occ_b(active, i) = occ_b(r, i);
            }
            ++active;
        }
        rows = active;
        if (!rows)
            continue;

        transition_products(ao, occ_a, Cva, rows, w.alpha_pairs, virt, alpha);
        transition_products(ao, occ_b, Cvb, rows, w.beta_pairs, virt, beta);

        add_same_spin(alpha, aa, rows, weighted, w.A, 0);
        add_same_spin(beta, bb, rows, weighted, w.A, w.na * (w.nov + 1));
        if (w.na && w.nb)
        {
            for (int j = 0; j < w.na; ++j)
            {
                for (int r = 0; r < rows; ++r)
                    weighted(r, j) = ab[r] * alpha(r, j);
            }
            gemm('T', 'N', w.nb, w.na, rows, 1., beta.data(), tile, weighted.data(), tile, 1., w.A.data() + w.na,
                 w.nov);
        }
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
    roots.pack(out, {w.noa, w.nob}, {w.nva, w.nvb}, {w.alpha_pairs, w.beta_pairs});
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
            position(p, axis) = d_mo_a(w.alpha_pairs[p].i, w.alpha_pairs[p].a);
        for (int p = 0; p < w.nb; ++p)
            position(w.na + p, axis) = d_mo_b(w.beta_pairs[p].i, w.beta_pairs[p].a);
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
    if (!result.amplitudes)
        throw std::logic_error("UHF-TDA: missing spin amplitudes");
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
    MolecularGrid grid;
    const auto w = build_uks_lsda_casida_A(det, pack, mf, n_states, grid);

    const auto roots = w.tda();
    return package_unrestricted(pack, w, roots, /*tda_flag=*/true);
}

template <>
ExcitedStatesResult TDDFT<UKS>::solve(int n_states, ExcitationChannel /*unused*/) const
{
    return unrestricted(n_states, {});
}

template <typename Method>
ExcitedStatesResult TDDFT<Method>::unrestricted(int n_states, internal::TransitionSelection selection) const
    requires std::same_as<Method, UKS>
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
    if (!mf.converged())
        throw std::runtime_error("TDDFT::solve requires a converged UKS solve");
    const SlaterDeterminant& det = mf.determinant();
    if (det.restricted() || det.generalized())
        throw std::runtime_error("TDDFT::solve: requires an unrestricted (UKS) determinant");
    if (mf.xc() != xc::XCType::LSDA)
    {
        throw std::runtime_error("TDDFT::solve: only LSDA is implemented (pure open-shell ALDA); "
                                 "requested functional is not LSDA (no fallback)");
    }

    const internal::IntegralView pack = mf.integral_view_();
    MolecularGrid grid;
    const auto w = build_uks_lsda_casida_A(det, pack, mf, n_states, grid, selection, mf.post_hf_coulomb_cache_());

    const auto roots = internal::LsdaSpectrum::lowest_roots(w.A, w.de, n_states);
    return package_unrestricted(pack, w, roots, /*tda_flag=*/false);
}

template <typename Method>
std::vector<double> TDDFT<Method>::calc_forces(cpu::Frame& frame, int state) const
    requires std::same_as<Method, UKS>
{
    if (state < 0 || state >= 512)
        throw std::invalid_argument("TDDFT::calc_forces: state out of range");
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        auto values = units::evaluate_in(frame, "electronic", [&](Frame& work) { return calc_forces(work, state); });
        const units::Conversion force(native.force(), source.force());
        for (double& value : values)
            value = force(value);
        return values;
    }
    const auto& src = *mf_;
    if (src.xc() != xc::XCType::LSDA || src.exact_exchange().value_or(0) != 0 || src.vv10() || src.solvent_eps_ > 0 ||
        src.x2c() || !src.ghost_atoms().empty() || !src.ecp().empty() || src.density_fitting() != RI::None ||
        src.coulomb() != Coulomb::Direct || src.mom() != MomStyle::Off || !src.point_charges().empty() ||
        src.dispersion() || src.external_field() != std::array<double, 3>{} || src.is_cpmd() || src.is_xl_bomd() ||
        src.level_shift() != 0)
        throw std::invalid_argument("TDDFT::calc_forces requires canonical all-electron vacuum UKS with pure LSDA");
    UKS probe{src.basis(), src.n_alpha(), src.n_beta(), src.xc(), src.charge()};
    probe.copy_settings_(src);
    probe.calc_energy(std::as_const(frame));
    if (!probe.converged())
        throw std::runtime_error("TDDFT::calc_forces: SCF did not converge");
    const auto pack = probe.integral_view_();
    if (pack.has_ecp)
        throw std::invalid_argument("TDDFT::calc_forces requires an all-electron basis");
    MolecularGrid grid;
    const auto w = build_uks_lsda_casida_A(probe.determinant(), pack, probe, state + 1, grid);
    internal::ExactJK local;
    const auto* jk = probe.post_hf_coulomb_cache_();
    if (!jk)
    {
        local.prepare(pack, src.max_memory_mb());
        jk = &local;
    }
    return internal::uks_tddft_forces(pack, *jk, probe.determinant(), w, grid, src.grid_level(), state);
}

namespace
{

struct SfSpin
{
    using Spin = SlaterDeterminant::Spin;
    SfSpin(const SlaterDeterminant& det, Spin spin) : energy(det.orbital_energies(spin))
    {
        split_occ_virt(det.occupations(spin), occ, virt);
        coeff_blocks(det.coefficients(spin), occ, virt, Co, Cv);
    }

    const RealVector& energy;
    std::vector<int> occ, virt;
    RealMatrix Co, Cv;
};

// Spin orthogonality removes the direct term. Each A block couples flips
// within a single direction, with virtual index varying fastest.
RealMatrix sf_cis_A(const SfSpin& from, const SfSpin& to, const internal::ExactJK& cache, const RealVector& gaps,
                    int offset)
{
    const auto ijab = ao2mo_cached_ov(cache, from.Co, from.Co, to.Cv, to.Cv);
    const auto nv = to.virt.size();
    const auto n = from.occ.size() * nv;
    RealMatrix A = xt::empty<double>({n, n});
    for (std::size_t col = 0; col < n; ++col)
    {
        const auto j = col / nv;
        const auto b = col % nv;
        for (std::size_t row = 0; row <= col; ++row)
        {
            const auto i = row / nv;
            const auto a = row % nv;
            A(row, col) = A(col, row) = -0.5 * (ijab(i, j, a, b) + ijab(j, i, b, a));
        }
        A(col, col) += gaps(offset + col);
    }
    return A;
}

// Check the real pole using both columns of a conjugate pair. SpinFlipModes
// already normalizes positive-metric poles, as does the iterative TDA solver.
double sf_residual(int p, const RealMatrix& vectors, const RealMatrix& applied, double omega, int first, int width,
                   double metric = 1.)
{
    const int n = static_cast<int>(vectors.shape(0));
    double squared = 0.;
    for (int col = first; col < first + width; ++col)
    {
        for (int i = 0; i < n; ++i)
        {
            const double residual = applied(i, col) - (i < p ? omega : -omega) * vectors(i, col);
            squared += residual * residual;
        }
    }
    const double norm = std::sqrt(squared / metric);
    if (!std::isfinite(metric) || !(norm < internal::kDavidsonResTol))
        throw std::runtime_error("Spin-flip response: eigenpair residual must be below 1e-9 Ha");
    return norm;
}

ExcitedStatesResult sf_response(const UHF& mf, const internal::IntegralView& pack, const internal::ExactJK* cache,
                                int n_states, bool tda)
{
    if (!mf.has_result() || !mf.converged())
        throw std::runtime_error("Spin-flip response: converge UHF with calc_energy(frame) first");
    internal::ExactJK local;
    if (!cache)
    {
        local.prepare(pack, mf.max_memory_mb(), mf.mpi(), 0., 1e-15);
        cache = &local;
    }
    return internal::SpinFlipResponse::solve(mf.determinant(), *cache, mf.max_memory_mb(), n_states, tda);
}

} // namespace

ExcitedStatesResult internal::SpinFlipResponse::solve(const SlaterDeterminant& det, const ExactJK& jk,
                                                      double max_memory_mb, int n_states, bool tda)
{
    if (det.restricted() || det.generalized())
        throw std::runtime_error("Spin-flip response requires an unrestricted determinant");

    const SfSpin alpha(det, SfSpin::Spin::alpha);
    const SfSpin beta(det, SfSpin::Spin::beta);
    const bool lower = alpha.occ.size() >= beta.occ.size();
    const auto& major = lower ? alpha : beta;
    const auto& minor = lower ? beta : alpha;
    const auto dimensions = [](const SfSpin& from, const SfSpin& to) {
        if (!from.occ.empty() &&
            to.virt.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) / from.occ.size())
            throw std::length_error("Spin-flip sector exceeds the linear algebra index range");
        return static_cast<int>(from.occ.size() * to.virt.size());
    };
    const int p = dimensions(major, minor);
    const int q = tda ? 0 : dimensions(minor, major);
    if (p == 0)
        throw std::runtime_error("Spin-flip response needs majority occupied and minority virtual orbitals");
    if (n_states < 1 || n_states > p)
        throw std::invalid_argument("Spin-flip response: n_states outside [1, " + std::to_string(p) + "]");
    if (p > std::numeric_limits<int>::max() - q)
        throw std::length_error("Spin-flip response exceeds the linear algebra index range");
    const int n = p + q;
    RealVector gaps = xt::empty<double>({n});
    const auto fill_gaps = [&](const SfSpin& from, const SfSpin& to, int offset) {
        for (int i : from.occ)
        {
            for (int a : to.virt)
                gaps(offset++) = to.energy(a) - from.energy(i);
        }
    };
    fill_gaps(major, minor, 0);
    if (q)
        fill_gaps(minor, major, p);

    const SpinFlipResponse action(jk, {major.Co, minor.Cv}, {minor.Co, major.Cv}, gaps);
    const double budget = max_memory_mb * 1e6;
    const bool dense = small(p, tda) && jk.cached() && 8. * sizeof(double) * n * n + jk.cache_bytes() <= budget;
    internal::SfRoots roots;
    if (dense)
    {
        RealMatrix matrix = sf_cis_A(major, minor, jk, gaps, 0);
        if (q)
        {
            RealMatrix full = xt::empty<double>({n, n});
            xt::view(full, xt::range(0, p), xt::range(0, p)) = matrix;
            xt::view(full, xt::range(p, n), xt::range(p, n)) = sf_cis_A(minor, major, jk, gaps, p);
            const auto ibaj = ao2mo_cached_ov(jk, major.Co, major.Cv, minor.Cv, minor.Co);
            const auto na = minor.virt.size();
            const auto nb = major.virt.size();
            for (int col = 0; col < q; ++col)
            {
                for (int row = 0; row < p; ++row)
                    full(row, p + col) = full(p + col, row) = -ibaj(row / na, col % nb, row % na, col / nb);
            }
            matrix = std::move(full);
        }
        // Validate the entire dense spectrum before selecting the requested roots.
        if (tda)
        {
            auto [w, u] = xt::linalg::eigh(matrix);
            const RealMatrix applied = xt::linalg::dot(matrix, u);
            for (int j = 0; j < n; ++j)
            {
                const auto v = xt::view(u, xt::all(), j);
                sf_residual(p, u, applied, w(j), j, 1, internal::vdot(v, v));
            }
            roots.omega = xt::view(w, xt::range(0, n_states));
            roots.vectors = xt::view(u, xt::all(), xt::range(0, n_states));
            roots.widths.assign(n_states, 1);
        }
        else
        {
            std::vector<int> metric(n, -1);
            std::fill_n(metric.begin(), p, 1);
            const internal::SpinFlipModes modes(matrix, metric);
            const RealMatrix applied = xt::linalg::dot(matrix, modes.vectors);
            for (std::size_t k = 0; k < modes.physical.size();)
            {
                const int j = modes.physical[k];
                sf_residual(p, modes.vectors, applied, modes.real(j), j, modes.width(j));
                k += modes.width(j);
            }
            roots = internal::sf_selected(modes, n_states, nullptr);
        }
    }
    else if (tda)
    {
        auto pairs = internal::tda_iteration(
            gaps, action.diagonal(), n_states, false,
            [&](const RealMatrix& v, RealMatrix& w, int first, int last) { action.apply(v, w, first, last); });
        roots.omega = std::move(pairs.omega);
        roots.vectors = xt::transpose(pairs.X);
        roots.widths.assign(n_states, 1);
    }
    else
    {
        roots = internal::sf_rpa_davidson(action, gaps, p, n_states);
    }

    // A fresh product checks the original equation, independently of restart
    // rotations and the projected eigensolver. Columns have unit metric norm.
    RealMatrix applied = xt::empty<double>(roots.vectors.shape());
    action.apply(roots.vectors, applied, 0, static_cast<int>(applied.shape(1)));
    const auto count = static_cast<std::size_t>(n_states);
    ExcitedStatesResult out;
    out.channel = ExcitationChannel::triplet;
    out.tda = tda;
    out.oscillator_strength.assign(count, 0.);
    out.transition_dipole_au = xt::zeros<double>({count, std::size_t{3}});
    int col = 0;
    for (int j = 0; j < n_states; ++j)
    {
        const int width = roots.widths[j];
        out.residual_norm_ha.push_back(sf_residual(p, roots.vectors, applied, roots.omega(j), col, width));
        col += width;
        out.energy_ev.push_back(roots.omega(j) * units::kHartreeInEv);
    }
    return out;
}

template <typename Method>
ExcitedStatesResult SfTDA<Method>::solve(int n_states) const
{
    const auto pack = mf_->integral_view_();
    const auto* cache = mf_->post_hf_coulomb_cache_();
    return sf_response(*mf_, pack, cache, n_states, true);
}

template <typename Method>
ExcitedStatesResult SfTDHF<Method>::solve(int n_states) const
{
    const auto pack = mf_->integral_view_();
    const auto* cache = mf_->post_hf_coulomb_cache_();
    return sf_response(*mf_, pack, cache, n_states, false);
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
