/// @file cpu/scf/g0w0_cd.cpp
/// @brief Contour deformation for diagonal G0W0 (Zhu & Chan, JCTC 17, 727, 2021).
#include "atomiverse/cpu/scf/g0w0.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/contour_screening.h"
#include "atomiverse/cpu/scf/internal/density_fitting.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{
namespace
{
using Complex = std::complex<double>;
using linalg::internal::gemm;
using linalg::internal::syrk_lower;
constexpr double one = 1.0;

struct Node
{
    double nu;
    double weight;
};

// Positive half-axis, ν = (1+x)/(2(1-x)). The Jacobian is 1/(1-x)².
std::vector<Node> frequencies(int nw)
{
    std::vector<Node> grid(nw);
    for (int i = 0; i < nw / 2 + nw % 2; ++i)
    {
        double x = std::cos(std::numbers::pi * (i + 0.75) / (nw + 0.5));
        double slope = 0;
        for (int step = 0;; ++step)
        {
            if (step == 32)
                throw std::runtime_error("G0W0: Legendre node did not converge");
            const double p = std::legendre(nw, x);
            slope = nw * (std::legendre(nw - 1, x) - x * p) / (1 - x * x);
            if (std::abs(p / slope) < 1e-15)
                break;
            x -= p / slope;
        }
        const double w = 2 / ((1 - x * x) * slope * slope);
        grid[i] = {0.5 * (1 - x) / (1 + x), w / ((1 + x) * (1 + x))};
        grid[nw - 1 - i] = {0.5 * (1 + x) / (1 - x), w / ((1 - x) * (1 - x))};
    }
    return grid;
}
} // namespace

namespace internal
{

// Wc = (I - X D Xᵀ)⁻¹ - I = X (D⁻¹ - XᵀX)⁻¹ Xᵀ.
// With T transitions and A auxiliaries, factor only min(T,A) rows.
// For T < A both XᵀX and XᵀB are independent of the integration node.
ContourScreening::ContourScreening(RealMatrix x, RealMatrix b, std::vector<double> gaps) : gaps_(std::move(gaps))
{
    const int a = static_cast<int>(x.shape(0));
    const int t = static_cast<int>(x.shape(1));
    const int count = static_cast<int>(b.shape(1));
    if (t < a)
    {
        gram_.resize({x.shape(1), x.shape(1)});
        gram_.fill(0);
        pairs_.resize({x.shape(1), b.shape(1)});
        syrk_lower('T', t, a, one, x.data(), a, 0, gram_.data(), t);
        gemm('T', 'N', t, count, a, one, x.data(), a, b.data(), a, 0, pairs_.data(), t);
    }
    else
    {
        x_ = std::move(x);
        pairs_ = std::move(b);
    }
}

// Per node O(N³ + N² count), plus O(A² T) for auxiliary-space screening.
// LLᵀ = G - D⁻¹ or I - XDXᵀ. One triangular solve gives each quadratic
// form as a squared norm, with no inverse or four-index screened tensor.
void ContourScreening::imaginary(double nu, std::span<double> values) const
{
    const int n = static_cast<int>(pairs_.shape(0));
    const int count = static_cast<int>(pairs_.shape(1));
    const int t = static_cast<int>(gaps_.size());
    const bool reduced = gram_.size() != 0;
    RealMatrix factor = RealMatrix::from_shape({pairs_.shape(0), pairs_.shape(0)});
    if (reduced)
    {
        factor = gram_;
        for (int i = 0; i < t; ++i)
        {
            const double d = gaps_[i];
            factor(i, i) += (nu * nu + d * d) / (4 * d);
        }
    }
    else
    {
        RealMatrix u = x_;
        for (int i = 0; i < t; ++i)
        {
            const double d = gaps_[i];
            const double scale = std::sqrt(4 * d / (nu * nu + d * d));
            for (int j = 0; j < n; ++j)
                u(j, i) *= scale;
        }
        syrk_lower('N', n, t, one, u.data(), n, 0, factor.data(), n);
        for (int i = 0; i < n; ++i)
            factor(i, i) += 1;
    }
    int info = 0;
    dpotrf_("L", &n, factor.data(), &n, &info);
    if (info != 0)
        throw std::runtime_error("G0W0: imaginary-axis factorization failed");
    RealMatrix rhs = pairs_;
    dtrsm_("L", "L", "N", "N", &n, &count, &one, factor.data(), &n, rhs.data(), &n);
    for (int k = 0; k < count; ++k)
    {
        double value = 0;
        for (int j = 0; j < n; ++j)
            value += rhs(j, k) * rhs(j, k);
        if (reduced)
        {
            value = -value;
        }
        else
        {
            for (int j = 0; j < n; ++j)
                value -= pairs_(j, k) * pairs_(j, k);
        }
        values[k] = value;
    }
}

// Write h = gap - iη, z = (u + iη)², S = diag(2√h). The broadened
// response is 4h/(z - h²), so (D⁻¹ - G)⁻¹ = S (zI - H)⁻¹ S with
// H = diag(h²) + S G S. Factor -H = Q T Q† once in O(n³). The unitary
// Schur basis also works for clustered or defective eigenvalues.
void ContourScreening::factor_residues(double eta)
{
    factored_eta_.reset();
    const int n = static_cast<int>(gaps_.size());
    scale_.resize(n);
    schur_.resize(gram_.size());
    vectors_.resize(gram_.size());
    diagonal_.resize(n);
    source_.resize(2 * gaps_.size());
    projected_.resize(2 * gaps_.size());
    for (int i = 0; i < n; ++i)
    {
        const Complex h(gaps_[i], -eta);
        scale_[i] = 2.0 * std::sqrt(h);
        const auto offset = static_cast<std::size_t>(i) * n;
        for (int j = 0; j <= i; ++j)
        {
            const Complex entry = -scale_[i] * gram_(i, j) * scale_[j];
            schur_[offset + j] = entry;
            schur_[static_cast<std::size_t>(j) * n + i] = entry;
        }
        schur_[offset + i] -= h * h;
    }
    const int length = 64 * n;
    std::vector<Complex> work(length);
    std::vector<double> real_work(n);
    int selected = 0;
    int info = 0;
    zgees_("V", "N", nullptr, &n, reinterpret_cast<double*>(schur_.data()), &n, &selected,
           reinterpret_cast<double*>(diagonal_.data()), reinterpret_cast<double*>(vectors_.data()), &n,
           reinterpret_cast<double*>(work.data()), &length, real_work.data(), nullptr, &info);
    if (info != 0)
        throw std::runtime_error("G0W0: real-axis Schur decomposition failed");
    factored_eta_ = eta;
}

Complex ContourScreening::residue(int pair, double energy, double mu, double pole, double eta)
{
    if (!(std::min(energy, mu) < pole && pole < std::max(energy, mu)))
        return {};
    const int n = static_cast<int>(pairs_.shape(0));
    const int t = static_cast<int>(gaps_.size());
    const double u = std::abs(pole - energy);
    const double* b = pairs_.data() + static_cast<std::size_t>(pair) * n;
    constexpr int nrhs = 1;
    if (gram_.size() != 0)
    {
        if (factored_eta_ != eta)
            factor_residues(eta);
        // O(n²) per pole. Project both S b and its conjugate because the
        // quadratic form uses an ordinary transpose even for complex S.
        const Complex shift(u, eta);
        for (int i = 0; i < n; ++i)
        {
            source_[i] = scale_[i] * b[i];
            source_[n + i] = std::conj(source_[i]);
            const Complex pivot = diagonal_[i] + shift * shift;
            if (pivot == Complex{})
                throw std::runtime_error("G0W0: singular real-axis shift");
            schur_[static_cast<std::size_t>(i) * n + i] = pivot;
        }
        constexpr double alpha[2] = {1, 0};
        constexpr double zero[2] = {};
        constexpr int columns = 2;
        zgemm_("C", "N", &n, &columns, &n, alpha, reinterpret_cast<const double*>(vectors_.data()), &n,
               reinterpret_cast<const double*>(source_.data()), &n, zero, reinterpret_cast<double*>(projected_.data()),
               &n);
        ztrsm_("L", "U", "N", "N", &n, &nrhs, alpha, reinterpret_cast<const double*>(schur_.data()), &n,
               reinterpret_cast<double*>(projected_.data()), &n);
        Complex value{};
        for (int i = 0; i < n; ++i)
            value += std::conj(projected_[n + i]) * projected_[i];
        return energy > mu ? value : -value;
    }

    const auto response = [u, eta](double d) { return 2.0 * (1.0 / Complex(u - d, 2 * eta) - 1.0 / (u + d)); };
    std::vector<Complex> mat(static_cast<std::size_t>(n) * n);
    {
        RealMatrix weighted = RealMatrix::from_shape(x_.shape());
        RealMatrix part = RealMatrix::from_shape({pairs_.shape(0), pairs_.shape(0)});
        for (int axis = 0; axis < 2; ++axis)
        {
            for (int i = 0; i < t; ++i)
            {
                const Complex r = response(gaps_[i]);
                const double scale = axis == 0 ? r.real() : r.imag();
                for (int j = 0; j < n; ++j)
                    weighted(j, i) = scale * x_(j, i);
            }
            gemm('N', 'T', n, n, t, -one, weighted.data(), n, x_.data(), n, 0, part.data(), n);
            for (std::size_t i = 0; i < mat.size(); ++i)
                mat[i] += axis == 0 ? Complex(part.data()[i], 0) : Complex(0, part.data()[i]);
        }
        for (int j = 0; j < n; ++j)
            mat[static_cast<std::size_t>(j) * n + j] += 1;
    }
    // Complex symmetric (ordinary transpose). Pivoted LDLᵀ, one RHS.
    std::vector<Complex> rhs(b, b + n);
    std::vector<int> pivots(n);
    const int length = 64 * n;
    std::vector<Complex> work(length);
    int info = 0;
    zsysv_("L", &n, &nrhs, reinterpret_cast<double*>(mat.data()), &n, pivots.data(),
           reinterpret_cast<double*>(rhs.data()), &n, reinterpret_cast<double*>(work.data()), &length, &info);
    if (info != 0)
        throw std::runtime_error("G0W0: real-axis factorization failed");
    Complex value{};
    for (int j = 0; j < n; ++j)
        value += b[j] * (rhs[j] - b[j]);
    return energy > mu ? value : -value;
}
} // namespace internal

namespace
{
// Transform B_P to Cᵀ B_P C in panels. Retain only the occupied–virtual
// columns and the columns needed for the requested diagonal self-energies.
internal::ContourScreening screening(const internal::IntegralView& view, const RealMatrix& coefficients,
                                     const RealVector& eps, int occ, const std::vector<int>& targets)
{
    const internal::DensityFitting fit(view.shells, view.atoms, AuxBasis::Def2JKFIT);
    RealMatrix c = coefficients;
    if (view.spherical())
        c = xt::linalg::dot(view.c2s, c);
    const int n = fit.n_ao();
    const int a = fit.n_aux();
    const int m = static_cast<int>(eps.size());
    const int virt = m - occ;
    const int t = occ * virt;
    std::vector<double> gaps(t);
    for (int i = 0; i < occ; ++i)
    {
        for (int v = 0; v < virt; ++v)
            gaps[i * virt + v] = eps(occ + v) - eps(i);
    }
    RealMatrix x = RealMatrix::from_shape({static_cast<std::size_t>(a), gaps.size()});
    RealMatrix b = RealMatrix::from_shape({static_cast<std::size_t>(a), targets.size() * m});
    constexpr int panel = 32;
    std::vector<double> half(static_cast<std::size_t>(n) * m * panel);
    std::vector<double> mo(static_cast<std::size_t>(m) * m * panel);
    for (int p = 0; p < a; p += panel)
    {
        const int count = std::min(panel, a - p);
        gemm('T', 'N', n * count, m, n, one, fit.b_tensor().data() + static_cast<std::size_t>(p) * n * n, n, c.data(),
             n, 0, half.data(), n * count);
        gemm('T', 'N', m, m * count, n, one, c.data(), n, half.data(), n, 0, mo.data(), m);
        for (int k = 0; k < count; ++k)
        {
            const auto element = [&](int i, int j) { return mo[(static_cast<std::size_t>(i) * count + k) * m + j]; };
            for (int i = 0; i < occ; ++i)
            {
                for (int v = 0; v < virt; ++v)
                    x(p + k, i * virt + v) = element(i, occ + v);
            }
            for (std::size_t i = 0; i < targets.size(); ++i)
            {
                for (int j = 0; j < m; ++j)
                    b(p + k, i * m + j) = element(targets[i], j);
            }
        }
    }
    return {std::move(x), std::move(b), std::move(gaps)};
}

double secant_root(int p, double initial, const auto& residual)
{
    // Local secant branch. Divide by the larger residual to avoid
    // overflow and require both a small step and a small final residual.
    double x = initial;
    double y = 1.0001 * x + (x < 0 ? -0.0001 : 0.0001);
    double fx = residual(x);
    double fy = residual(y);
    if (std::abs(fy) < std::abs(fx))
    {
        std::swap(x, y);
        std::swap(fx, fy);
    }
    for (int step = 0; step < 100 && fx != fy; ++step)
    {
        const bool larger = std::abs(fy) > std::abs(fx);
        const double ratio = larger ? fx / fy : fy / fx;
        const double next = (larger ? x - ratio * y : y - ratio * x) / (1 - ratio);
        if (!std::isfinite(next))
            break;
        x = y;
        fx = fy;
        y = next;
        fy = residual(y);
        if (std::abs(y - x) <= 1e-11)
        {
            if (std::abs(fy) <= 1e-9)
                return y;
            break;
        }
    }
    throw std::runtime_error("G0W0: unconverged contour root for orbital " + std::to_string(p));
}
} // namespace

template <typename Method>
void G0W0<Method>::set_contour(int nw, double eta_ha)
{
    if (nw <= 0 || !(eta_ha > 0) || !std::isfinite(eta_ha))
        throw std::invalid_argument("G0W0: positive grid size and finite positive eta_ha required");
    nw_ = nw;
    eta_ha_ = eta_ha;
}

template <typename Method>
std::vector<double> G0W0<Method>::solve_cd(const std::vector<int>& orbitals) const
{
    if (linearized())
        throw std::invalid_argument("G0W0: contour deformation does not support linearized roots");
    if (mf_->periodic())
        throw std::invalid_argument("G0W0: contour deformation requires molecular RHF");
    if (!mf_->has_result() || !mf_->converged() || mf_->stages_stale_)
        throw std::runtime_error("G0W0: no SCF result — call calc_energy(frame) first");
    const auto& det = mf_->determinant();
    if (!det.restricted() || det.generalized() || mf_->density_fitting() != RI::None || mf_->coulomb() == Coulomb::RI)
        throw std::invalid_argument("G0W0: contour deformation requires unfitted closed-shell RHF");
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& eps = det.orbital_energies(spin);
    const auto& occupations = det.occupations(spin);
    const auto& c = det.coefficients(spin);
    const int m = static_cast<int>(eps.size());
    if (m < 2 || c.shape(1) != eps.size() || occupations.size() != eps.size() || !std::ranges::is_sorted(eps) ||
        !std::ranges::all_of(eps, [](double e) { return std::isfinite(e); }))
        throw std::invalid_argument("G0W0: ordered finite RHF spectrum required");
    int occ = 0;
    while (occ < m && occupations(occ) == 1)
        ++occ;
    if (occ == 0 || occ == m || !(eps(occ) > eps(occ - 1)) ||
        !std::ranges::all_of(std::span(occupations.data(), occupations.size()).subspan(occ),
                             [](double f) { return f == 0; }))
        throw std::invalid_argument("G0W0: integer Aufbau occupations with a positive gap required");
    if (orbitals.empty() || std::ranges::any_of(orbitals, [m](int p) { return p < 0 || p >= m; }))
        throw std::invalid_argument("G0W0: supply nonempty zero-based orbital indices in range");
    if (orbitals.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / m))
        throw std::length_error("G0W0: too many target pairs");
    const auto grid = frequencies(nw_);
    auto w = screening(mf_->integral_view_(), c, eps, occ, orbitals);
    const auto pairs = orbitals.size() * m;
    std::vector<double> cache(pairs * nw_);
    for (int j = 0; j < nw_; ++j)
        w.imaginary(grid[j].nu, std::span(cache).subspan(j * pairs, pairs));

    const double mu = std::midpoint(eps(occ - 1), eps(occ));
    std::vector<double> roots;
    roots.reserve(orbitals.size());
    for (std::size_t k = 0; k < orbitals.size(); ++k)
    {
        const int p = orbitals[k];
        // For exact RHF the diagonal exchange and mean-field correction
        // cancel. Keep finite broadening in both contour contributions.
        const auto residual = [&](double energy) {
            Complex sigma{};
            for (int i = 0; i < m; ++i)
            {
                const int pair = static_cast<int>(k) * m + i;
                const Complex z(energy - eps(i), i < occ ? -eta_ha_ : eta_ha_);
                for (int j = 0; j < nw_; ++j)
                {
                    const auto [nu, h] = grid[j];
                    sigma -= (h / std::numbers::pi) * cache[j * pairs + pair] * z / (z * z + nu * nu);
                }
                sigma += w.residue(pair, energy, mu, eps(i), eta_ha_);
            }
            return energy - eps(p) - sigma.real();
        };
        roots.push_back(secant_root(p, eps(p) + (p < occ ? -0.01 : 0.01), residual));
    }
    return roots;
}

template void G0W0<RHF>::set_contour(int, double);
template std::vector<double> G0W0<RHF>::solve_cd(const std::vector<int>&) const;

} // namespace ATV::cpu::scf
