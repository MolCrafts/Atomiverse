/// @file cpu/scf/internal/unrestricted_gw.cpp
/// @brief Spectral direct-RPA self-energy in a real collinear MO basis.
#include "atomiverse/cpu/scf/internal/unrestricted_gw.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/density_fitting.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf::internal
{
namespace
{
using Spin = SlaterDeterminant::Spin;
using linalg::internal::gemm;

// L[P,pq] = (C^T B_P C)[p,q]. Transform both sides in BLAS and
// retain only independent pairs for the O(n_aux n_mo^2 M) pole contraction.
RealMatrix transform(const RealMatrix& c, const DensityFitting& df)
{
    const int n = static_cast<int>(c.shape(1));
    const int nao = df.n_ao();
    const int aux = df.n_aux();
    RealMatrix l = RealMatrix::from_shape(std::array{aux, n * (n + 1) / 2});
    RealMatrix half = RealMatrix::from_shape(std::array{nao, n});
    RealMatrix mo = RealMatrix::from_shape(std::array{n, n});
    for (int k = 0; k < aux; ++k)
    {
        const auto* b = df.b_tensor().data() + static_cast<std::size_t>(k) * nao * nao;
        gemm('N', 'N', nao, n, nao, 1., b, nao, c.data(), nao, 0., half.data(), nao);
        gemm('T', 'N', n, n, nao, 1., c.data(), nao, half.data(), nao, 0., mo.data(), n);
        for (int p = 0; p < n; ++p)
        {
            for (int q = 0; q <= p; ++q)
            {
                l(k, symmetric_pair(p, q)) = mo(q, p);
            }
        }
    }
    return l;
}

// Keep the eigensolver workspace out of the larger MO residue contraction.
auto transition_density(const RealMatrix& ov, const RealVector& scale)
{
    const int m = static_cast<int>(scale.size());
    // dRPA: D² + 2 sqrt(D) F^T F sqrt(D), where both spins enter F.
    // U = sqrt(D) Z / sqrt(Omega) carries no closed-shell multiplicity.
    const int aux = static_cast<int>(ov.shape(0));
    RealMatrix h = RealMatrix::from_shape(std::array{m, m});
    linalg::internal::syrk_lower('T', m, aux, 2., ov.data(), aux, 0., h.data(), m);
    for (int j = 0; j < m; ++j)
    {
        for (int i = j; i < m; ++i)
        {
            h(i, j) *= scale(i) * scale(j);
        }
        const double d = scale(j) * scale(j);
        h(j, j) += d * d;
    }
    auto [omega, u] = xt::linalg::eigh(h);
    for (int j = 0; j < m; ++j)
    {
        if (!(omega(j) > 0.) || !std::isfinite(omega(j)))
        {
            throw std::runtime_error("UBSE: unstable direct RPA mode");
        }
        omega(j) = std::sqrt(omega(j));
        const double norm = 1. / std::sqrt(omega(j));
        for (int i = 0; i < m; ++i)
        {
            u(i, j) *= scale(i) * norm;
        }
    }
    RealMatrix fu = RealMatrix::from_shape(std::array{aux, m});
    gemm('N', 'N', aux, m, m, 1., ov.data(), aux, u.data(), m, 0., fu.data(), aux);
    return std::pair{std::move(omega), std::move(fu)};
}
} // namespace

double broadened_quasiparticle(double center, const RealMatrix& poles, const RealMatrix& weights)
{
    if (poles.shape() != weights.shape())
    {
        throw std::invalid_argument("UBSE: incompatible spectral weights");
    }
    // The diagonal exchange correction cancels on exact UHF. Three
    // propagator widths enter Re Sigma, with eta = 0.005 Ha on each.
    const auto residual = [&](double w) {
        constexpr double width = 3. * 0.005;
        double sigma = 0.;
        for (std::size_t k = 0; k < poles.size(); ++k)
        {
            const double x = w - poles.data()[k];
            sigma += weights.data()[k] * x / (x * x + width * width);
        }
        return w - center - sigma;
    };
    // Follow the local secant branch from the orbital energy. Selecting
    // the largest zero-width spectral weight can select another satellite.
    const double h = std::pow(std::numeric_limits<double>::epsilon(), 0.33);
    double prev = center;
    double w = center * (1. + h) + (center >= 0. ? h : -h);
    double old = residual(prev);
    if (old == 0.)
    {
        return prev;
    }
    for (int iter = 0; iter < 200; ++iter)
    {
        const double r = residual(w);
        if (!std::isfinite(r) || r == old)
        {
            break;
        }
        const double step = r * (w - prev) / (r - old);
        prev = w;
        old = r;
        w -= step;
        if (std::abs(step) < 1e-13)
        {
            break;
        }
    }
    if (!(std::abs(residual(w)) <= 1e-9))
    {
        throw std::runtime_error("UBSE: quasiparticle residual exceeds 1e-9 Ha");
    }
    return w;
}

UnrestrictedGW unrestricted_gw(const SlaterDeterminant& det, const IntegralView& ints)
{
    if (det.restricted() || det.generalized() ||
        det.coefficients(Spin::alpha).shape() != det.coefficients(Spin::beta).shape())
    {
        throw std::invalid_argument("UBSE: expected matching collinear UHF orbital spaces");
    }
    const int n = static_cast<int>(det.orbital_energies(Spin::alpha).size());
    const std::array<int, 2> occ{det.n_electrons(Spin::alpha), det.n_electrons(Spin::beta)};
    const int m = occ[0] * (n - occ[0]) + occ[1] * (n - occ[1]);
    if (m <= 0)
    {
        throw std::invalid_argument("UBSE: no same-spin excitations");
    }

    UnrestrictedGW result;
    result.qp.resize(std::array{2, n});
    std::array<RealMatrix, 2> factors;
    RealVector scale = RealVector::from_shape(std::array{m});
    {
        const DensityFitting df(ints.shells, ints.atoms, AuxBasis::Def2JKFIT);
        const int aux = df.n_aux();
        result.ov.resize(std::array{aux, m});
        int col = 0;
        for (int s = 0; s < 2; ++s)
        {
            const auto spin = s == 0 ? Spin::alpha : Spin::beta;
            const auto& eps = det.orbital_energies(spin);
            const int o = occ[s];
            const int v = n - o;
            RealMatrix c = det.coefficients(spin);
            const auto finite = [](double x) { return std::isfinite(x); };
            if (c.shape(0) != static_cast<std::size_t>(ints.n_basis) || !std::ranges::all_of(c, finite) ||
                !std::ranges::all_of(eps, finite))
            {
                throw std::invalid_argument("UBSE: invalid UHF orbitals");
            }
            for (int p = 0; p < n; ++p)
            {
                if (det.occupations(spin)(p) != (p < o ? 1. : 0.))
                {
                    throw std::invalid_argument("UBSE: integer Aufbau occupations required");
                }
            }
            if (ints.spherical())
            {
                c = xt::linalg::dot(ints.c2s, c);
            }
            factors[s] = transform(c, df);
            result.oo[s].resize(std::array{aux, o * (o + 1) / 2});
            result.vv[s].resize(std::array{aux, v * (v + 1) / 2});
            const auto* l = factors[s].data();
            std::copy_n(l, result.oo[s].size(), result.oo[s].data());
            for (int a = 0; a < v; ++a)
            {
                std::copy_n(l + static_cast<std::size_t>(symmetric_pair(a + o, o)) * aux,
                            static_cast<std::size_t>(a + 1) * aux,
                            result.vv[s].data() + static_cast<std::size_t>(symmetric_pair(a, 0)) * aux);
            }
            for (int i = 0; i < o; ++i)
            {
                for (int a = o; a < n; ++a, ++col)
                {
                    const double d = eps(a) - eps(i);
                    if (!(d > 0.))
                    {
                        throw std::invalid_argument("UBSE: nonpositive UHF gap");
                    }
                    scale(col) = std::sqrt(d);
                    std::copy_n(l + static_cast<std::size_t>(symmetric_pair(a, i)) * aux, aux,
                                result.ov.data() + static_cast<std::size_t>(col) * aux);
                }
            }
        }
    }
    const int aux = static_cast<int>(result.ov.shape(0));
    const auto [omega, fu] = transition_density(result.ov, scale);
    RealMatrix poles = RealMatrix::from_shape(std::array{m, n});
    RealMatrix weights = RealMatrix::from_shape(std::array{m, n});
    const int pairs = n * (n + 1) / 2;
    RealMatrix rho = RealMatrix::from_shape(std::array{m, pairs});
    for (int s = 0; s < 2; ++s)
    {
        const auto& eps = det.orbital_energies(s == 0 ? Spin::alpha : Spin::beta);
        gemm('T', 'N', m, pairs, aux, 1., fu.data(), aux, factors[s].data(), aux, 0., rho.data(), m);
        for (auto& x : rho.storage())
        {
            x *= x;
        }
        for (int q = 0; q < n; ++q)
        {
            for (int k = 0; k < m; ++k)
            {
                poles(k, q) = eps(q) + (q < occ[s] ? -omega(k) : omega(k));
            }
        }
        for (int p = 0; p < n; ++p)
        {
            for (int q = 0; q < n; ++q)
            {
                std::copy_n(rho.data() + static_cast<std::size_t>(symmetric_pair(p, q)) * m, m,
                            weights.data() + static_cast<std::size_t>(q) * m);
            }
            result.qp(s, p) = broadened_quasiparticle(eps(p), poles, weights);
        }
    }
    return result;
}
} // namespace ATV::cpu::scf::internal
