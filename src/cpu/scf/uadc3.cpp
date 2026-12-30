#include "atomiverse/cpu/scf/internal/uadc3.h"
#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_integrals.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/scf/uhf.h"
#include <limits>
#include <random>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf
{
namespace
{
using Vector = internal::NeutralADC3::Vector;
template <class Action>
void seed(internal::DavidsonBasis<Action>& basis, const internal::NeutralADC3& matrix, int n_states, int guesses)
{
    const auto& diagonal = matrix.diagonal();
    const int n = static_cast<int>(diagonal.size());
    // Ritz vectors of the full singles block resolve close groups much
    // earlier than orbital-gap guesses. Also seed low independent doubles.
    const auto modes = xt::linalg::eigh(matrix.singles_matrix());
    const auto& vectors = std::get<1>(modes);
    const int ns = matrix.singles();
    for (int j = 0; j < std::min(ns, guesses); ++j)
    {
        Vector x(n);
        for (int i = 0; i < ns; ++i)
        {
            x[i] = vectors(i, j);
        }
        basis.append(std::move(x));
    }
    std::vector<int> order(n - ns);
    std::iota(order.begin(), order.end(), ns);
    const int doubles = std::min(n - ns, n_states);
    std::partial_sort(order.begin(), order.begin() + doubles, order.end(),
                      [&](int i, int j) { return diagonal[i] < diagonal[j]; });
    for (int j = 0; j < doubles; ++j)
    {
        Vector x(n);
        x[order[j]] = 1.;
        basis.append(std::move(x));
    }
    // Low diagonal entries can all miss a symmetry sector. Mix independent
    // directions across both spins and doubles, including that sector even
    // when its first diagonal entry is high.
    std::mt19937 generator(42);
    std::uniform_real_distribution<double> sample(-1., 1.);
    for (int j = 0; j < n_states && basis.size() < n; ++j)
    {
        Vector x(n);
        std::ranges::generate(x, [&] { return sample(generator); });
        basis.append(std::move(x));
    }
}
ADC3Result davidson(const internal::NeutralADC3& matrix, int n_states)
{
    const auto& diagonal = matrix.diagonal();
    const int n = static_cast<int>(diagonal.size());
    if (n_states > n)
    {
        throw std::invalid_argument("ADC(3) root count exceeds the excitation dimension");
    }
    if (!std::ranges::all_of(diagonal, [](double v) { return std::isfinite(v); }))
    {
        throw std::runtime_error("Nonfinite ADC(3) diagonal");
    }
    auto action = [&](const Vector& x) { return matrix.apply(x); };
    internal::DavidsonBasis basis(action);
    const int limit = static_cast<int>(std::min<long long>(n, std::max(64LL, 12LL * n_states)));
    const int guesses = static_cast<int>(std::min<long long>(n, 2LL * n_states + 2));
    seed(basis, matrix, n_states, guesses);
    linalg::RealMatrix cache = xt::zeros<double>({limit, limit});
    constexpr double tolerance = 1e-9;
    for (int iteration = 0; iteration < 160; ++iteration)
    {
        const int m = basis.size();
        const auto [w, u] = xt::linalg::eigh(basis.project(cache));
        std::vector<Vector> corrections;
        std::vector<Vector> roots;
        for (int j = 0; j < n_states; ++j)
        {
            auto [x, r] = basis.combine(u, j);
            internal::subtract_scaled(r, w(j), x);
            const double norm = std::sqrt(decltype(basis)::dot(r, r));
            if (!std::isfinite(norm))
            {
                throw std::runtime_error("Nonfinite ADC(3) residual");
            }
            if (norm > tolerance)
            {
                internal::precondition(r, w(j), diagonal);
                corrections.push_back(std::move(r));
            }
            roots.push_back(std::move(x));
        }
        if (corrections.empty())
        {
            ADC3Result result;
            for (int j = 0; j < n_states; ++j)
            {
                auto& x = roots[j];
                const double length = std::sqrt(decltype(basis)::dot(x, x));
                for (auto& v : x)
                {
                    v /= length;
                }
                auto r = action(x);
                internal::subtract_scaled(r, w(j), x);
                const double norm = std::sqrt(decltype(basis)::dot(r, r));
                if (!(norm <= tolerance))
                {
                    throw std::runtime_error("ADC(3) full residual exceeds tolerance");
                }
                result.energy_ev.push_back(w(j) * units::kHartreeInEv);
                result.residual_norm_ha.push_back(norm);
            }
            return result;
        }
        if (m == n)
        {
            break;
        }
        if (m + corrections.size() > static_cast<std::size_t>(limit))
        {
            auto keep = std::move(roots);
            for (int j = n_states; j < std::min(m, guesses); ++j)
            {
                keep.push_back(basis.combine(u, j).first);
            }
            basis.clear();
            for (auto& x : keep)
            {
                basis.append(std::move(x));
            }
        }
        const int start = basis.size();
        for (auto& r : corrections)
        {
            basis.append(std::move(r));
        }
        if (basis.size() == start)
        {
            break;
        }
    }
    throw std::runtime_error("ADC(3) Davidson residual did not converge");
}
} // namespace

ADC3Result ADC<UHF>::solve(int n_states) const
{
    if (!mf_.has_result() || !mf_.converged())
    {
        throw std::runtime_error("ADC(3) requires a converged UHF reference. Call calc_energy(frame) first.");
    }
    if (n_states < 1)
    {
        throw std::invalid_argument("ADC(3) requires a positive root count");
    }
    const auto& det = mf_.determinant();
    const auto pack = mf_.integral_view_();
    using Spin = SlaterDeterminant::Spin;
    const auto& ca = det.coefficients(Spin::alpha);
    const auto& cb = det.coefficients(Spin::beta);
    const auto nm = ca.shape(1);
    if (ca.shape() != cb.shape() || nm == 0 || nm > ca.shape(0) ||
        ca.shape(0) > std::numeric_limits<int>::max() / ca.shape(0) / ca.shape(0))
    {
        throw std::invalid_argument("Invalid ADC(3) orbital dimensions");
    }
    const int na = det.n_electrons(Spin::alpha);
    const int nb = det.n_electrons(Spin::beta);
    Vector energies;
    for (bool occupied : {true, false})
    {
        for (auto spin : {Spin::alpha, Spin::beta})
        {
            const auto& eps = det.orbital_energies(spin);
            const auto& occ = det.occupations(spin);
            const int count = det.n_electrons(spin);
            if (eps.size() != nm || occ.size() != nm || count < 0 || count > static_cast<int>(nm))
            {
                throw std::invalid_argument("Invalid ADC(3) occupation dimensions");
            }
            for (int i = 0; i < static_cast<int>(nm); ++i)
            {
                if ((i < count) != occupied)
                {
                    continue;
                }
                if (occ(i) != (occupied ? 1. : 0.) || !std::isfinite(eps(i)))
                {
                    throw std::invalid_argument("ADC(3) requires integer occupied-first canonical orbitals");
                }
                energies.push_back(eps(i));
            }
        }
    }
    const internal::SpinOrbitalIntegrals eri(pack.ERI.size() ? pack.ERI : pack.eri_working(), ca, cb, na, nb);
    const internal::NeutralADC3 matrix(eri, energies, na + nb);
    return davidson(matrix, n_states);
}
} // namespace ATV::cpu::scf
