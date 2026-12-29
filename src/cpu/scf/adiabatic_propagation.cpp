#include "atomiverse/cpu/scf/adiabatic_propagation.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/internal/tda_nac.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ATV::cpu::scf
{
namespace
{
using linalg::CplxMatrix;
using Complex = std::complex<double>;

void validate_path(std::span<const Frame> frames, std::span<const double> times)
{
    if (frames.empty() || frames.size() != times.size())
    {
        throw std::invalid_argument("Supply one time per Frame on a nonempty path");
    }
    const auto& first = frames.front();
    for (size_t k = 0; k < frames.size(); ++k)
    {
        if (!std::isfinite(times[k]) || (k && (!(times[k] > times[k - 1]) || !std::isfinite(times[k] - times[k - 1]))))
        {
            throw std::invalid_argument("Supply finite increasing times in fs");
        }
        const auto& f = frames[k];
        if (f.nlocal() <= 0 || f.nlocal() != first.nlocal() || !f.has("atoms", "atomic_number"))
        {
            throw std::invalid_argument("Supply the same atoms with atomic_number in each Frame");
        }
        const auto z = f.span(kAtom_atomic_number);
        const auto tags = f.span(kAtom_tag);
        const auto first_z = first.span(kAtom_atomic_number);
        const auto first_tags = first.span(kAtom_tag);
        for (int a = 0; a < f.nlocal(); ++a)
        {
            if (z[a] <= 0 || z[a] != first_z[a] || tags[a] != first_tags[a])
            {
                throw std::invalid_argument("Keep the same atom identities and order throughout the path");
            }
        }
        for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        {
            if (!f.has(key.block, key.key) || f.block(key.block).unset(key.key) ||
                !std::ranges::all_of(std::span(f.span(key).data(), f.nlocal()),
                                     [](double x) { return std::isfinite(x); }))
            {
                throw std::invalid_argument("Supply finite x,y,z and vx,vy,vz for every atom");
            }
        }
    }
}

void validate_model(const RealMatrix& q, size_t n)
{
    if (q.shape()[1] != n || q.shape()[0] < n)
    {
        throw std::invalid_argument("Supply one state column per amplitude");
    }
    const RealMatrix gram = xt::linalg::dot(xt::transpose(q), q);
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j < n; ++j)
        {
            if (!(std::abs(gram(i, j) - (i == j ? 1. : 0.)) <= 1e-10))
            {
                throw std::invalid_argument("Supply finite orthonormal state columns");
            }
        }
    }
}

// Tully, JCP 93, 1061 (1990). For K=E/ℏ-iτ, exp(-i dt (K0+K1)/2)
// has O(dt³) local error. The Hermitian solve costs O(n³), then two
// O(n²) contractions apply the phases without forming the propagator.
void advance(const CplxMatrix& left, const CplxMatrix& right, double dt, CplxMatrix& c, size_t k)
{
    const size_t n = left.shape()[0];
    CplxMatrix vectors;
    std::vector<double> frequencies;
    linalg::eigh_hermitian(0.5 * left + 0.5 * right, frequencies, vectors);
    std::vector<Complex> modes(n);
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j < n; ++j)
        {
            modes[j] += std::conj(vectors(i, j)) * c(k - 1, i);
        }
    }
    for (size_t j = 0; j < n; ++j)
    {
        const double angle = -dt * frequencies[j];
        if (!std::isfinite(angle))
        {
            throw std::invalid_argument("Nonfinite phase increment");
        }
        modes[j] *= std::polar(1., angle);
    }
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j < n; ++j)
        {
            c(k, i) += vectors(i, j) * modes[j];
        }
    }
}
} // namespace

AdiabaticPropagation::AdiabaticPropagation(std::vector<Complex> initial_amplitudes)
    : initial_(std::move(initial_amplitudes))
{
    double norm = 0;
    for (auto z : initial_)
    {
        norm += std::norm(z);
    }
    if (!(std::abs(norm - 1.) <= 1e-10) || initial_.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("Supply a normalized vector of finite initial amplitudes");
    }
}

RealMatrix AdiabaticPropagation::velocity_coupling(const TDA<RHF>& solver, const internal::CisSnapshot& center,
                                                   const Frame& geometry, Frame& work) const
{
    const size_t n = initial_.size();
    const int highest = static_cast<int>(n) - 1;
    RealMatrix tau = xt::zeros<double>({n, n});
    constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
    constexpr std::array velocities{kAtom_vx, kAtom_vy, kAtom_vz};
    double speed = 0;
    for (auto key : velocities)
    {
        const auto column = geometry.span(key);
        for (int a = 0; a < geometry.nlocal(); ++a)
        {
            speed = std::max(speed, std::abs(static_cast<double>(column[a])));
        }
    }
    if (speed == 0)
    {
        return tau;
    }
    // Contract along v before differencing. Both displaced bases
    // match the same center, so all n(n-1)/2 pairs share two solves.
    for (double sign : {1., -1.})
    {
        for (size_t d = 0; d < 3; ++d)
        {
            const auto x = geometry.span(positions[d]);
            const auto v = geometry.span(velocities[d]);
            auto displaced = work.span(positions[d]);
            for (int a = 0; a < geometry.nlocal(); ++a)
            {
                displaced[a] = x[a] + sign * internal::nac_step * (v[a] / speed);
            }
        }
        const auto o = TDA<RHF>::overlap(center, solver.snapshot(work, highest, &center));
        const auto roots = internal::match_roots(o, n);
        for (size_t i = 0; i < n; ++i)
        {
            for (size_t j = 0; j < i; ++j)
            {
                const double diff = roots[j].sign * o(i, roots[j].column) - roots[i].sign * o(j, roots[i].column);
                tau(i, j) += sign * diff * speed / (4 * internal::nac_step);
                tau(j, i) = -tau(i, j);
            }
        }
    }
    return tau;
}

linalg::CplxMatrix AdiabaticPropagation::run(std::span<const Frame> frames, std::span<const double> times_fs,
                                             const Evaluator& evaluator) const
{
    validate_path(frames, times_fs);
    const size_t n = initial_.size();
    constexpr double hbar = units::planck_si / (2 * units::pi * units::elementary_charge_si * 1e-15);
    CplxMatrix c = xt::zeros<Complex>({frames.size(), n});
    std::ranges::copy(initial_, c.data());
    CplxMatrix previous = xt::empty<Complex>({n, n});
    CplxMatrix current = xt::empty<Complex>({n, n});
    RealMatrix basis;
    std::optional<internal::CisSnapshot> last;
    std::vector<internal::RootMatch> gauge;
    gauge.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
        gauge.push_back({i, 1.});
    }

    for (size_t k = 0; k < frames.size(); ++k)
    {
        std::vector<double> energy;
        RealMatrix tau;
        RealMatrix cross;
        if (const auto* model = std::get_if<Model>(&evaluator))
        {
            RealMatrix q;
            std::tie(energy, tau, q) = (*model)(frames[k]);
            validate_model(q, n);
            if (k)
            {
                if (basis.shape() != q.shape())
                {
                    throw std::invalid_argument("The fixed state basis changed size");
                }
                cross = xt::linalg::dot(xt::transpose(basis), q);
            }
            basis = std::move(q);
        }
        else
        {
            const auto& solver = std::get<0>(evaluator).get();
            // Explicit conversion includes the nuclear clock even for Å and eV.
            const auto geometry = units::convert(frames[k], "electronic");
            Frame work(geometry);
            const int highest = static_cast<int>(n) - 1;
            auto center = solver.snapshot(work, highest);
            if (last)
            {
                cross = TDA<RHF>::overlap(*last, center);
            }
            last.reset();
            energy.reserve(n);
            for (size_t i = 0; i < n; ++i)
            {
                energy.push_back(center.omega(i) * units::kHartreeInEv);
            }
            tau = velocity_coupling(solver, center, geometry, work);
            last = std::move(center);
        }
        if (energy.size() != n || tau.shape()[0] != n || tau.shape()[1] != n)
        {
            throw std::invalid_argument("Expected n energies and an n by n velocity coupling");
        }
        // Store the aligned basis implicitly as raw columns times a signed
        // permutation. Compose with the previous gauge before interpolation.
        if (k)
        {
            const auto matches = internal::match_roots(cross, n);
            for (auto& root : gauge)
            {
                const auto next = matches[root.column];
                if (next.column >= n)
                {
                    throw std::runtime_error("TDA NAC: active singlet set changed");
                }
                root = {next.column, root.sign * next.sign};
            }
        }
        for (size_t i = 0; i < n; ++i)
        {
            const auto [a, si] = gauge[i];
            if (!std::isfinite(energy[a] / hbar))
            {
                throw std::invalid_argument("Supply finite electronic energies in eV");
            }
            for (size_t j = 0; j <= i; ++j)
            {
                const auto [b, sj] = gauge[j];
                if (!(std::abs(tau(a, b) + tau(b, a)) <= 1e-12))
                {
                    throw std::invalid_argument("Supply a finite skew-symmetric velocity coupling in inverse fs");
                }
                current(i, j) = i == j ? Complex(energy[a] / hbar, 0.) : Complex(0., -si * sj * tau(a, b));
                current(j, i) = std::conj(current(i, j));
            }
        }
        if (k)
        {
            advance(previous, current, times_fs[k] - times_fs[k - 1], c, k);
        }
        std::swap(previous, current);
    }
    return c;
}
} // namespace ATV::cpu::scf
