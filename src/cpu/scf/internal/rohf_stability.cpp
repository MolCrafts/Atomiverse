#include "atomiverse/cpu/scf/internal/rohf_stability.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/stability.h"

namespace ATV::cpu::scf::internal
{
ROHFStabilityResponse::ROHFStabilityResponse(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core,
                                             const ExactJK& jk)
    : jk_(jk)
{
    using Spin = SlaterDeterminant::Spin;
    using xt::linalg::dot;
    const auto& c = det.coefficients(Spin::alpha);
    const auto& beta = det.coefficients(Spin::beta);
    const auto finite = [](double x) { return std::isfinite(x); };
    if (det.generalized() || c.shape() != beta.shape() || !std::ranges::equal(c, beta) ||
        !std::ranges::all_of(c, finite))
        throw std::invalid_argument("ROHF stability requires finite shared spatial orbitals");
    if (core.shape()[0] != c.shape()[0] || core.shape()[1] != c.shape()[0] || !std::ranges::all_of(core, finite))
        throw std::invalid_argument("ROHF stability requires a finite core Hamiltonian in the AO basis");

    const auto& up = det.occupations(Spin::alpha);
    const auto& down = det.occupations(Spin::beta);
    const auto n = up.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        if ((up(i) != 0 && up(i) != 1) || (down(i) != 0 && down(i) != 1) || down(i) > up(i))
            throw std::invalid_argument("ROHF stability requires nested integer occupations");
    }
    // A closed-to-virtual rotation has one amplitude and contributes to both spins.
    for (std::size_t a = 0; a < n; ++a)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            if (up(a) < up(i) || down(a) < down(i))
                pairs_.emplace_back(a, i);
        }
    }
    if (pairs_.empty())
        throw std::invalid_argument("ROHF stability requires a nonempty rotation space");

    gradient_ = xt::zeros<double>({n, n});
    gaps_ = xt::zeros<double>({pairs_.size()});
    const auto potentials = spin_potentials(jk, {det.density(Spin::alpha), det.density(Spin::beta)});
    for (std::size_t s = 0; s < spins_.size(); ++s)
    {
        auto& spin = spins_[s];
        const auto& f = s == 0 ? up : down;
        std::vector<std::size_t> occ;
        std::vector<std::size_t> virt;
        for (std::size_t i = 0; i < n; ++i)
            (f(i) == 1 ? occ : virt).push_back(i);
        spin.occupied = xt::view(c, xt::all(), xt::keep(occ));
        spin.virtuals = xt::view(c, xt::all(), xt::keep(virt));
        const RealMatrix ao = core + potentials[s];
        spin.fock = dot(xt::transpose(c), RealMatrix(dot(ao, c)));
        if (!std::ranges::all_of(spin.fock, finite))
            throw std::invalid_argument("ROHF stability requires finite spin Focks");
        for (std::size_t k = 0; k < pairs_.size(); ++k)
        {
            const auto [a, i] = pairs_[k];
            if (f(a) < f(i))
            {
                spin.indices.push_back(k);
                gradient_(a, i) += spin.fock(a, i);
                gradient_(i, a) -= spin.fock(a, i);
                gaps_(k) += 2 * (spin.fock(a, a) - spin.fock(i, i));
            }
        }
    }
}

// Seeger & Pople, J. Chem. Phys. 66, 3045 (1977). Differentiate C exp(t kappa).
// Each product takes one J/K traversal plus cubic transforms and quadratic storage.
RealVector ROHFStabilityResponse::apply(const RealVector& trial) const
{
    using xt::linalg::dot;
    if (trial.size() != pairs_.size() || !std::ranges::all_of(trial, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("ROHF stability requires one finite amplitude per rotation");
    RealMatrix kappa = xt::zeros<double>(gradient_.shape());
    for (std::size_t k = 0; k < pairs_.size(); ++k)
    {
        const auto [a, i] = pairs_[k];
        kappa(a, i) = trial(k);
        kappa(i, a) = -trial(k);
    }
    std::array<RealMatrix, 2> density;
    for (std::size_t s = 0; s < spins_.size(); ++s)
    {
        const auto& spin = spins_[s];
        const auto& o = spin.occupied;
        const auto& v = spin.virtuals;
        if (spin.indices.empty())
        {
            density[s] = xt::zeros<double>({o.shape()[0], o.shape()[0]});
            continue;
        }
        xt::xtensor<double, 2> x = xt::empty<double>({v.shape()[1], o.shape()[1]});
        std::ranges::transform(spin.indices, x.begin(), [&](std::size_t k) { return trial(k); });
        const RealMatrix d = dot(RealMatrix(dot(v, x)), xt::transpose(o));
        density[s] = d + xt::transpose(d);
    }
    const auto w = spin_potentials(jk_, density);
    // Transport the half-gradient G to exponential coordinates. Multiplication
    // by two for the energy curvature leaves [kappa,G] with unit coefficient.
    const RealMatrix transport = dot(kappa, gradient_);
    RealVector result = xt::empty<double>({pairs_.size()});
    for (std::size_t k = 0; k < pairs_.size(); ++k)
    {
        const auto [a, i] = pairs_[k];
        result(k) = transport(a, i) - transport(i, a);
    }
    for (std::size_t s = 0; s < spins_.size(); ++s)
    {
        const auto& spin = spins_[s];
        if (spin.indices.empty())
            continue;
        // [F,kappa] = F kappa + (F kappa)^T includes rotations internal to
        // the occupied or virtual subspace of just one spin.
        const RealMatrix fk = dot(spin.fock, kappa);
        const xt::xtensor<double, 2> vo = dot(xt::transpose(spin.virtuals), RealMatrix(dot(w[s], spin.occupied)));
        std::size_t j = 0;
        for (const auto k : spin.indices)
        {
            const auto [a, i] = pairs_[k];
            result(k) += 2 * (fk(a, i) + fk(i, a) + vo.data()[j++]);
        }
    }
    return result;
}

double ROHFStabilityResponse::lowest() const
{
    return StabilityAnalysis::lowest_root(gaps_, [&](const RealVector& x) { return apply(x); }, 1e-7).value;
}
} // namespace ATV::cpu::scf::internal
