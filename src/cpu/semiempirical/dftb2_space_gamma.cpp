/// @file src/cpu/semiempirical/dftb2_space_gamma.cpp
/// @brief Real orbitals of a molecule or of a cell at Gamma.
#include "dftb2_workspace.h"
#include "dftb2_workspace_scf.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{
using internal::build_density;
using internal::trace_product;
using internal::weighted_density;
using internal::dftb2::apply_shift;
using internal::dftb2::ScfPotential;
using internal::dftb2::ScfTerms;

DFTB2::Workspace::GammaSpace::GammaSpace(Workspace& workspace, internal::dftb2::Occupancy occupancy, bool virtuals)
    : w_(workspace), occupancy_(occupancy), virtuals_(virtuals)
{
    if (std::max(occupancy.n_alpha, occupancy.n_beta) > w_.basis.orbitals())
        throw std::runtime_error("DFTB2: electron count exceeds basis size");
    // All spins and iterations share S.
    w_.eigen->factor(w_.S);
}

void DFTB2::Workspace::GammaSpace::solve(const ScfPotential& v, ScfTerms terms)
{
    apply_shift(w_.H0, w_.S, v.alpha, w_.H);
    for (const auto* term : terms)
        term->add_hamiltonian(w_.S, w_.H);
    if (!occupancy_.unrestricted)
    {
        paired_density();
        return;
    }
    apply_shift(w_.H0, w_.S, v.beta, w_.Hb);
    w_.spin_entropy = 0;
    active_[0] = spin_density(w_.H, w_.eps, w_.P, occupancy_.n_alpha, 0);
    active_[1] = spin_density(w_.Hb, w_.eps_beta, w_.Pb, occupancy_.n_beta, w_.basis.orbitals());
}

void DFTB2::Workspace::GammaSpace::paired_density()
{
    const int n = w_.basis.orbitals();
    const int occupied = occupancy_.n_alpha;
    if (w_.periodic_filling)
    {
        auto& levels = *w_.periodic_filling;
        w_.eigen->diagonalize(w_.H, w_.eps);
        levels.set_spectrum(0, {w_.eps.data(), w_.eps.size()});
        levels.fill(occupied);
        active_[0] = levels.active_columns(0);
        w_.eigen->backtransform(w_.H, active_[0]);
        levels.scale_columns(0, w_.H);
        build_density(w_.H, n, active_[0], 2., w_.P);
    }
    else if (w_.filling)
    {
        w_.eigen->diagonalize(w_.H, w_.eps);
        w_.filling->fill(w_.eps, units::kEvInHartree);
        active_[0] = w_.filling->active_columns();
        w_.eigen->backtransform(w_.H, active_[0]);
        w_.filling->density(w_.H, w_.P, false);
    }
    else
    {
        active_[0] = occupied;
        const int columns = virtuals_ ? n : occupied;
        w_.eigen->diagonalize(w_.H, w_.eps, [columns](const auto&) { return columns; });
        w_.eigen->backtransform(w_.H, columns);
        build_density(w_.H, n, occupied, 2., w_.P);
    }
}

/// Return the number of contributing columns. They keep the square root of
/// their occupation, so that the weighted density uses the same orbitals as P.
int DFTB2::Workspace::GammaSpace::spin_density(linalg::RealMatrix& h, linalg::RealVector& spectrum,
                                               linalg::RealMatrix& density, int count, int offset)
{
    const int n = w_.basis.orbitals();
    int active = count;
    if (w_.spin_occupations.empty())
    {
        w_.eigen->diagonalize(h, spectrum, [count](const auto&) { return count; });
    }
    else
    {
        const double width = w_.owner->electronic_temperature_ * units::kB_ev_per_k;
        auto occupations = std::span(w_.spin_occupations).subspan(offset, n);
        w_.eigen->diagonalize(h, spectrum, [&](const auto& energies) {
            w_.spin_entropy +=
                internal::Gfn1Filling::channel({energies.data(), energies.size()}, width, count, 1, occupations);
            active = n;
            while (active && occupations[active - 1] == 0)
                --active;
            return active;
        });
        for (int j = 0; j < active; ++j)
        {
            const double scale = std::sqrt(occupations[j]);
            for (int i = 0; i < n; ++i)
                h(i, j) *= scale;
        }
    }
    w_.eigen->backtransform(h, active);
    build_density(h, n, active, 1., density);
    return active;
}

void DFTB2::Workspace::GammaSpace::populations(std::vector<double>& alpha, std::vector<double>& beta)
{
    internal::ps_diagonal(w_.P, w_.S, w_.basis.orbitals(), alpha);
    if (occupancy_.unrestricted)
        internal::ps_diagonal(w_.Pb, w_.S, w_.basis.orbitals(), beta);
}

double DFTB2::Workspace::GammaSpace::core_energy() const
{
    return trace_product(w_.P, w_.H0) + (occupancy_.unrestricted ? trace_product(w_.Pb, w_.H0) : 0.);
}

double DFTB2::Workspace::GammaSpace::band_energy() const
{
    double sum = 0.;
    if (occupancy_.unrestricted)
    {
        const auto& f = w_.spin_occupations;
        for (int o = 0; o < active_[0]; ++o)
            sum += w_.eps(o) * (f.empty() ? 1. : f[o]);
        for (int o = 0; o < active_[1]; ++o)
            sum += w_.eps_beta(o) * (f.empty() ? 1. : f[w_.basis.orbitals() + o]);
        return sum;
    }
    if (w_.periodic_filling)
        return w_.periodic_filling->band_energy();
    for (int o = 0; o < active_[0]; ++o)
        sum += w_.eps(o) * (w_.filling ? w_.filling->occupations()[o] : 2.);
    return sum;
}

void DFTB2::Workspace::GammaSpace::prepare_gradient(const ScfPotential& v, ScfTerms terms)
{
    const int n = w_.basis.orbitals();
    // H0 and S have no reader left. They hold M and the second spin.
    auto& m = w_.H0;
    if (occupancy_.unrestricted)
    {
        auto& wb = w_.S;
        weighted_density(w_.H, w_.eps, n, active_[0], 1., m, w_.scaled);
        weighted_density(w_.Hb, w_.eps_beta, n, active_[1], 1., wb, w_.scaled);
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                m(i, j) = 0.5 * (w_.P(i, j) * (v.alpha[i] + v.alpha[j]) + w_.Pb(i, j) * (v.beta[i] + v.beta[j])) -
                          m(i, j) - wb(i, j);
                w_.P(i, j) += w_.Pb(i, j);
            }
        }
        return;
    }
    double unit = 1.;
    if (w_.filling)
    {
        w_.filling->density(w_.H, m, true);
        unit = units::kHartreeInEv;
    }
    else
    {
        weighted_density(w_.H, w_.eps, n, active_[0], 2., m, w_.scaled);
    }
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
            m(i, j) = 0.5 * w_.P(i, j) * (v.alpha[i] + v.alpha[j]) - unit * m(i, j);
    }
    for (const auto* term : terms)
        term->add_overlap_gradient(w_.P, m);
}

void DFTB2::Workspace::GammaSpace::project(const std::array<int, 3>& /*image*/, int ia, int ib, int na, int nb,
                                           Block& p, Block& m)
{
    for (int j = 0; j < nb; ++j)
    {
        for (int i = 0; i < na; ++i)
        {
            p[nb * i + j] = w_.P(ia + i, ib + j);
            m[nb * i + j] = w_.H0(ia + i, ib + j);
        }
    }
}

} // namespace ATV::cpu::semiempirical
