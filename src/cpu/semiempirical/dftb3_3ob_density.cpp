#include "dftb2_hamiltonian.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"

namespace ATV::cpu::semiempirical::internal
{
void Dftb3Density::initialize(std::vector<double>& q, int charge) const
{
    std::fill_n(q.begin(), n, -static_cast<double>(charge) / n);
    if (spin)
    {
        std::fill(q.begin() + n, q.end(), 0.);
        for (int a = 0; a < n; ++a)
            q[n + spin->layout.offset[a + 1] - 1] = static_cast<double>(unpaired) / n;
    }
}

// Split the joint SCC iterate at the atom count. The charge kernel only
// sees electron excess, while W acts on the remaining magnetic populations.
void Dftb3Density::update_spin(Spin& channel, const std::vector<double>& populations)
{
    auto& layout = channel.layout;
    auto& charge = channel.charge;
    auto& magnetic = channel.magnetic;
    std::copy_n(populations.begin(), charge.size(), charge.begin());
    layout.contract(std::span(populations).subspan(charge.size()));
    for (std::size_t i = 0; i < magnetic.size(); ++i)
        magnetic[i] = layout.shift[layout.ao_shell[i]] * units::kEvInHartree;
}

void Dftb3Density::apply_dispersion(const LaunchContext& ctx, bool gradients)
{
    if (!dispersion)
        throw std::logic_error("DFTB3: set dispersion before building the evaluator");
    correction = &dispersion->evaluate(ctx, species, gradients);
}

void Dftb3Density::shift(const std::vector<double>& q)
{
    if (spin)
        update_spin(*spin, q);
    kernel.molecular_potential(spin ? spin->charge : q, v);
    for (int a = 0; a < n; ++a)
        std::fill(ao_shift.begin() + offset[a], ao_shift.begin() + offset[a + 1], mesh ? 0.5 * v[a] : v[a]);
    if (mesh)
        return;
    if (spin)
    {
        for (int i = 0; i < m; ++i)
        {
            spin->diag[i] = ao_shift[i] - spin->magnetic[i];
            ao_shift[i] += spin->magnetic[i];
        }
        dftb2::apply_shift(h0, s, spin->diag, spin->h);
    }
    dftb2::apply_shift(h0, s, ao_shift, h);
}

void Dftb3Density::diagonalize()
{
    if (mesh)
    {
        mesh->solve(ao_shift, thermal ? &*thermal : nullptr);
        return;
    }
    // Each shift rebuilds the Hamiltonian. Transform only contributing
    // orbitals and any virtual columns requested by the response calculation.
    auto solve = [this](auto& orbitals, auto& levels, auto& density, Gfn1Filling& channel, int columns) {
        eigen->diagonalize(orbitals, levels, [&](const auto& spectrum) {
            channel.fill(spectrum, 1., 1e-12);
            columns = std::max(columns, channel.active_columns());
            return columns;
        });
        eigen->backtransform(orbitals, columns);
        channel.density(orbitals, density, false);
    };
    if (!filling)
        throw std::logic_error("DFTB3: prepare orbital filling before diagonalization");
    solve(h, eps, p, *filling, requested_columns);
    if (spin)
        solve(spin->h, spin->eps, spin->p, spin->filling, 0);
}

std::optional<double> Dftb3Density::copy_orbital_energies(std::vector<double>& levels) const
{
    levels.resize(lattice || spin ? 0 : eps.size());
    for (std::size_t i = 0; i < levels.size(); ++i)
        levels[i] = frame_energy(eps(i) * units::kHartreeInEv);

    // The number of electron pairs fixes the frontier even when all levels have Fermi tails.
    const auto lumo = static_cast<std::size_t>(occ);
    if (lumo == 0 || lumo >= levels.size())
        return std::nullopt;
    return levels[lumo] - levels[lumo - 1];
}

double Dftb3Density::populations(const std::vector<double>& q, std::vector<double>& next)
{
    if (mesh)
    {
        mesh->populations(diag);
    }
    else
    {
        ps_diagonal(p, s, m, diag);
    }
    if (spin)
    {
        ps_diagonal(spin->p, s, m, spin->diag);
        std::fill(next.begin() + n, next.end(), 0.);
    }
    for (int a = 0; a < n; ++a)
    {
        next[a] = -el[a]->n_val;
        for (int i = offset[a]; i < offset[a + 1]; ++i)
        {
            const double beta = spin ? spin->diag[i] : 0.;
            next[a] += diag[i] + beta;
            if (spin)
                next[n + spin->layout.ao_shell[i]] += diag[i] - beta;
        }
    }
    double residual = 0;
    for (std::size_t i = 0; i < q.size(); ++i)
        residual = std::max(residual, std::abs(next[i] - q[i]));
    return residual;
}

// E_spin = m^T W m / 2 in eV. Retain Wm in Hartree for the Pulay term.
double Dftb3Density::spin_energy(const std::vector<double>& q, std::vector<double>& moments)
{
    moments.assign(n, 0.);
    if (!spin)
        return 0.;
    update_spin(*spin, q);
    const auto& layout = spin->layout;
    const auto first = q.begin() + n;
    for (int a = 0; a < n; ++a)
        moments[a] = std::accumulate(first + layout.offset[a], first + layout.offset[a + 1], 0.);
    return 0.5 * std::inner_product(first, q.end(), layout.shift.begin(), 0.);
}

Dftb3Density::Energy Dftb3Density::energy_ev(const std::vector<double>& q, double repulsion_ha) const
{
    const double second = kernel.second_order_energy(q) * units::kHartreeInEv;
    const double third = kernel.third_order_energy(q) * units::kHartreeInEv;
    double band = mesh ? mesh->band_energy() : trace_product(p, h0);
    if (spin)
        band += trace_product(spin->p, h0);
    const double d3 = correction ? correction->energy * units::kHartreeInEv : 0.;
    const double internal = (band + repulsion_ha) * units::kHartreeInEv + second + third + d3;
    if (thermal)
        return {internal - thermal->width() * thermal->entropy(), second, third, internal, thermal->entropy()};
    const double ts = (filling ? filling->ts_eh() : 0.) + (spin ? spin->filling.ts_eh() : 0.);
    const double entropy = (filling ? filling->entropy() : 0.) + (spin ? spin->filling.entropy() : 0.);
    return {internal - ts * units::kHartreeInEv, second, third, internal, entropy};
}
} // namespace ATV::cpu::semiempirical::internal
