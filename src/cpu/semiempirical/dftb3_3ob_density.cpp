#include <algorithm>
#include <cmath>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"

namespace ATV::cpu::semiempirical::internal
{
void Dftb3Density::shift(const std::vector<double>& q)
{
    kernel.molecular_potential(q, v);
    for (int a = 0; a < n; ++a)
        std::fill(ao_shift.begin() + offset[a], ao_shift.begin() + offset[a + 1], 0.5 * v[a]);
    if (mesh)
        return;
    for (int j = 0; j < m; ++j)
    {
        for (int i = 0; i < m; ++i)
            h(i, j) = h0(i, j) + s(i, j) * (ao_shift[i] + ao_shift[j]);
    }
}

void Dftb3Density::diagonalize()
{
    if (mesh)
    {
        mesh->solve(ao_shift);
        return;
    }
    // Each shift rebuilds h. Reuse it for occupied and requested virtual orbitals.
    eigen->diagonalize(h, eps, [this](const auto&) { return orbital_count; });
    eigen->backtransform(h, orbital_count);
    build_density(h, m, occ, 2, p);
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
    double residual = 0;
    for (int a = 0; a < n; ++a)
    {
        next[a] = -el[a]->n_val;
        for (int i = offset[a]; i < offset[a + 1]; ++i)
            next[a] += diag[i];
        residual = std::max(residual, std::abs(next[a] - q[a]));
    }
    return residual;
}

Dftb3Density::Energy Dftb3Density::energy_ev(const std::vector<double>& q, double repulsion_ha) const
{
    const double second = kernel.second_order_energy(q) * units::kHartreeInEv;
    const double third = kernel.third_order_energy(q) * units::kHartreeInEv;
    const double band = mesh ? mesh->band_energy() : trace_product(p, h0);
    return {(band + repulsion_ha) * units::kHartreeInEv + second + third, second, third};
}
} // namespace ATV::cpu::semiempirical::internal
