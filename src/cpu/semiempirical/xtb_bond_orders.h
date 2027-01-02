/// @file src/cpu/semiempirical/xtb_bond_orders.h
/// @brief Wiberg indices in a nonorthogonal atomic orbital basis.
#pragma once

#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "xtb_system.h"

#include <span>

namespace ATV::cpu::semiempirical::internal
{
// Reduce the full matrix (PS) .* (PS)^T by atom, including entries
// beyond the support of S. Contributions from distinct densities add.
template <class Element>
void accumulate_wiberg(const linalg::RealMatrix& ps, const ShellSystem<Element>& sys, std::span<double> orders)
{
    const std::size_t atoms = sys.n_at;
    const auto first_ao = [&](int a) { return a == sys.n_at ? sys.n_ao : sys.sh[sys.atom_sh0[a]].ao0; };
    for (int a = 0; a < sys.n_at; ++a)
    {
        for (int b : sys.rows.lower(a))
        {
            double order = 0.;
            for (int mu = first_ao(a); mu < first_ao(a + 1); ++mu)
            {
                for (int nu = first_ao(b); nu < first_ao(b + 1); ++nu)
                    order += ps(mu, nu) * ps(nu, mu);
            }
            orders[a * atoms + b] += order;
            orders[b * atoms + a] += order;
        }
    }
}

inline void spin_density(const Gfn1Filling& filling, const linalg::RealMatrix& orbitals, linalg::RealMatrix& scratch,
                         linalg::RealMatrix& result)
{
    const int n = static_cast<int>(orbitals.shape()[0]);
    // P = P_alpha + P_beta. Adding the spin-density contraction
    // gives twice the sum of the two separate spin contractions.
    const int active = filling.active_columns();
    for (int j = 0; j < active; ++j)
    {
        const double spin = filling.spin_occupation(j);
        for (int i = 0; i < n; ++i)
            scratch(i, j) = spin * orbitals(i, j);
    }
    linalg::internal::gemm('N', 'T', n, n, active, 1., scratch.data(), n, orbitals.data(), n, 0., result.data(), n);
}
} // namespace ATV::cpu::semiempirical::internal
