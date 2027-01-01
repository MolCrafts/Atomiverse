/// @file src/cpu/semiempirical/gfn2_bond_orders.cpp
/// @brief GFN2-xTB Wiberg bond orders from the converged orbitals.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include <algorithm>
#include <vector>

namespace ATV::cpu::semiempirical
{
std::vector<double> GFN2::last_bond_orders() const
{
    const auto atoms = last_charges().size();
    std::vector<double> orders(atoms * atoms);
    if (atoms == 0 || n_occ_ == 0)
        return orders;

    // Mayer extension of the Wiberg index in a nonorthogonal basis.
    // The SCC density is tiled for local integrals. Form the full Pσ S
    // as Cσ (S Cσ)ᵀ here so even distant orbital blocks contribute.
    const auto n = ao_atom_.size();
    const int dim = static_cast<int>(n);
    // A closed shell uses the actual occupations, so above 0 K the levels
    // past n_occ_ contribute too.
    const bool closed = spin_scale_ == 0. && n_occ_ == n_paired_;
    const int levels = closed ? static_cast<int>(n - std::ranges::count(occupations_, 0.)) : n_occ_;
    linalg::RealMatrix sc({n, static_cast<std::size_t>(levels)});
    linalg::RealMatrix ps({n, n});
    const auto accumulate = [&](const linalg::RealMatrix& c, int occupied, double weight) {
        using linalg::internal::gemm;
        gemm('N', 'N', dim, occupied, dim, 1., overlap_.data(), dim, c.data(), dim, 0., sc.data(), dim);
        for (int i = 0; closed && i < occupied; ++i)
        {
            for (int mu = 0; mu < dim; ++mu)
                sc(mu, i) *= occupations_[static_cast<std::size_t>(i)];
        }
        gemm('N', 'T', dim, dim, occupied, 1., c.data(), dim, sc.data(), dim, 0., ps.data(), dim);
        for (std::size_t mu = 0; mu < n; ++mu)
        {
            const auto a = static_cast<std::size_t>(ao_atom_[mu]);
            for (std::size_t nu = 0; nu < mu; ++nu)
            {
                const auto b = static_cast<std::size_t>(ao_atom_[nu]);
                if (a == b)
                    continue;
                const double term = weight * ps(mu, nu) * ps(nu, mu);
                orders[a * atoms + b] += term;
                orders[b * atoms + a] += term;
            }
        }
    };
    // 2 (Wα + Wβ) includes the spin density even for shared orbitals.
    if (closed)
    {
        accumulate(alpha_, levels, 1.); // occupations_ holds both spins
    }
    else
    {
        accumulate(alpha_, n_occ_, 2.);
        if (n_paired_)
            accumulate(spin_scale_ == 0. ? alpha_ : beta_, n_paired_, 2.);
    }
    return orders;
}
} // namespace ATV::cpu::semiempirical
