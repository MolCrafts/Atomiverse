/// @file src/cpu/semiempirical/gfn2_bond_orders.cpp
/// @brief GFN2-xTB Wiberg bond orders from the converged orbitals.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "gfn2_common.h"
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical
{
using internal::gfn2::active_columns;

std::vector<double> GFN2::last_bond_orders() const
{
    const auto atoms = last_charges().size();
    std::vector<double> orders(atoms * atoms);
    if (atoms == 0 || n_occ_ == 0)
        return orders;

    // Mayer extension of the Wiberg index in a nonorthogonal basis.
    // The SCC density is tiled for local integrals. Form the full Pσ S
    // as Cσ diag(fσ) (S Cσ)ᵀ here so even distant orbital blocks contribute.
    const auto n = ao_atom_.size();
    const int dim = static_cast<int>(n);
    // Thermal populations can extend past n_occ_ in either channel.
    const bool closed = spin_scale_ == 0. && n_occ_ == n_paired_;
    linalg::RealMatrix sc({n, static_cast<std::size_t>(active_columns(occupations_))});
    linalg::RealMatrix ps({n, n});
    const auto accumulate = [&](const linalg::RealMatrix& c, std::span<const double> f, double weight) {
        using linalg::internal::gemm;
        const int occupied = active_columns(f);
        gemm('N', 'N', dim, occupied, dim, 1., overlap_.data(), dim, c.data(), dim, 0., sc.data(), dim);
        for (int j = 0; j < occupied; ++j)
        {
            const double occupation = f[static_cast<std::size_t>(j)];
            if (occupation != 1.)
            {
                for (int i = 0; i < dim; ++i)
                    sc(i, j) *= occupation;
            }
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
        accumulate(alpha_, occupations_, 1.); // occupations_ holds both spins
    }
    else
    {
        accumulate(alpha_, alpha_occupations_, 2.);
        if (n_paired_)
            accumulate(spin_scale_ == 0. ? alpha_ : beta_, beta_occupations_, 2.);
    }
    return orders;
}
} // namespace ATV::cpu::semiempirical
