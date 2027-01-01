/// @file src/cpu/semiempirical/dftb2_hubbard.cpp
/// @brief Rotationally averaged +U correction of DFTB2.
#include "dftb2_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::semiempirical
{
using internal::dftb2::element_row;
using internal::dftb2::EnergyTerms;

/// Dudarev correction ½ Σ_A U n (1 − n / N_orb), with n shared equally by the
/// orbitals of the atom [eV]. `dq` is the population minus the valence electrons.
/// For a Bloch mesh, dq already contains the weighted populations of all k
/// points. Apply the nonlinear correction only after that sum.
double DFTB2::Workspace::hubbard_energy(const Frame& f, const std::vector<double>& dq) const
{
    const int n_at = f.nlocal();
    const auto& type = spin_species;
    double eu = 0;
    if (static_cast<int>(dq.size()) != n_at)
        throw std::runtime_error("DFTB2+U: Mulliken Δq size mismatch");
    for (int a = 0; a < n_at; ++a)
    {
        const int Z = type[a];
        if (Z < 1 || Z >= static_cast<int>(owner->u_eff_.size()))
            throw std::runtime_error("DFTB2+U: atomic number out of range");
        const double U = owner->u_eff_[static_cast<std::size_t>(Z)];
        if (U == 0.0)
            continue;
        const auto& el = element_row(Z);
        const double n = static_cast<double>(el.n_val) + dq[static_cast<std::size_t>(a)];
        const double Norb = 2.0 * static_cast<double>(el.n_ao);
        if (Norb < 1.0)
            throw std::runtime_error("DFTB2+U: atom has no AOs");
        eu += 0.5 * U * n * (1.0 - n / Norb);
    }
    return eu;
}

// Potential conjugate to the gross population, v_A = dE_U/dn_A.
// Limit the largest perturbation to 1 meV even for large input U.
double DFTB2::Workspace::hubbard_field(const Frame& f, const std::vector<double>& dq)
{
    const auto& species = spin_species;
    double largest = 0.;
    for (int a = 0; a < f.nlocal(); ++a)
    {
        const auto& el = element_row(species[a]);
        const double n = el.n_val + dq[a];
        dV[a] = 0.5 * owner->u_eff_[species[a]] * (1. - n / el.n_ao);
        largest = std::max(largest, std::abs(dV[a]));
    }
    const double step = 1e-3 / std::max(1., largest);
    for (double& value : dV)
        value *= step;
    return step;
}

void DFTB2::Workspace::hubbard_forces(const Frame& f, const std::vector<double>& spin_w_ev, Runtime* host,
                                      const PairList* neighbors)
{
    const int n_at = f.nlocal();
    // Central FD of E_tot = E_SCC + E_U (full re-SCC at each displaced
    // geometry). h = 1e-4 Å matches other DFTB force gates.
    //
    // Displace private coordinate buffers. A failed probe cannot
    // leave the caller's geometry or physical outputs modified.
    constexpr double h = 1e-4;
    AccReal* fx = force[0].data();
    AccReal* fy = force[1].data();
    AccReal* fz = force[2].data();
    copy_positions(f);
    StorageReal* x = probe_positions[0].data();
    StorageReal* y = probe_positions[1].data();
    StorageReal* z = probe_positions[2].data();
    for (int a = 0; a < n_at; ++a)
    {
        fx[a] = fy[a] = fz[a] = 0;
    }
    auto e_total_at = [&] {
        std::vector<double> dq;
        std::vector<double> spin;
        std::array<double, 6> st{};
        double res = 0;
        int it = 0;
        EnergyTerms probe_terms;
        double e = launch_mio(f, owner->tol(), owner->max_iter(), owner->mix_beta(), false, false, owner->charge_,
                              owner->multiplicity_, owner->k_points_, owner->boundary_ == DftbBoundary::lattice,
                              owner->ewald_cutoff_, owner->ewald_accuracy_, nullptr, nullptr, spin_w_ev, dq, spin, st,
                              res, it, probe_terms, host, &probe_positions, neighbors);
        e += hubbard_energy(f, dq);
        return e;
    };
    for (int a = 0; a < n_at; ++a)
    {
        StorageReal* coords[3] = {x, y, z};
        AccReal* forces[3] = {fx, fy, fz};
        for (int k = 0; k < 3; ++k)
        {
            const StorageReal x0 = coords[k][a];
            coords[k][a] = static_cast<StorageReal>(static_cast<double>(x0) + h);
            const double ep = e_total_at();
            coords[k][a] = static_cast<StorageReal>(static_cast<double>(x0) - h);
            const double em = e_total_at();
            coords[k][a] = x0;
            forces[k][a] = static_cast<AccReal>(-(ep - em) / (2.0 * h));
        }
    }
}

} // namespace ATV::cpu::semiempirical
