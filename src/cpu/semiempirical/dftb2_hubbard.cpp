/// @file src/cpu/semiempirical/dftb2_hubbard.cpp
/// @brief Rotationally averaged +U correction of DFTB2.
#include "dftb2_workspace.h"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{
using internal::dftb2::element_row;
using internal::dftb2::EnergyTerms;

/// Dudarev correction ½ Σ_A U n (1 − n / N_orb), with n shared equally by the
/// orbitals of the atom [eV]. `dq` is the population minus the valence electrons.
double DFTB2::Workspace::hubbard_energy(const Frame& f, const std::vector<double>& dq) const
{
    const int n_at = f.nlocal();
    const int* type = f.span(kAtom_atomic_number).data();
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

void DFTB2::Workspace::hubbard_forces(const Frame& f, const std::vector<double>& spin_w_ev, Runtime* host)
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
    const auto source_x = f.span(kAtom_x);
    probe_positions[0].assign(source_x.data(), source_x.data() + n_at);
    StorageReal* x = probe_positions[0].data();
    const auto source_y = f.span(kAtom_y);
    probe_positions[1].assign(source_y.data(), source_y.data() + n_at);
    StorageReal* y = probe_positions[1].data();
    const auto source_z = f.span(kAtom_z);
    probe_positions[2].assign(source_z.data(), source_z.data() + n_at);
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
                              res, it, probe_terms, host, &probe_positions);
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
