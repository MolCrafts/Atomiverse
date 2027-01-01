/// @file src/cpu/semiempirical/dftb2_3ob.cpp
/// @brief Launch, force densities and stress for DFTB2 on 3ob or imported molecular grids.
#include "dftb2_forces.h"
#include "dftb2_workspace.h"

#include <array>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu::semiempirical
{
using internal::analytic_forces_3ob;
using internal::dftb2::EnergyTerms;

void DFTB2::Workspace::open_shell_force_densities_3ob(internal::ForceScratch3ob& scratch)
{
    const int n_ao = offsets_3ob.back();
    // Fold the spin part of dH/dS into the Pulay matrix. The shared
    // pair contraction then needs just P_total and the charge shift.
    auto& W = scratch.W;
    const int n_beta = pairs - (owner->multiplicity_ - 1);
    internal::weighted_density(Hb, eps_beta, n_ao, n_beta, 1., H0, scratch.scaled);
    internal::weighted_density(H, eps, n_ao, pairs, 1., W, scratch.scaled);
    for (int j = 0; j < n_ao; ++j)
    {
        for (int i = 0; i < n_ao; ++i)
        {
            W(i, j) += H0(i, j) - 0.5 * (shift_a[i] + shift_a[j]) * (P(i, j) - Pb(i, j));
            P(i, j) += Pb(i, j);
        }
    }
}

double DFTB2::Workspace::launch_3ob(const cpu::Frame& f, double tol, int max_iter, double mix_beta, bool with_forces,
                                    bool with_stress, std::vector<double>& out_dq, std::array<double, 6>& out_stress,
                                    double& out_residual, int& out_iterations, EnergyTerms& out_terms, Runtime* host,
                                    const internal::DftbImages* images, const double* guess, const PairList* molecule)
{
    const int n_at = f.nlocal();
    AccReal* fx = force[0].data();
    AccReal* fy = force[1].data();
    AccReal* fz = force[2].data();
    out_stress.fill(0.0);

    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const auto& Z = spin_species;
    auto& [xb, yb, zb] = coordinates_3ob;
    const std::array xyz{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    // Periodic bonds are already in Bohr, while the screened kernel needs Å.
    const double scale = images ? 1. : units::kAngstromInBohr;
    for (int k = 0; k < 3; ++k)
    {
        for (int a = 0; a < n_at; ++a)
            coordinates_3ob[k][a] = xyz[k][a] * scale;
    }
    const int n_ao = ao0.back();
    if (owner->molecular_scc_rows() && (!molecule || molecule->inum != n_at))
        throw std::runtime_error("DFTB2: register a full NeighborList covering the entire molecule");
    auto res = scc_3ob(pairs, tol, max_iter, mix_beta, host, images, guess, molecule);
    const double energy = res.energy_ha * units::kHartreeInEv;
    out_terms = {res.e_band_ha * units::kHartreeInEv, res.e_scc_ha * units::kHartreeInEv,
                 res.e_rep_ha * units::kHartreeInEv};
    out_residual = res.residual;
    out_iterations = res.iterations;
    out_dq.assign(mix_in.begin(), mix_in.begin() + n_at);
    if (host == nullptr && gamma_3ob)
        freeze_bands(f, *gamma_3ob);

    // One post-SCC pair contraction serves both F and σ: the virial is the
    // same bond terms as the gradient (no multi-SCC strain-FD product path).
    if (with_forces || with_stress)
    {
        if (!force_3ob || !force_3ob->fits(n_ao, res.n_occ))
        {
            throw std::invalid_argument("DFTB2(ThreeOb): rebuild after "
                                        "changing the basis or occupation");
        }
        auto& scratch = *force_3ob;
        if (mesh_3ob)
        {
            mesh_3ob->weight_density();
        }
        else if (owner->multiplicity_ > 1)
        {
            open_shell_force_densities_3ob(scratch);
        }
        else if (filling)
        {
            filling->density(*res.C, scratch.W, true);
        }
        else
        {
            internal::weighted_density(*res.C, *res.eps, n_ao, res.n_occ, 2., scratch.W, scratch.scaled);
        }
        analytic_forces_3ob(scratch, n_at, el, ao0, Z, xb, yb, zb, out_dq, fx, fy, fz, with_forces,
                            with_stress ? out_stress.data() : nullptr, f.box.volume(), nullptr, dV, P, nullptr,
                            mesh_3ob ? &*mesh_3ob : nullptr, images, molecule, owner->imported_set());
        if (gamma_3ob)
        {
            // Bond stress is already intensive. The charge kernel adds a
            // strain derivative in eV with the same paired shear convention.
            std::array<double, 6> strain{};
            gamma_3ob->add_gradient(out_dq.data(), with_forces ? fx : nullptr, fy, fz,
                                    with_stress ? strain.data() : nullptr, images);
            if (with_stress)
            {
                for (int v = 0; v < 6; ++v)
                    out_stress[v] -= strain[v] / f.box.volume();
            }
        }
    }
    return energy + internal::dftb2::add_field(owner->electric_field_, out_dq, xyz[0].data(), xyz[1].data(),
                                               xyz[2].data(), f.box.volume(), with_forces, force,
                                               with_stress ? out_stress.data() : nullptr);
}

} // namespace ATV::cpu::semiempirical
