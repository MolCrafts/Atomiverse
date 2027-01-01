/// @file src/cpu/semiempirical/dftb2_mio_launch.cpp
/// @brief Select the mio SCC solver and evaluate energy, forces and stress.
#include "dftb2_forces.h"
#include "dftb2_workspace.h"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{
using basis_data::DftbElementRow;
using internal::weighted_density;
using internal::dftb2::analytic_forces_kmesh;
using internal::dftb2::analytic_forces_stress;
using internal::dftb2::build_gamma;
using internal::dftb2::element_row;
using internal::dftb2::EnergyTerms;
using internal::dftb2::Occupancy;
using internal::dftb2::resolve_occupancy;
using internal::dftb2::SccResult;

SccResult DFTB2::Workspace::scc_total(int n_at, int n_ao, const Occupancy& occ,
                                      const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                                      const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                                      const cpu::Box& box, const internal::GammaLattice& gam, double tol, int max_iter,
                                      double mix_beta, const double* dq_guess, const double* spin_guess,
                                      const ATV::electronic::MonkhorstPack& k_points,
                                      const std::vector<double>& spin_w_ev, Runtime* host, const double* probe_shift)
{
    const bool multi_k = !k_points.is_gamma_only();
    if (multi_k)
    {
        if (occ.unrestricted)
        {
            return scc_energy_unrestricted_kmesh(n_at, n_ao, occ.n_alpha, occ.n_beta, el, ao0, type, x, y, z, box, gam,
                                                 tol, max_iter, mix_beta, dq_guess, spin_guess, k_points, spin_w_ev,
                                                 host);
        }
        return scc_energy_restricted_kmesh(n_at, n_ao, occ.n_alpha, el, ao0, type, x, y, z, box, gam, tol, max_iter,
                                           mix_beta, dq_guess, k_points, host);
    }
    if (!occ.unrestricted)
    {
        return scc_energy_restricted(n_at, n_ao, occ.n_alpha, el, ao0, type, x, y, z, box, gam, tol, max_iter, mix_beta,
                                     dq_guess, host, probe_shift);
    }
    return scc_energy_unrestricted(n_at, n_ao, occ.n_alpha, occ.n_beta, el, ao0, type, x, y, z, box, gam, tol, max_iter,
                                   mix_beta, dq_guess, spin_guess, spin_w_ev, host, probe_shift);
}

double DFTB2::Workspace::launch_mio(const cpu::Frame& f, double tol, int max_iter, double mix_beta, bool with_forces,
                                    bool with_stress, int charge, int multiplicity,
                                    const ATV::electronic::MonkhorstPack& k_points, bool periodic, double ewald_cutoff,
                                    double ewald_accuracy, const double* dq_guess, const double* spin_guess,
                                    const std::vector<double>& spin_w_ev, std::vector<double>& out_dq,
                                    std::vector<double>& out_spin, std::array<double, 6>& out_stress,
                                    double& out_residual, int& out_iterations, EnergyTerms& out_terms, Runtime* host,
                                    const std::array<std::vector<StorageReal>, 3>* positions, const PairList* neighbors)
{
    const int n_at = f.nlocal();
    const int* type = spin_species.data();
    // The SK and Ewald image bounds assume central-cell positions. Direct
    // calls can start many cells away. Keep the caller's image flags intact.
    const bool standalone_lattice = periodic && host == nullptr && positions == nullptr;
    if (standalone_lattice)
    {
        copy_positions(f);
        positions = &probe_positions;
    }
    const StorageReal* x = positions ? (*positions)[0].data() : f.span(kAtom_x).data();
    const StorageReal* y = positions ? (*positions)[1].data() : f.span(kAtom_y).data();
    const StorageReal* z = positions ? (*positions)[2].data() : f.span(kAtom_z).data();
    AccReal* fx = force[0].data();
    AccReal* fy = force[1].data();
    AccReal* fz = force[2].data();
    out_stress.fill(0.0);

    const bool multi_k = !k_points.is_gamma_only();

    std::vector<const DftbElementRow*> el(static_cast<std::size_t>(n_at));
    std::vector<int> ao0(static_cast<std::size_t>(n_at) + 1, 0);
    double n_elec = -static_cast<double>(charge);
    for (int a = 0; a < n_at; ++a)
    {
        el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        n_elec += el[static_cast<std::size_t>(a)]->n_val;
        ao0[static_cast<std::size_t>(a) + 1] = ao0[static_cast<std::size_t>(a)] + el[static_cast<std::size_t>(a)]->n_ao;
    }
    const int n_ao = ao0[static_cast<std::size_t>(n_at)];
    if (n_ao < 1)
        throw std::runtime_error("DFTB2: no basis functions");

    const Occupancy occ = resolve_occupancy(n_elec, multiplicity);
    pairs = occ.n_alpha;
    if ((owner->shell_resolved_scc_ || has_d_shell) && !neighbors)
        throw std::invalid_argument("DFTB2: molecular SCC needs a full molecular NeighborList");
    const internal::GammaLattice gam = neighbors
                                           ? internal::GammaLattice(charge_offsets, hubbard, x, y, z, *neighbors)
                                           : build_gamma(el, x, y, z, f.box, periodic, ewald_cutoff, ewald_accuracy);
    auto res = scc_total(n_at, n_ao, occ, el, ao0, type, x, y, z, f.box, gam, tol, max_iter, mix_beta, dq_guess,
                         spin_guess, k_points, spin_w_ev, host);
    store_mio_populations(res, positions != nullptr, out_dq, out_spin);
    if (standalone_lattice)
        freeze_bands(f, gam);
    out_residual = res.residual;
    out_iterations = res.iterations;
    out_terms = {res.e_band, res.e_scc, res.e_rep};
    const double energy = res.energy;
    double* const stress = with_stress ? out_stress.data() : nullptr;

    // Multi-k: the analytic gradient (and pair virial) contracts the Bloch
    // pair (P(k), W(k)) instead of the real Γ orbitals. Open shell passes
    // the dual α/β densities for spin-resolved Pulay.
    if (multi_k)
    {
        if (with_forces || with_stress)
        {
            analytic_forces_kmesh(res, el, ao0, type, x, y, z, f.box, gam, spin_w_ev, k_points.time_reversal, fx, fy,
                                  fz, with_forces, stress);
        }
        return energy;
    }

    // Closed shell and collinear open shell take the SAME closed-form gradient
    // + pair virial: the restricted case is the α/β-degenerate limit.
    const bool have_orbitals = occ.unrestricted ? (res.Ca != nullptr) : (res.C != nullptr);
    const auto& field = owner->electric_field_;
    if (!((with_forces || with_stress) && have_orbitals))
        return energy + internal::dftb2::add_field(field, out_dq, x, y, z, f.box.volume(), false, force, nullptr);

    auto gradient = [&](const SccResult& solution, double* tensor, const double* probe_shift) {
        // The gradient uses pair derivatives and the converged densities only.
        // Reuse H0 and S after their last read in the SCC energy.
        const auto* atomic_shift = mio_atomic_shift(solution.dq, probe_shift);
        auto& Wa = H0;
        auto& Wb = S;
        if (occ.unrestricted)
        {
            weighted_density(*solution.Ca, *solution.eps_a, n_ao, solution.n_alpha, 1., Wa, scaled);
            weighted_density(*solution.Cb, *solution.eps_b, n_ao, solution.n_beta, 1., Wb, scaled);
            analytic_forces_stress(n_at, el, ao0, type, x, y, z, f.box, gam, solution.dq, solution.spin, spin_w_ev, Wa,
                                   Wb, fx, fy, fz, with_forces, tensor, P, Pb, shells ? &*shells : nullptr, field,
                                   atomic_shift);
        }
        else
        {
            // Both spin channels share half of the restricted P and W.
            if (filling)
            {
                filling->density(*solution.C, Wa, true);
                Wa *= 0.5 * units::kHartreeInEv;
            }
            else
            {
                const int active = periodic_filling ? periodic_filling->active_columns(0) : solution.n_occ;
                weighted_density(*solution.C, *solution.eps, n_ao, active, 1., Wa, scaled);
            }
            // dE_on/dS = (TP + PT)/2. The gradient subtracts Wa once per spin.
            if (onsite)
                onsite->add_shift(P, ao0, -0.25, Wa);
            const auto half_density = 0.5 * P;
            analytic_forces_stress(n_at, el, ao0, type, x, y, z, f.box, gam, solution.dq, solution.spin, spin_w_ev, Wa,
                                   Wa, fx, fy, fz, with_forces, tensor, half_density, half_density, nullptr, field,
                                   atomic_shift);
        }
    };
    gradient(res, stress, nullptr);
    if (with_stress && owner->has_hubbard_u())
    {
        // For the stationary SCC energy with an extra λ v·n, dE/dλ = v·n.
        // Interchange strain and λ derivatives, holding v = dE_U/dn fixed.
        // Two field solves give all six components including charge relaxation.
        const double step = hubbard_field(f, out_dq);
        auto probe = [&] {
            const auto shifted = scc_total(n_at, n_ao, occ, el, ao0, type, x, y, z, f.box, gam, tol, max_iter, mix_beta,
                                           out_dq.data(), out_spin.data(), k_points, spin_w_ev, host, dV.data());
            std::array<double, 6> tensor{};
            gradient(shifted, tensor.data(), dV.data());
            return tensor;
        };
        const auto plus = probe();
        for (double& v : dV)
            v = -v;
        const auto minus = probe();
        for (std::size_t i = 0; i < out_stress.size(); ++i)
            out_stress[i] += (plus[i] - minus[i]) / (2. * step);
    }

    return energy + internal::dftb2::add_field(field, out_dq, x, y, z, f.box.volume(), with_forces, force, stress);
}

} // namespace ATV::cpu::semiempirical
