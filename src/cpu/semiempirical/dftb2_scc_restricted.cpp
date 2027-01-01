/// @file src/cpu/semiempirical/dftb2_scc_restricted.cpp
/// @brief Restricted DFTB2 charge loop at Gamma.
#include "dftb2_forces.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{
using basis_data::DftbElementRow;
using internal::ps_diagonal;
using internal::trace_product;
using internal::dftb2::apply_shift;
using internal::dftb2::build_h0_s;
using internal::dftb2::repulsive_energy;
using internal::dftb2::require_scc_converged;
using internal::dftb2::SccResult;

SccResult DFTB2::Workspace::scc_energy_restricted(int n_at, int n_ao, int n_occ,
                                                  const std::vector<const DftbElementRow*>& el,
                                                  const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                                  const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                                  const internal::GammaLattice& gam, double tol, int max_iter,
                                                  double mix_beta, const double* dq_guess, Runtime* host,
                                                  const double* probe_shift)
{
    if (n_occ > n_ao)
        throw std::runtime_error("DFTB2: n_occ exceeds basis size");
    prepare_gamma(n_at, n_ao, false);
    build_h0_s(n_at, n_ao, el, ao0, type, x, y, z, box, gam.periodic(), H0, S, gam.molecular_rows());

    const auto n = static_cast<std::size_t>(gam.size());
    // A neutral start is only the *default* guess; an MD caller can hand over
    // an extrapolated Δq from previous steps, which is what makes the SCC
    // cheap without changing where it converges.
    std::vector<double> dq(n, 0.0);
    if (dq_guess)
        std::copy(dq_guess, dq_guess + n, dq.begin());
    std::vector<double> dq_out(onsite ? 0 : n, 0.0);
    eigen->factor(S);
    const auto& C = H;
    double scc_residual = 0;
    int iterations = 0;
    mixer.reset(onsite ? onsite->packed_size() : n, mix_beta);
    if (onsite)
        onsite->seed(dq);

    auto& scc = *this;
    const SccOutcome outcome = scc.solve(
        host, max_iter, tol,
        [&] {
            const auto* atomic_shift = mio_atomic_shift(dq, probe_shift);
            for (int a = 0; a < n_at; ++a)
            {
                const int first = gam.first_site(a);
                const double external = internal::dftb2::field_shift(owner->electric_field_, x[a], y[a], z[a]) +
                                        (atomic_shift ? atomic_shift[a] : 0.);
                shift_a[ao0[a]] = gam.potential(dq, first) + external;
                if (ao0[a + 1] > ao0[a] + 1)
                {
                    const double p =
                        owner->shell_resolved_scc_ ? gam.potential(dq, first + 1) + external : shift_a[ao0[a]];
                    std::fill(shift_a.begin() + ao0[a] + 1, shift_a.begin() + ao0[a + 1], p);
                }
            }
            apply_shift(H0, S, shift_a, H);
            if (onsite)
                onsite->add_shift(S, ao0, 0.5, H);
        },
        [&] {
            // At zero temperature GBSA and shell SCC only need occupied orbitals.
            if (onsite || ((solvent || owner->shell_resolved_scc_) && !filling))
            {
                eigen->diagonalize(H, eps, [n_occ](const auto&) { return n_occ; });
            }
            else
            {
                eigen->diagonalize(H, eps);
            }
            restricted_density(n_ao, n_occ, 1. / units::kHartreeInEv);
        },
        [&] {
            if (onsite)
            {
                scc.set_residual(onsite->populations(P, S, ao0));
                return;
            }
            ps_diagonal(P, S, n_ao, ps_diag);
            scc_residual = charge_residual(gam, el, ao0, dq, dq_out, false);
            scc.set_residual(scc_residual);
        },
        [&] {
            if (onsite)
            {
                onsite->update(dq, nullptr);
            }
            else
            {
                dq = dq_out;
            }
        },
        [&] {
            if (onsite)
            {
                onsite->update(dq, &mixer);
            }
            else
            {
                dq = mixer.next(dq, dq_out);
            }
        });
    iterations = outcome.iterations;
    scc_residual = outcome.residual;
    require_scc_converged(outcome.converged, scc_residual, tol, max_iter);

    const double e_scc = gam.energy(dq);
    const double e_rep = repulsive_energy(n_at, type, x, y, z, box, el, gam.periodic(), gam.molecular_rows());
    double e_band = 0;
    if (periodic_filling)
    {
        e_band = periodic_filling->band_energy();
    }
    else
    {
        for (int o = 0; o < (filling ? n_ao : n_occ); ++o)
            e_band += (filling ? filling->occupations()[o] : 2.) * eps(o);
    }

    SccResult out;
    // E = Tr(ρH⁰) + E² + E_rep. NOT E_band − E²: the band energy is
    // Tr(ρH⁰) + Σ_A V_A q_A with the GROSS Mulliken population, so that route
    // leaves a spurious Σ_A V_A q⁰_A which is linear in Δq.
    out.energy = trace_product(P, H0) + e_scc + e_rep;
    if (onsite)
    {
        const double correction = onsite->energy();
        out.energy += correction;
        if (!owner->hubbard_correction_.empty())
        {
            owner->e_u_ = correction;
            if (!owner->shell_resolved_scc_)
                onsite->shell_populations(owner->last_shell_populations_);
        }
    }
    out.e_band = e_band;
    out.e_scc = e_scc;
    out.e_rep = e_rep;
    out.residual = scc_residual;
    out.iterations = iterations;
    out.dq = std::move(dq);
    out.spin.assign(static_cast<std::size_t>(n_at), 0.0);
    out.C = &C;
    out.eps = &eps;
    out.n_occ = n_occ;
    return out;
}

} // namespace ATV::cpu::semiempirical
