/// @file src/cpu/semiempirical/dftb2_3ob_scc.cpp
/// @brief Self-consistent charge loop and energy terms for 3ob DFTB2.
#include "dftb2_forces.h"
#include "dftb2_workspace.h"

#include <algorithm>

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{
using internal::trace_product;
using internal::dftb2::require_scc_converged;
using internal::dftb2::Scc3obResult;

double DFTB2::Workspace::eigenvalue_sum_3ob(int n_alpha, int n_beta) const
{
    if (mesh_3ob)
        return mesh_3ob->eigenvalue_sum();
    const bool unpaired = n_alpha != n_beta;
    const int count = filling ? offsets_3ob.back() : n_alpha;
    double sum = 0.;
    for (int o = 0; o < count; ++o)
        sum += (filling ? filling->occupations()[o] : (unpaired ? 1. : 2.)) * eps(o);
    if (unpaired)
    {
        for (int o = 0; o < n_beta; ++o)
            sum += eps_beta(o);
    }
    return sum;
}

Scc3obResult DFTB2::Workspace::scc_3ob(int n_occ, double tol, int max_iter, double mix_beta, Runtime* host,
                                       const internal::DftbImages* images, const double* guess,
                                       const PairList* molecule)
{
    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const int n_at = gamma_atoms;
    const int n_ao = ao0.back();
    const double e_repulsive = assemble_3ob(images, molecule);
    const int unpaired = owner->multiplicity_ - 1;
    const int n_beta = n_occ - unpaired;
    auto& dq = mix_in;
    auto& dq_out = mix_out;
    if (guess)
    {
        std::copy_n(guess, mix_in.size(), dq.begin());
    }
    else
    {
        // Scale the initial populations to N, keeping the neutral reference v fixed.
        // The excess sums to -Q since sum(v) = N + Q.
        const double charge = owner->charge_;
        const double excess = -charge / (2. * n_occ - unpaired + charge);
        for (int a = 0; a < n_at; ++a)
            dq[a] = excess * el[a]->n_val;
        if (unpaired)
        {
            std::fill(dq.begin() + n_at, dq.end(), 0.);
            for (int a = 0; a < n_at; ++a)
                dq[n_at + (shells ? shells->offset[a + 1] - 1 : a)] = static_cast<double>(unpaired) / n_at;
        }
    }
    if (mesh_3ob)
    {
        mesh_3ob->factor();
    }
    else
    {
        eigen->factor(S);
    }
    const auto& C = H;
    double e_scc = 0;
    mixer.reset(mix_in.size(), mix_beta);

    auto field = owner->electric_field_;
    for (double& component : field)
        component *= units::kEvPerAngstromInHartreePerBohr;
    auto apply_fields = [&] {
        const auto& [x, y, z] = coordinates_3ob;
        for (int a = 0; a < n_at; ++a)
        {
            dV[a] += internal::dftb2::field_shift(field, x[a], y[a], z[a]);
            if (solvent)
                dV[a] += reaction.potential(dq, a) * units::kEvInHartree;
        }
    };
    const SccOutcome outcome = solve(
        host, max_iter, tol,
        [&] {
            potentials_3ob();
            apply_fields();
            shift_3ob();
        },
        [&] {
            if (mesh_3ob)
            {
                mesh_3ob->solve(shift_a);
                return;
            }
            // At zero temperature only occupied columns contribute to P and W.
            if (filling)
            {
                eigen->diagonalize(H, eps);
            }
            else
            {
                eigen->diagonalize(H, eps, [n_occ](const auto&) { return n_occ; });
            }
            if (!unpaired)
            {
                restricted_density(n_ao, n_occ, 1.);
                return;
            }
            eigen->backtransform(H, n_occ);
            internal::build_density(H, n_ao, n_occ, 1., P);
            eigen->diagonalize(Hb, eps_beta, [n_beta](const auto&) { return n_beta; });
            eigen->backtransform(Hb, n_beta);
            internal::build_density(Hb, n_ao, n_beta, 1., Pb);
        },
        [&] { populations_3ob(); }, [&] { dq = dq_out; }, [&] { dq = mixer.next(dq, dq_out); });
    require_scc_converged(outcome.converged, outcome.residual, tol, max_iter);

    potentials_3ob();
    for (int a = 0; a < n_at; ++a)
        e_scc += 0.5 * dq[a] * dV[a];
    // Only the quadratic SCC term carries a factor of 1/2. Keep the full
    // potential for the overlap derivative in analytic_forces_3ob.
    apply_fields();
    double e_h0 = mesh_3ob ? mesh_3ob->band_energy() : trace_product(P, H0);
    if (unpaired)
        e_h0 += trace_product(Pb, H0);
    const double e_spin = spin_energy_3ob();

    Scc3obResult out;
    out.energy_ha = e_h0 + e_scc + e_spin + e_repulsive;
    out.e_band_ha = eigenvalue_sum_3ob(n_occ, n_beta);
    out.e_scc_ha = e_scc;
    out.e_rep_ha = e_repulsive;
    out.residual = outcome.residual;
    out.iterations = outcome.iterations;
    out.C = &C;
    out.eps = &eps;
    out.n_occ = n_occ;
    return out;
}

} // namespace ATV::cpu::semiempirical
