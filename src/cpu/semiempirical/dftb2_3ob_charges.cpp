/// @file src/cpu/semiempirical/dftb2_3ob_charges.cpp
/// @brief Charge and spin potentials and Mulliken populations for 3ob DFTB2.
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical
{
using internal::ps_diagonal;
using internal::dftb2::apply_shift;

void DFTB2::Workspace::potentials_3ob()
{
    const auto& dq = mix_in;
    const int n_at = gamma_atoms;
    const auto& el = elements_3ob;
    if (gamma_3ob)
    {
        for (int a = 0; a < n_at; ++a)
            dV[a] = gamma_3ob->potential(dq, a) * units::kEvInHartree;
        return;
    }
    if (owner->molecular_scc_rows())
    {
        if (shells)
        {
            std::copy(dq.begin() + n_at, dq.end(), shell_in.begin());
            shells->contract(shell_in);
        }
        for (int a = 0; a < n_at; ++a)
            dV[a] = std::inner_product(dq.begin(), dq.begin() + n_at, &molecular_gamma(0, a), 0.);
        return;
    }
    const auto& [x, y, z] = coordinates_3ob;
    for (int a = 0; a < n_at; ++a)
    {
        double shift = 0.;
        for (int b = 0; b < n_at; ++b)
        {
            const double dx = x[b] - x[a];
            const double dy = y[b] - y[a];
            const double dz = z[b] - z[a];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double g =
                a == b ? el[a]->hubbard_u : internal::dftb_gamma::gamma_au(r, el[a]->hubbard_u, el[b]->hubbard_u);
            shift += g * dq[b];
        }
        dV[a] = shift;
    }
}

double DFTB2::Workspace::magnetic_shift_3ob(int a, int i) const
{
    const double ev = shells ? shells->shift[shells->ao_shell[i]] : atomic_w[a] * mix_in[gamma_atoms + a];
    return ev * units::kEvInHartree;
}

void DFTB2::Workspace::shift_3ob()
{
    const bool unpaired = owner->multiplicity_ > 1;
    const auto& ao0 = offsets_3ob;
    if (mesh_3ob)
    {
        for (int a = 0; a < gamma_atoms; ++a)
            std::fill(shift_a.begin() + ao0[a], shift_a.begin() + ao0[a + 1], .5 * dV[a]);
        return;
    }
    for (int a = 0; a < gamma_atoms; ++a)
    {
        for (int i = ao0[a]; i < ao0[a + 1]; ++i)
        {
            const double spin = unpaired ? magnetic_shift_3ob(a, i) : 0.;
            shift_a[i] = dV[a] + spin;
            if (unpaired)
                shift_b[i] = dV[a] - spin;
        }
    }
    if (unpaired)
        apply_shift(H0, S, shift_b, Hb);
    apply_shift(H0, S, shift_a, H);
}

void DFTB2::Workspace::populations_3ob()
{
    const bool unpaired = owner->multiplicity_ > 1;
    const auto& ao0 = offsets_3ob;
    const int n_ao = ao0.back();
    const int n_at = gamma_atoms;
    auto& dq_out = mix_out;
    if (mesh_3ob)
    {
        mesh_3ob->populations(ps_diag);
    }
    else
    {
        ps_diagonal(P, S, n_ao, ps_diag);
    }
    if (unpaired)
    {
        ps_diagonal(Pb, S, n_ao, ps_diag_beta);
        std::fill(dq_out.begin() + n_at, dq_out.end(), 0.);
    }
    for (int a = 0; a < n_at; ++a)
    {
        double qa = 0;
        for (int i = ao0[a]; i < ao0[a + 1]; ++i)
        {
            const double beta = unpaired ? ps_diag_beta[i] : 0.;
            qa += ps_diag[i] + beta;
            if (unpaired)
                dq_out[n_at + (shells ? shells->ao_shell[i] : a)] += ps_diag[i] - beta;
        }
        dq_out[a] = qa - elements_3ob[a]->n_val;
    }
    double scc_residual = 0;
    for (std::size_t i = 0; i < mix_in.size(); ++i)
        scc_residual = std::max(scc_residual, std::abs(dq_out[i] - mix_in[i]));
    set_residual(scc_residual);
}

double DFTB2::Workspace::spin_energy_3ob()
{
    const int n_at = gamma_atoms;
    const auto& ao0 = offsets_3ob;
    const auto& dq = mix_in;
    double e_spin = 0;
    auto& spins = owner->last_spin_;
    spins.assign(n_at, 0.);
    if (owner->multiplicity_ > 1)
    {
        // E_spin = m^T W m / 2. Keep the converged AO shifts for the overlap derivative.
        for (int a = 0; a < n_at; ++a)
        {
            for (int i = ao0[a]; i < ao0[a + 1]; ++i)
                shift_a[i] = magnetic_shift_3ob(a, i);
            const int first = shells ? shells->offset[a] : a;
            const int end = shells ? shells->offset[a + 1] : a + 1;
            for (int i = first; i < end; ++i)
            {
                spins[a] += dq[n_at + i];
                const double shift = shells ? shells->shift[i] * units::kEvInHartree : shift_a[ao0[a]];
                e_spin += 0.5 * dq[n_at + i] * shift;
            }
        }
    }
    return e_spin;
}

} // namespace ATV::cpu::semiempirical
