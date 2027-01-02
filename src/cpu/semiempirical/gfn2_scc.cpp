/// @file src/cpu/semiempirical/gfn2_scc.cpp
/// @brief GFN2-xTB SCC shifts, Fock assembly and density convergence.
#include "gfn2_evaluation.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
void GFN2::Evaluation::pack()
{
    auto& x = m.packed_;
    for (int i = 0; i < n_sh; ++i)
        x[U(i)] = dn[U(i)];
    for (int a = 0; a < n_at; ++a)
    {
        for (int k = 0; k < 3; ++k)
            x[U(n_sh) + 3 * U(a) + U(k)] = mom.mu[U(a)][U(k)];
        for (int k = 0; k < 6; ++k)
            x[U(n_sh) + 3 * nat + 6 * U(a) + U(k)] = mom.th[U(a)][U(k)];
    }
}

void GFN2::Evaluation::unpack()
{
    dn_in.assign(x_in.begin(), x_in.begin() + n_sh);
    mom_in.q.assign(nat, 0.0);
    mom_in.mu.assign(nat, std::array<double, 3>{0, 0, 0});
    mom_in.th.assign(nat, std::array<double, 6>{0, 0, 0, 0, 0, 0});
    for (int ish = 0; ish < n_sh; ++ish)
        mom_in.q[U(shells[U(ish)].atom)] -= dn_in[U(ish)];
    for (int a = 0; a < n_at; ++a)
    {
        for (int k = 0; k < 3; ++k)
            mom_in.mu[U(a)][U(k)] = x_in[U(n_sh) + 3 * U(a) + U(k)];
        for (int k = 0; k < 6; ++k)
            mom_in.th[U(a)][U(k)] = x_in[U(n_sh) + 3 * nat + 6 * U(a) + U(k)];
    }
}

/// Fock matrix F = ∂E/∂P (symmetrised) for the current potentials.
void GFN2::Evaluation::build_fock()
{
    // The previous eigensolve overwrote even the screened entries.
    auto& H = alpha_channel.fock;
    H.fill(0.0);
    if (polarized())
        beta_channel.fock.fill(0.);
    for (int mu = 0; mu < n_ao; ++mu)
    {
        const int a = ao_atom[U(mu)];
        const double va = vsh[U(ao_shell[U(mu)])];
        const Shell& shell = shells[U(ao_shell[U(mu)])];
        for (int nu = shell.partner_begin; nu <= mu; ++nu)
        {
            const int b = ao_atom[U(nu)];
            double h = 0.5 * S(mu, nu) * (va + vsh[U(ao_shell[U(nu)])]);
            double multipole = 0;
            for (int k = 0; k < 3; ++k)
            {
                multipole +=
                    vmu[U(a)][U(k)] * dip[pair_index(mu, nu)][U(k)] + vmu[U(b)][U(k)] * dip[pair_index(nu, mu)][U(k)];
            }
            for (int k = 0; k < 6; ++k)
            {
                multipole +=
                    vth[U(a)][U(k)] * quad[pair_index(mu, nu)][U(k)] + vth[U(b)][U(k)] * quad[pair_index(nu, mu)][U(k)];
            }
            const double common = H0(mu, nu) + (h - 0.5 * multipole);
            double split = 0.;
            if (polarized())
            {
                split = 0.5 * S(mu, nu) * (spin_shift[U(ao_shell[U(mu)])] + spin_shift[U(ao_shell[U(nu)])]);
                beta_channel.fock(mu, nu) = beta_channel.fock(nu, mu) = common - split;
            }
            H(mu, nu) = H(nu, mu) = common + split;
        }
    }
}

/// Refresh the dispersion shift at least once per decade of residual
/// reduction so the predictor does not converge to stale charges. Every
/// diagonalization includes the charge response at its own SCC input.
void GFN2::Evaluation::shift(bool trial)
{
    aes_eval(mom_in);
    add_field(mom_in);
    if (solvent)
    {
        solvent->add_potential(mom_in.q, vq);
    }
    else if (screening)
    {
        conductor->polarize(mom_in.q, vq);
    }
    if (!trial || previous <= update_dispersion)
    {
        dispersion->contract(mom_in.q, dEdq_d4, false); // neutral ATM has zero charge derivative
        update_dispersion = 0.1 * previous;
    }
    for (int a = 0; a < n_at; ++a)
        vq[U(a)] += dEdq_d4[U(a)];
    shell_potential(dn_in);
    if (polarized())
        spin_energy(x_in);
    build_fock();
}

double GFN2::Evaluation::residual_of_step() const
{
    double residual = 0;
    for (std::size_t i = 0; i < x_in.size(); ++i)
    {
        const double delta = std::abs(m.packed_[i] - x_in[i]);
        if (!std::isfinite(delta))
            throw std::runtime_error("GFN2: non-finite SCC residual");
        residual = std::max(residual, delta);
    }
    return residual;
}

/// Keep the full orbital bases when the next step can use linear response.
void GFN2::Evaluation::diagonalize_channels(bool reference)
{
    if (reference)
    {
        std::copy_n(alpha_channel.fock.data(), alpha_channel.fock.size(), alpha_channel.reference.data());
        if (polarized())
            std::copy_n(beta_channel.fock.data(), beta_channel.fock.size(), beta_channel.reference.data());
    }
    diagonalize(alpha_channel, reference ? n_ao : n_occ);
    if (!polarized() || !n_paired)
        return;

    const int columns = reference ? n_ao : n_paired;
    if (std::ranges::any_of(spin_shift, [](double x) { return x != 0.; }))
    {
        diagonalize(beta_channel, columns);
        return;
    }
    // The initial Fock matrices coincide. Reuse the eigensolve, then fill
    // the common spectrum at the beta count before copying its active columns.
    std::copy_n(alpha_channel.energies.data(), n_ao, beta_channel.energies.data());
    if (width_eh > 0.)
        fill(beta_channel);
    const int copied = std::max(columns, beta_channel.active);
    std::copy_n(alpha_channel.orbitals.data(), U(copied) * U(n_ao), beta_channel.orbitals.data());
}

/// Density at the current SCC input, from the predictor or a diagonalization.
void GFN2::Evaluation::solve_density()
{
    for (;;)
    {
        const bool split = n_paired > 0 && n_paired < n_occ;
        const bool reference = !predicting && previous < local_residual && n_occ > 0 && (n_virt > 0 || split);
        if (predicting)
        {
            predict(alpha_channel, width_eh > 0. ? n_ao : n_occ);
            if (polarized() && n_paired)
                predict(beta_channel, width_eh > 0. ? n_ao : n_paired);
        }
        else
        {
            diagonalize_channels(reference);
        }
        update_density();
        const double residual = residual_of_step();
        // Refresh at quadratic error scale or if the predictor
        // leaves its local regime. Recheck the same SCC input.
        if (predicting && (residual <= refresh || residual > 2 * previous))
        {
            predicting = false;
            shift(false);
            continue;
        }
        // Only unequal occupations require a gap (Hartree).
        const auto separated = [&](const Channel& channel, int i) {
            return i == 0 || i == n_ao || channel.energies(i) - channel.energies(i - 1) > 0.01;
        };
        if (reference && (width_eh > 0. || (separated(alpha_channel, n_occ) &&
                                            separated(polarized() ? beta_channel : alpha_channel, n_paired))))
        {
            refresh = std::max(m.tol(), residual * residual);
            predicting = residual < local_residual;
        }
        previous = residual;
        break;
    }
}
} // namespace ATV::cpu::semiempirical
