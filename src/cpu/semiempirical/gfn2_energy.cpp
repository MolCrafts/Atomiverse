/// @file src/cpu/semiempirical/gfn2_energy.cpp
/// @brief GFN2-xTB Coulomb, repulsion, dispersion and converged energy.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"
#include "atomiverse/cpu/semiempirical/internal/gfn2_spin.h"
#include "gfn2_evaluation.h"
#include "xtb_system.h"
#include <cmath>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2D4A1;
using basis_data::kGfn2D4A2;
using basis_data::kGfn2D4S6;
using basis_data::kGfn2D4S8;
using basis_data::kGfn2D4S9;
using basis_data::kGfn2Gexp;
using basis_data::kGfn2Kexp;
using basis_data::kGfn2KexpLight;
using basis_data::kGfn2Rexp;

void GFN2::Evaluation::coulomb_matrix()
{
    gamma.assign(static_cast<std::size_t>(n_sh) * n_sh, 0.0);
    for (int ish = 0; ish < n_sh; ++ish)
    {
        const int a = shells[static_cast<std::size_t>(ish)].atom;
        for (int jsh = 0; jsh < n_sh; ++jsh)
        {
            const int b = shells[static_cast<std::size_t>(jsh)].atom;
            const double gi = hardness[static_cast<std::size_t>(ish)];
            const double gj = hardness[static_cast<std::size_t>(jsh)];
            const double gam = 0.5 * (gi + gj);
            double r = 0;
            if (a != b)
            {
                double dv[3]{};
                r = internal::distance(xyz[a], xyz[b], dv);
            }
            const double gexp = kGfn2Gexp;
            double gij = 0.0;
            if (r < 1e-12)
            {
                gij = gam;
            }
            else
            {
                gij = 1.0 / std::pow(std::pow(r, gexp) + std::pow(gam, -gexp), 1.0 / gexp);
            }
            gamma[static_cast<std::size_t>(ish) * n_sh + static_cast<std::size_t>(jsh)] = gij;
        }
    }
}

double GFN2::Evaluation::repulsion() const
{
    double e = 0;
    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        for (int b = a + 1; b < n_at; ++b)
        {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            double dv[3]{};
            const double r = internal::distance(xyz[a], xyz[b], dv);
            if (r < 1e-12)
                continue;
            // kexp unless *both* partners have Z≤2 (then kexplight).
            const double kexp = (ea.z > 2 || eb.z > 2) ? kGfn2Kexp : kGfn2KexpLight;
            const double al = std::sqrt(ea.alpha_rep * eb.alpha_rep);
            const double zf = ea.zeff * eb.zeff;
            e += zf * std::exp(-al * std::pow(r, kexp)) / std::pow(r, kGfn2Rexp);
        }
    }
    return e;
}

scf::D4Result GFN2::Evaluation::d4_of(const Moments& q, bool final)
{
    if (dispersion)
    {
        scf::D4Result result;
        result.energy = dispersion->contract(q.q, dEdq_d4, final);
        return result;
    }
    return scf::internal::fixed_charge_dispersion(scf::internal::D4Reference::GFN2, Z, xyz, q.q, kGfn2D4S6, kGfn2D4S8,
                                                  kGfn2D4A1, kGfn2D4A2, final ? kGfn2D4S9 : 0., dEdq_d4);
}

void GFN2::Evaluation::shell_potential(const std::vector<double>& populations)
{
    vsh.assign(U(n_sh), 0.0);
    for (int ish = 0; ish < n_sh; ++ish)
    {
        double s = 0;
        for (int jsh = 0; jsh < n_sh; ++jsh)
            s += gamma[U(ish) * U(n_sh) + U(jsh)] * populations[U(jsh)];
        // E3 = ⅓ Σ Γ_l q_l³ in the shell charge q_l = −Δn_l.
        s -= gam3[U(ish)] * populations[U(ish)] * populations[U(ish)];
        // q_A = −Σ Δn_l ⇒ ∂E/∂Δn_l = −∂E/∂q_A (AES + D4 + field + solvation).
        s -= vq[U(shells[U(ish)].atom)];
        vsh[U(ish)] = s;
    }
}

/// Only the on-site spin term depends on the density difference.
/// The packed vector ends with one Mulliken magnetization per shell.
double GFN2::Evaluation::spin_energy(std::span<const double> populations)
{
    const auto spin = populations.last(spin_shift.size());
    double result = 0.;
    for (std::size_t a = 0; a < nat; ++a)
    {
        const auto first = U(sh0[a]);
        const auto count = U(el[a]->n_shell);
        result += internal::gfn2_spin(*el[a], m.spin_scale_, spin.subspan(first, count),
                                      std::span(spin_shift).subspan(first, count));
    }
    return result;
}

/// Energy [Eh] and potentials of the converged density.
double GFN2::Evaluation::energy()
{
    const double e_aes = aes_eval(mom);
    const double e_field = add_field(mom);
    const double solvation = solvent ? solvent->add_potential(mom.q, vq) : 0.;
    m.solvation_ev_ = solvation * units::kHartreeInEv;
    d4 = d4_of(mom, true);
    for (int a = 0; a < n_at; ++a)
        vq[U(a)] += dEdq_d4[U(a)];
    shell_potential(dn);
    double e_h0 = 0;
    for (int mu = 0; mu < n_ao; ++mu)
    {
        const Shell& shell = shells[U(ao_shell[U(mu)])];
        for (int nu = shell.partner_begin; nu < shell.partner_end; ++nu)
            e_h0 += P(mu, nu) * H0(mu, nu);
    }
    double e_ies = 0;
    double e3 = 0;
    for (int ish = 0; ish < n_sh; ++ish)
    {
        for (int jsh = 0; jsh < n_sh; ++jsh)
            e_ies += 0.5 * dn[U(ish)] * gamma[U(ish) * U(n_sh) + U(jsh)] * dn[U(jsh)];
        e3 -= dn[U(ish)] * dn[U(ish)] * dn[U(ish)] * gam3[U(ish)] / 3.0;
    }
    const double e_rep = lattice ? rep : repulsion();

    return e_h0 + e_ies + e3 + e_rep + d4.energy + e_aes + e_field + solvation +
           (polarized() ? spin_energy(m.packed_) : 0.);
}
} // namespace ATV::cpu::semiempirical
