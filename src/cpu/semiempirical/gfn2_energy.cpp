/// @file src/cpu/semiempirical/gfn2_energy.cpp
/// @brief GFN2-xTB Coulomb, repulsion, dispersion and converged energy.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"
#include "atomiverse/cpu/semiempirical/internal/gfn2_spin.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <cmath>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2Gexp;
using basis_data::kGfn2Kexp;
using basis_data::kGfn2KexpLight;
using basis_data::kGfn2Rexp;

void GFN2::Evaluation::molecular_geometry()
{
    const auto coulomb = [&](int a, int b, double r) {
        for (int i = sh0[a]; i < sh0[a + 1]; ++i)
        {
            for (int j = sh0[b]; j < std::min(i + 1, sh0[b + 1]); ++j)
            {
                const double gam = 0.5 * (hardness[i] + hardness[j]);
                const double gij =
                    r < 1e-12 ? gam : 1. / std::pow(std::pow(r, kGfn2Gexp) + std::pow(gam, -kGfn2Gexp), 1. / kGfn2Gexp);
                gamma[U(i) * n_sh + j] = gamma[U(j) * n_sh + i] = gij;
            }
        }
    };
    // One unwrapped displacement per owner pair. Only D4 has finite
    // ranges here (50 Bohr for pairs, 25 Bohr for each edge of a triple).
    dispersion->reset(Z);
    rep = 0.;
    strain.fill(0.);
    for (int a = 0; a < n_at; ++a)
    {
        coulomb(a, a, 0.);
        const auto& ea = *el[a];
        for (const int b : molecule.lower(a))
        {
            const auto& eb = *el[b];
            const auto image = molecular_image(a, b);
            const double r = std::sqrt(image.squared);
            coulomb(a, b, r);
            if (r < 1e-12)
                continue;
            const double kexp = (ea.z > 2 || eb.z > 2) ? kGfn2Kexp : kGfn2KexpLight;
            const double al = std::sqrt(ea.alpha_rep * eb.alpha_rep);
            rep += ea.zeff * eb.zeff * std::exp(-al * std::pow(r, kexp)) / std::pow(r, kGfn2Rexp);
            if (image.squared <= 50. * 50.)
                dispersion->count(a, image);
        }
    }
    dispersion->prepare();
    for (int a = 0; a < n_at; ++a)
    {
        dispersion_row.clear();
        for (const int b : molecule.lower(a))
        {
            const auto image = molecular_image(a, b);
            if (image.squared <= 25. * 25. && image.squared >= 1.e-24)
                dispersion_row.push_back(image);
        }
        dispersion->accumulate(a, dispersion_row);
    }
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
    const double e_d4 = dispersion->contract(mom.q, dEdq_d4, true);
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

    return e_h0 + e_ies + e3 + rep + e_d4 + e_aes + e_field + solvation + (polarized() ? spin_energy(m.packed_) : 0.);
}
} // namespace ATV::cpu::semiempirical
