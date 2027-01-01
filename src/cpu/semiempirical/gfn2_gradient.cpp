/// @file src/cpu/semiempirical/gfn2_gradient.cpp
/// @brief GFN2-xTB energy-weighted density and assembly of forces and strain.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include "xtb_system.h"
#include <cmath>

namespace ATV::cpu::semiempirical
{
using internal::gfn2::dcn_count_dr;
using internal::gfn2::kBohr;

/// ∂CN_c/∂R_moved, stored at [moved * n_at + c].
std::vector<Grad3> GFN2::Evaluation::coordination_gradient() const
{
    std::vector<Grad3> dcndr(nat * nat, Grad3{0, 0, 0});
    for (int a = 0; a < n_at; ++a)
    {
        const double rca = el[U(a)]->rcov * kBohr;
        for (int b = 0; b < a; ++b)
        {
            const double rcb = el[U(b)]->rcov * kBohr;
            double dv[3]{};
            const double r = internal::distance(xyz[a], xyz[b], dv);
            if (r < 1e-12)
                continue;
            const double dc = dcn_count_dr(r, rca + rcb) / r;
            for (int k = 0; k < 3; ++k)
            {
                dcndr[U(a) * nat + U(a)][U(k)] += dv[k] * dc;
                dcndr[U(b) * nat + U(a)][U(k)] -= dv[k] * dc;
                dcndr[U(a) * nat + U(b)][U(k)] += dv[k] * dc;
                dcndr[U(b) * nat + U(b)][U(k)] -= dv[k] * dc;
            }
        }
    }
    return dcndr;
}

/// ∇A [Eh/Bohr]. At fixed electron count the occupation response
/// cancels T dS, so dA/dR = ∂E/∂R|_P − Tr(W ∂S/∂R), W = Σ_occ f_i ε_i c_i c_iᵀ.
void GFN2::Evaluation::gradient()
{
    // X = Σσ Cσ diag(fσ εσ) Cσᵀ. Reuse the Focks for weighted columns
    // and the dead core Hamiltonian for the sum.
    auto& W = m.core_;
    const auto accumulate = [&](Channel& channel, int occupied, double prior) {
        for (int o = 0; o < occupied; ++o)
        {
            const double weight = (polarized() ? 1. : occupations[U(o)]) * channel.energies(o);
            for (int mu = 0; mu < n_ao; ++mu)
                channel.fock(mu, o) = weight * channel.orbitals(mu, o);
        }
        tiles([&](int i, int rows, int lo, int width) {
            linalg::internal::gemm('N', 'T', rows, width, occupied, 1., channel.fock.data() + i, n_ao,
                                   channel.orbitals.data() + lo, n_ao, prior, &W(i, lo), n_ao);
        });
    };
    accumulate(alpha_channel, active, 0.);
    if (polarized() && n_paired)
        accumulate(beta_channel, n_paired, 1.);

    g.assign(nat, Grad3{0, 0, 0});
    dEdcn.assign(nat, 0.0);
    add_band_gradient();
    if (lattice)
    {
        electrostatics<true>();
        for (int i = 0; i < n_at; ++i)
        {
            lattice->row(i, 30., [&](const internal::Image& image) {
                const int j = image.atom;
                const double r = std::sqrt(image.squared);
                const double derivative = dcn_count_dr(r, (el[i]->rcov + el[j]->rcov) * kBohr);
                scatter(i, j, image.r, image.r,
                        internal::Gfn2Lattice::weight(i, j) * (dEdcn[i] + dEdcn[j]) * derivative / r);
            });
        }
        dispersion->gradient(g, strain);
        return;
    }
    add_multipole_gradient();
    if (solvent)
        solvent->add_gradient(xyz, g);
    const std::vector<Grad3> dcndr = coordination_gradient();
    for (int moved = 0; moved < n_at; ++moved)
    {
        for (int c = 0; c < n_at; ++c)
        {
            for (int k = 0; k < 3; ++k)
                g[U(moved)][U(k)] += dcndr[U(moved) * nat + U(c)][U(k)] * dEdcn[U(c)];
        }
    }

    for (int a = 0; a < n_at; ++a)
    {
        for (int k = 0; k < 3; ++k)
            g[U(a)][U(k)] -= d4.forces[U(a)][U(k)] + mom.q[U(a)] * m.electric_field_[U(k)];
    }
}
} // namespace ATV::cpu::semiempirical
