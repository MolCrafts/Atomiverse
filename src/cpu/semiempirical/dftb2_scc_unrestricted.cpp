/// @file src/cpu/semiempirical/dftb2_scc_unrestricted.cpp
/// @brief Unrestricted DFTB2 charge and spin loop at Gamma.
#include "dftb2_forces.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{
using basis_data::DftbElementRow;
using internal::build_density;
using internal::ps_diagonal;
using internal::trace_product;
using internal::dftb2::apply_shift;
using internal::dftb2::build_h0_s;
using internal::dftb2::repulsive_energy;
using internal::dftb2::require_scc_converged;
using internal::dftb2::SccResult;
using internal::dftb2::spin_energy;

int DFTB2::Workspace::spin_density(linalg::RealMatrix& h, linalg::RealVector& spectrum, linalg::RealMatrix& density,
                                   int count, int offset)
{
    const int n_ao = static_cast<int>(spectrum.size());
    int active = count;
    if (spin_occupations.empty())
    {
        eigen->diagonalize(h, spectrum);
    }
    else
    {
        const double width = owner->electronic_temperature_ * units::kB_ev_per_k;
        auto occ = std::span(spin_occupations).subspan(offset, n_ao);
        eigen->diagonalize(h, spectrum, [&](const auto& energies) {
            spin_entropy += internal::Gfn1Filling::channel({energies.data(), energies.size()}, width, count, 1, occ);
            active = n_ao;
            while (active && occ[active - 1] == 0)
                --active;
            return active;
        });
        // Absorb sqrt(f) into each column once. Both P and the Pulay
        // matrix W then use the same thermally weighted orbitals.
        for (int j = 0; j < active; ++j)
        {
            const double scale = std::sqrt(occ[j]);
            for (int i = 0; i < n_ao; ++i)
                h(i, j) *= scale;
        }
    }
    eigen->backtransform(h, active);
    build_density(h, n_ao, active, 1., density);
    return active;
}

SccResult DFTB2::Workspace::scc_energy_unrestricted(int n_at, int n_ao, int n_alpha, int n_beta,
                                                    const std::vector<const DftbElementRow*>& el,
                                                    const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                                    const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                                    const internal::GammaLattice& gam, double tol, int max_iter,
                                                    double mix_beta, const double* dq_guess, const double* spin_guess,
                                                    const std::vector<double>& spin_w_ev, Runtime* host,
                                                    const double* probe_shift)
{
    if (n_alpha > n_ao || n_beta > n_ao)
        throw std::runtime_error("DFTB2: n_alpha/n_beta exceeds basis size");

    prepare_gamma(n_at, n_ao, true);
    build_h0_s(n_at, n_ao, el, ao0, type, x, y, z, box, gam.periodic(), H0, S, gam.molecular_rows());

    const auto n = static_cast<std::size_t>(gam.size());
    std::vector<double> dq(n, 0.0);
    const auto ns = mix_in.size() - n;
    std::vector<double> atomic_in;
    std::vector<double> atomic_out;
    auto& mspin = shells ? shell_in : atomic_in;
    auto& mspin_out = shells ? shell_out : atomic_out;
    mspin.assign(ns, 0.0);
    mspin_out.resize(ns);
    if (dq_guess)
        std::copy(dq_guess, dq_guess + n, dq.begin());
    if (spin_guess)
        std::copy(spin_guess, spin_guess + ns, mspin.begin());
    std::vector<double> dq_out(n, 0.0);

    // Place each atom’s share on its outer shell. Fixed spin counts and
    // affine mixing preserve the total magnetization.
    if (!spin_guess && n_alpha != n_beta)
    {
        const auto m_tot = static_cast<double>(n_alpha - n_beta);
        for (int a = 0; a < n_at; ++a)
            mspin[shells ? shells->offset[a + 1] - 1 : a] = m_tot / static_cast<double>(n_at);
    }

    // dq and m are coupled by the same density: mix them as one vector.
    mixer.reset(n + ns, mix_beta);
    auto& Pa = P;
    auto& Ha = H;
    // Both spins share S throughout SCC. Their Hamiltonians are rebuilt
    // each iteration, so retain the occupied orbitals in place for forces.
    eigen->factor(S);
    const bool thermal = !spin_occupations.empty();
    int active_a = n_alpha;
    int active_b = n_beta;
    const SccOutcome outcome = solve(
        host, max_iter, tol,
        [&] {
            if (shells)
                shells->contract(mspin);
            const auto* atomic_shift = mio_atomic_shift(dq, probe_shift);
            for (int a = 0; a < n_at; ++a)
            {
                const int first = gam.first_site(a);
                const double external = internal::dftb2::field_shift(owner->electric_field_, x[a], y[a], z[a]) +
                                        (atomic_shift ? atomic_shift[a] : 0.);
                double charge_shift = gam.potential(dq, first) + external;
                for (int i = ao0[a]; i < ao0[a + 1]; ++i)
                {
                    if (owner->shell_resolved_scc_ && i == ao0[a] + 1)
                        charge_shift = gam.potential(dq, first + 1) + external;
                    const double spin_shift = shells ? shells->shift[shells->ao_shell[i]] : spin_w_ev[a] * mspin[a];
                    shift_a[i] = charge_shift + spin_shift;
                    shift_b[i] = charge_shift - spin_shift;
                }
            }
            apply_shift(H0, S, shift_a, Ha);
            apply_shift(H0, S, shift_b, Hb);
        },
        [&] {
            spin_entropy = 0;
            active_a = spin_density(Ha, eps, Pa, n_alpha, 0);
            active_b = spin_density(Hb, eps_beta, Pb, n_beta, n_ao);
        },
        [&] {
            ps_diagonal(Pa, S, n_ao, ps_diag);
            ps_diagonal(Pb, S, n_ao, ps_diag_beta);
            const double charge_error = charge_residual(gam, el, ao0, dq, dq_out, true);
            const double spin_error = spin_residual(ao0, mspin, mspin_out);
            set_residual(std::max(charge_error, spin_error));
        },
        [&] {
            dq = dq_out;
            mspin = mspin_out;
        },
        [&] {
            std::ranges::copy(dq, mix_in.begin());
            std::ranges::copy(mspin, mix_in.begin() + gam.size());
            std::ranges::copy(dq_out, mix_out.begin());
            std::ranges::copy(mspin_out, mix_out.begin() + gam.size());
            const auto& mixed = mixer.next(mix_in, mix_out);
            std::copy_n(mixed.begin(), n, dq.begin());
            std::copy_n(mixed.begin() + gam.size(), ns, mspin.begin());
        });
    require_scc_converged(outcome.converged, outcome.residual, tol, max_iter);

    const double e_scc = gam.energy(dq);
    double e_spin = 0;
    if (shells)
    {
        shells->contract(mspin);
        for (std::size_t i = 0; i < ns; ++i)
            e_spin += 0.5 * mspin[i] * shells->shift[i];
    }
    else
    {
        e_spin = spin_energy(spin_w_ev, mspin);
    }

    const double e_rep = repulsive_energy(n_at, type, x, y, z, box, el, gam.periodic(), gam.molecular_rows());
    double e_band = 0;
    for (int o = 0; o < active_a; ++o)
        e_band += eps(o) * (thermal ? spin_occupations[o] : 1.);
    for (int o = 0; o < active_b; ++o)
        e_band += eps_beta(o) * (thermal ? spin_occupations[n_ao + o] : 1.);

    SccResult out;
    // E = Tr(ρH⁰) + E² + E_spin + E_rep (same convention as the restricted
    // path): Tr(ρ^σ H^σ) carries Σ_A V_A q_A on the GROSS population.
    out.energy = trace_product(Pa, H0) + trace_product(Pb, H0) + e_scc + e_spin + e_rep;
    out.e_band = e_band;
    out.e_scc = e_scc;
    out.e_rep = e_rep;
    out.residual = outcome.residual;
    out.iterations = outcome.iterations;
    out.dq = std::move(dq);
    if (!shells)
        out.spin = std::move(mspin);
    out.Ca = &Ha;
    out.Cb = &Hb;
    out.eps_a = &eps;
    out.eps_b = &eps_beta;
    out.n_alpha = active_a;
    out.n_beta = active_b;
    out.unrestricted = true;
    return out;
}

} // namespace ATV::cpu::semiempirical
