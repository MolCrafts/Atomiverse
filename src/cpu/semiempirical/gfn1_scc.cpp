/// @file src/cpu/semiempirical/gfn1_scc.cpp
/// @brief GFN1 shell charge iteration and electronic energy.
#include "gfn1_mixing.h"
#include "gfn1_workspace.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <spdlog/fmt/fmt.h>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
using internal::basis::Shell;

void GFN1::Workspace::ThermalScc::prepare()
{
    const int n = sys.n_ao;
    predictor.resize(n);
    orbitals = std::make_unique<internal::FactoredOrbitals>(n);
    energies.resize({static_cast<std::size_t>(n)});
    for (auto* matrix : {&H, &out.P, &out.W})
        matrix->resize(sys.S.shape());
    ao_atom.resize(n);
    for (const auto& shell : sys.sh)
        std::fill_n(ao_atom.begin() + shell.ao0, shell.nao, shell.atom);
    ao_shift.resize(n);
    q_out.resize(sys.n_sh);
    q_at.resize(sys.n_at);
    field_shift.resize(sys.n_at);
    out.V.resize(sys.n_sh);
    out.q.resize(sys.n_sh);
    mixer = std::make_unique<internal::ChargeMixer>(0.4, internal::gfn1_history_depth(sys.n_sh));
    mixer->reset(sys.n_sh, 0.4);
    using ATV::scc::Phase;
    using internal::SccStep;
    scc.on(Phase::shift).add(SccStep{Phase::shift, "scc_shift", [this] {
                                         auto& q = out.q;
                                         std::ranges::fill(q_at, 0.);
                                         for (int i = 0; i < sys.n_sh; ++i)
                                         {
                                             q_at[static_cast<std::size_t>(sys.sh[static_cast<std::size_t>(i)].atom)] +=
                                                 q[static_cast<std::size_t>(i)];
                                         }
                                         auto& V = out.V;
                                         for (int i = 0; i < sys.n_sh; ++i)
                                         {
                                             double v = 0;
                                             for (int j = 0; j < sys.n_sh; ++j)
                                             {
                                                 v += sys.gamma[static_cast<std::size_t>(i) * sys.n_sh + j] *
                                                      q[static_cast<std::size_t>(j)];
                                             }
                                             const int ia = sys.sh[static_cast<std::size_t>(i)].atom;
                                             v += sys.sh[static_cast<std::size_t>(i)].gam3 *
                                                  q_at[static_cast<std::size_t>(ia)] *
                                                  q_at[static_cast<std::size_t>(ia)];
                                             V[static_cast<std::size_t>(i)] = v + field_shift[ia];
                                         }
                                         if (solvent)
                                         {
                                             const auto potential = solvent->potential(q_at);
                                             for (int i = 0; i < sys.n_sh; ++i)
                                                 V[i] -= potential[sys.sh[i].atom];
                                         }
                                         // Expand each shell shift once, then stream contiguous AO columns.
                                         for (int i = 0; i < sys.n_sh; ++i)
                                         {
                                             const Shell& sh = sys.sh[i];
                                             std::fill_n(ao_shift.data() + sh.ao0, sh.nao, V[i]);
                                         }
                                         for (int j = 0; j < sys.n_ao; ++j)
                                         {
                                             for (int i = 0; i < sys.n_ao; ++i)
                                             {
                                                 H(i, j) =
                                                     sys.H0(i, j) + 0.5 * (ao_shift[i] + ao_shift[j]) * sys.S(i, j);
                                             }
                                         }
                                     }});
    scc.on(Phase::diagonalize).add(SccStep{Phase::diagonalize, "scc_diagonalize", [this] {
                                               // A predictor iteration can never satisfy SccResidual.
                                               tolerance = predictor.active() ? 0. : target;
                                               if (predictor.active())
                                               {
                                                   predictor.density(sys.S, H, energies, *filling, out.P, out.W);
                                                   return;
                                               }
                                               orbitals->diagonalize(H, energies, [this](const auto& spectrum) {
                                                   filling->fill(spectrum);
                                                   return filling->active_columns();
                                               });
                                               orbitals->backtransform(H, filling->active_columns());
                                               filling->density(H, out.P, false, overlap_band);
                                           }});
    scc.on(Phase::charges).add(SccStep{Phase::charges, "scc_charges", [this] {
                                           auto& q = out.q;
                                           out.electron_count = 0;
                                           for (int i = 0; i < sys.n_sh; ++i)
                                           {
                                               const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                                               double pop = 0;
                                               for (int ia = 0; ia < si.nao; ++ia)
                                               {
                                                   const int mu = si.ao0 + ia;
                                                   const int end = std::min(sys.n_ao, mu + overlap_band + 1);
                                                   for (int nu = std::max(0, mu - overlap_band); nu < end; ++nu)
                                                       pop += out.P(nu, mu) * sys.S(nu, mu);
                                               }
                                               out.electron_count += pop;
                                               // Electron excess Δn = pop − n0 (DFTB2 / GFN2 SCC).
                                               q_out[static_cast<std::size_t>(i)] = pop - si.n0;
                                           }
                                           out.residual = 0;
                                           for (int i = 0; i < sys.n_sh; ++i)
                                           {
                                               const auto shell = static_cast<std::size_t>(i);
                                               const double delta = std::fabs(q_out[shell] - q[shell]);
                                               // Preserve invalid inputs for SccResidual::accepts().
                                               if (!std::isfinite(delta))
                                               {
                                                   out.residual = delta;
                                                   break;
                                               }
                                               out.residual = std::max(out.residual, delta);
                                           }
                                       }});
    scc.on(Phase::mix).add(SccStep{Phase::mix, "scc_mix", [this] { mix(); }});
    scc.add_criterion_ref(criterion);
}

void GFN1::Workspace::ThermalScc::mix()
{
    if (criterion.accepts())
    {
        out.q = q_out;
        return;
    }
    // Approximate each atom's on-site Coulomb block by η 11ᵀ (atomic
    // units). Apply (1+b)(I+bη 11ᵀ)^-1 to the residual in O(shells),
    // b = 1-β. Neutral shell contrasts retain the factor 1+b, while
    // harder atoms take a smaller monopole step. Project the correction
    // onto zero total charge. Only the raw residual judges convergence.
    double drift = 0;
    for (int a = 0; a < sys.n_at; ++a)
    {
        const int first = sys.atom_sh0[a];
        const int end = sys.atom_sh0[a + 1];
        double sum = 0;
        for (int i = first; i < end; ++i)
            sum += q_out[i] - out.q[i];
        const double eta = sys.el[a]->gam;
        const double shift = (1 + shell_boost) * eta * sum / (1 + shell_boost * eta * (end - first));
        drift += sum - (end - first) * shift;
        for (int i = first; i < end; ++i)
            q_out[i] += shell_boost * (q_out[i] - out.q[i] - shift);
    }
    const double correction = shell_boost * drift / sys.n_sh;
    for (double& q : q_out)
        q -= correction;
    out.q = mixer->next(out.q, q_out);
    if (predictor.active())
    {
        predictor.advance(out.residual);
        if (!predictor.active())
            mixer->reset(sys.n_sh, relaxation);
    }
}

void GFN1::Workspace::ThermalScc::solve(Runtime& host, int max_iter, double tol, double mix_beta, bool want_grad)
{
    if (max_iter < 0 || !std::isfinite(tol) || !(tol > 0))
        throw std::invalid_argument("GFN1: invalid SCC budget or tolerance");
    target = tol;
    relaxation = mix_beta;
    predictor.start(sys, max_iter);
    auto& q = out.q;
    std::ranges::fill(q, 0.);
    mixer->reset(sys.n_sh, mix_beta);
    shell_boost = 1 - mix_beta; // Neutral relaxation 1 - (1 - β)².
    // S = L L^T is independent of the SCC charge shifts.
    orbitals->factor(sys.S);
    // Measure exact support once. Wide panels cost more than dense SYRK.
    overlap_band = 0;
    for (int j = 0; j < sys.n_ao; ++j)
    {
        for (int i = sys.n_ao - 1; i > j + overlap_band; --i)
        {
            if (sys.S(i, j) != 0.)
            {
                overlap_band = i - j;
                break;
            }
        }
    }
    if (overlap_band + 128 >= sys.n_ao / 2)
        overlap_band = sys.n_ao - 1;
    out.residual = 0;
    out.iterations = static_cast<int>(scc.run_nested(host.context(), host.frame(), max_iter));
    if (!scc.converged())
    {
        throw std::runtime_error(fmt::format("GFN1: SCC did not converge in {} iterations (residual {:.12e} "
                                             "e >= tol {:.12e}); raise max_iter or lower the mixing fraction",
                                             max_iter, out.residual, tol));
    }

    // H0 and its derivatives can extend beyond nonzero overlaps.
    if (overlap_band < sys.n_ao - 1)
        filling->density(H, out.P, false);
    // At fixed N the occupation derivative cancels against -T dS.
    if (want_grad)
        filling->density(H, out.W, true);
    out.entropy = filling->entropy();

    double e_h0 = 0;
    for (int mu = 0; mu < sys.n_ao; ++mu)
    {
        for (int nu = 0; nu < sys.n_ao; ++nu)
            e_h0 += out.P(mu, nu) * sys.H0(mu, nu);
    }
    double e2 = 0;
    for (int i = 0; i < sys.n_sh; ++i)
    {
        for (int j = 0; j < sys.n_sh; ++j)
        {
            e2 += 0.5 * q[static_cast<std::size_t>(i)] * sys.gamma[static_cast<std::size_t>(i) * sys.n_sh + j] *
                  q[static_cast<std::size_t>(j)];
        }
    }
    std::ranges::fill(q_at, 0.);
    for (int i = 0; i < sys.n_sh; ++i)
        q_at[static_cast<std::size_t>(sys.sh[static_cast<std::size_t>(i)].atom)] += q[static_cast<std::size_t>(i)];
    double e3 = 0;
    for (int a = 0; a < sys.n_at; ++a)
    {
        const int s0 = sys.atom_sh0[static_cast<std::size_t>(a)];
        const double qa = q_at[static_cast<std::size_t>(a)];
        e3 += (1.0 / 3.0) * sys.sh[static_cast<std::size_t>(s0)].gam3 * qa * qa * qa;
    }
    solvation = solvent ? solvent->energy(q_at) : 0.;
    const double e_field = std::inner_product(q_at.begin(), q_at.end(), field_shift.begin(), 0.);
    out.energy_eh = e_h0 + e2 + e3 + solvation + e_field;
}

} // namespace ATV::cpu::semiempirical
