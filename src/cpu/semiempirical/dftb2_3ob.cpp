/// @file src/cpu/semiempirical/dftb2_3ob.cpp
/// @brief DFTB2 of a cluster on the 3ob set: charge loop and launch.
#include "dftb2_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical
{
using basis_data::Dftb3obElement;
using internal::analytic_forces_3ob;
using internal::element_3ob;
using internal::fill_sk_block_3ob;
using internal::pair_3ob;
using internal::ps_diagonal;
using internal::rep_3ob;
using internal::trace_product;
using internal::dftb2::apply_shift;
using internal::dftb2::EnergyTerms;
using internal::dftb2::require_scc_converged;
using internal::dftb2::Scc3obResult;

namespace
{

double gamma_ab_ha(double r_bohr, double ua_ha, double ub_ha)
{
    return internal::dftb_gamma::gamma_au(r_bohr, ua_ha, ub_ha);
}

} // namespace

Scc3obResult DFTB2::Workspace::scc_3ob(const std::vector<const Dftb3obElement*>& el, const std::vector<int>& ao0,
                                       const std::vector<int>& Z, const std::vector<double>& x_b,
                                       const std::vector<double>& y_b, const std::vector<double>& z_b, int n_at,
                                       int n_ao, int n_occ, double tol, int max_iter, double mix_beta, Runtime* host)
{
    auto dist = [&](int i, int j, double& dx, double& dy, double& dz) {
        dx = x_b[static_cast<std::size_t>(j)] - x_b[static_cast<std::size_t>(i)];
        dy = y_b[static_cast<std::size_t>(j)] - y_b[static_cast<std::size_t>(i)];
        dz = z_b[static_cast<std::size_t>(j)] - z_b[static_cast<std::size_t>(i)];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    prepare_gamma(n_at, n_ao, false);
    pairs = n_occ;
    H0.fill(0.0);
    S.fill(0.0);

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        H0(ia, ia) = ea.e_s;
        S(ia, ia) = 1.0;
        if (ea.n_ao == 4)
        {
            for (int p = 1; p < 4; ++p)
            {
                H0(ia + p, ia + p) = ea.e_p;
                S(ia + p, ia + p) = 1.0;
            }
        }
        for (int b = a + 1; b < n_at; ++b)
        {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            double dx = 0;
            double dy = 0;
            double dz = 0;
            const double r = dist(a, b, dx, dy, dz);
            if (r > internal::sk_cutoff_3ob(Z[a], Z[b]))
                continue;
            fill_sk_block_3ob(ea, eb, Z[static_cast<std::size_t>(a)], Z[static_cast<std::size_t>(b)], dx, dy, dz, r, H0,
                              S, ia, ao0[static_cast<std::size_t>(b)]);
        }
    }

    const auto n = static_cast<std::size_t>(n_at);
    std::vector<double> dq(n, 0.0);
    std::vector<double> dq_out(n, 0.0);
    eigen->factor(S);
    const auto& C = H;
    double e_scc = 0;
    double scc_residual = 0;
    int iterations = 0;
    mixer.reset(n, mix_beta);

    auto& scc = *this;
    const SccOutcome outcome = scc.solve(
        host, max_iter, tol,
        [&] {
            for (int a = 0; a < n_at; ++a)
            {
                double shift = 0;
                for (int b = 0; b < n_at; ++b)
                {
                    double dx = 0;
                    double dy = 0;
                    double dz = 0;
                    const double r = (a == b) ? 0.0 : dist(a, b, dx, dy, dz);
                    const double g = (a == b) ? el[static_cast<std::size_t>(a)]->hubbard_u
                                              : gamma_ab_ha(r, el[static_cast<std::size_t>(a)]->hubbard_u,
                                                            el[static_cast<std::size_t>(b)]->hubbard_u);
                    shift += g * dq[static_cast<std::size_t>(b)];
                }
                std::fill(shift_a.begin() + ao0[a], shift_a.begin() + ao0[a + 1], shift);
            }
            apply_shift(H0, S, shift_a, H);
        },
        [&] {
            eigen->diagonalize(H, eps);
            restricted_density(n_ao, n_occ, 1.);
        },
        [&] {
            ps_diagonal(P, S, n_ao, ps_diag);
            scc_residual = 0;
            for (int a = 0; a < n_at; ++a)
            {
                double qa = 0;
                const int ia = ao0[static_cast<std::size_t>(a)];
                const int na = el[static_cast<std::size_t>(a)]->n_ao;
                for (int i = 0; i < na; ++i)
                    qa += ps_diag[static_cast<std::size_t>(ia) + i];
                dq_out[static_cast<std::size_t>(a)] = qa - el[static_cast<std::size_t>(a)]->n_val;
                scc_residual = std::max(
                    scc_residual, std::abs(dq_out[static_cast<std::size_t>(a)] - dq[static_cast<std::size_t>(a)]));
            }
            scc.set_residual(scc_residual);
        },
        [&] { dq = dq_out; }, [&] { dq = mixer.next(dq, dq_out); });
    iterations = outcome.iterations;
    scc_residual = outcome.residual;
    require_scc_converged(outcome.converged, scc_residual, tol, max_iter);

    e_scc = 0;
    std::ranges::fill(dV, 0.);
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = 0; b < n_at; ++b)
        {
            double dx = 0;
            double dy = 0;
            double dz = 0;
            const double r = (a == b) ? 0.0 : dist(a, b, dx, dy, dz);
            const double g = (a == b) ? el[static_cast<std::size_t>(a)]->hubbard_u
                                      : gamma_ab_ha(r, el[static_cast<std::size_t>(a)]->hubbard_u,
                                                    el[static_cast<std::size_t>(b)]->hubbard_u);
            dV[a] += g * dq[b];
            e_scc += 0.5 * g * dq[static_cast<std::size_t>(a)] * dq[static_cast<std::size_t>(b)];
        }
    }

    // E_elec = Tr(P H0) + E_scc (DFTB2 double-counting)
    const double e_h0 = trace_product(P, H0);

    double e_repulsive = 0;
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = a + 1; b < n_at; ++b)
        {
            double dx = 0;
            double dy = 0;
            double dz = 0;
            const double r = dist(a, b, dx, dy, dz);
            const auto& pr = pair_3ob(Z[static_cast<std::size_t>(a)], Z[static_cast<std::size_t>(b)]);
            e_repulsive += rep_3ob(pr, r);
        }
    }

    double e_band = 0;
    for (int o = 0; o < (filling ? n_ao : n_occ); ++o)
        e_band += (filling ? filling->occupations()[o] : 2.) * eps(o);

    Scc3obResult out;
    out.energy_ha = e_h0 + e_scc + e_repulsive;
    out.e_band_ha = e_band;
    out.e_scc_ha = e_scc;
    out.e_rep_ha = e_repulsive;
    out.residual = scc_residual;
    out.iterations = iterations;
    out.dq = std::move(dq);
    out.C = &C;
    out.eps = &eps;
    out.n_occ = n_occ;
    return out;
}

double DFTB2::Workspace::launch_3ob(const cpu::Frame& f, double tol, int max_iter, double mix_beta, bool with_forces,
                                    bool with_stress, std::vector<double>& out_dq, std::array<double, 6>& out_stress,
                                    double& out_residual, int& out_iterations, EnergyTerms& out_terms, Runtime* host)
{
    const int n_at = f.nlocal();
    const auto type = f.span(kAtom_atomic_number);
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    AccReal* fx = force[0].data();
    AccReal* fy = force[1].data();
    AccReal* fz = force[2].data();
    out_stress.fill(0.0);

    std::vector<const Dftb3obElement*> el(static_cast<std::size_t>(n_at));
    std::vector<int> ao0(static_cast<std::size_t>(n_at) + 1, 0);
    std::vector<int> Z(static_cast<std::size_t>(n_at));
    std::vector<double> xb(static_cast<std::size_t>(n_at));
    std::vector<double> yb(static_cast<std::size_t>(n_at));
    std::vector<double> zb(static_cast<std::size_t>(n_at));
    double n_elec = 0;
    for (int a = 0; a < n_at; ++a)
    {
        Z[static_cast<std::size_t>(a)] = type[a];
        el[static_cast<std::size_t>(a)] = &element_3ob(type[a]);
        n_elec += el[static_cast<std::size_t>(a)]->n_val;
        ao0[static_cast<std::size_t>(a) + 1] = ao0[static_cast<std::size_t>(a)] + el[static_cast<std::size_t>(a)]->n_ao;
        // Å → Bohr for SK/rep (molecular; no min-image in 3ob pin path)
        xb[static_cast<std::size_t>(a)] = static_cast<double>(x[a]) * units::kAngstromInBohr;
        yb[static_cast<std::size_t>(a)] = static_cast<double>(y[a]) * units::kAngstromInBohr;
        zb[static_cast<std::size_t>(a)] = static_cast<double>(z[a]) * units::kAngstromInBohr;
    }
    const int n_ao = ao0[static_cast<std::size_t>(n_at)];
    if (n_ao < 1)
        throw std::runtime_error("DFTB2(ThreeOb): no basis functions");
    if (std::fabs(n_elec - std::round(n_elec)) > 1e-9 || static_cast<int>(std::lround(n_elec)) % 2 != 0)
        throw std::runtime_error("DFTB2(ThreeOb): odd/non-integer valence electron count");
    const int n_occ = static_cast<int>(std::lround(n_elec)) / 2;

    auto res = scc_3ob(el, ao0, Z, xb, yb, zb, n_at, n_ao, n_occ, tol, max_iter, mix_beta, host);
    const double energy = res.energy_ha * units::kHartreeInEv;
    out_terms = {res.e_band_ha * units::kHartreeInEv, res.e_scc_ha * units::kHartreeInEv,
                 res.e_rep_ha * units::kHartreeInEv};
    out_residual = res.residual;
    out_iterations = res.iterations;
    out_dq = std::move(res.dq);

    // One post-SCC pair contraction serves both F and σ: the virial is the
    // same bond terms as the gradient (no multi-SCC strain-FD product path).
    if (with_forces || with_stress)
    {
        if (!force_3ob || !force_3ob->fits(n_ao, res.n_occ))
        {
            throw std::invalid_argument("DFTB2(ThreeOb): rebuild after "
                                        "changing the basis or occupation");
        }
        if (filling)
            filling->density(*res.C, force_3ob->W, true);
        analytic_forces_3ob(*force_3ob, n_at, n_ao, res.n_occ, el, ao0, Z, xb, yb, zb, out_dq, *res.C, *res.eps, fx, fy,
                            fz, with_forces, with_stress ? out_stress.data() : nullptr, f.box.volume(), nullptr, dV, P,
                            nullptr, filling.has_value());
    }
    return energy;
}

} // namespace ATV::cpu::semiempirical
