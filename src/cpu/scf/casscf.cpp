/// @file cpu/scf/casscf.cpp
/// @brief Closed-shell CASSCF: dense active-space CI + Newton orbital steps.
///
/// Spin-summed RDM convention (matches the Slater–Condon energy used by FCI /
/// CASCI in `fci.cpp`):
///   E = V_shift + Σ_pq h_pq γ_pq + ½ Σ_pqrs (pq|rs) Γ_pqrs
/// with γ_pq = Σ_σ ⟨a†_{pσ} a_{qσ}⟩ and
/// Γ_pqrs = Σ_{στ} ⟨a†_{pσ} a†_{rτ} a_{sτ} a_{qσ}⟩.
/// Generalized Fock: F_pq = Σ_r h_pr γ_rq + Σ_rst (pr|st) Γ_rqst;
/// orbital gradient g_pq = 2 (F_pq − F_qp) for non-redundant pairs.
///
/// Transplanted from PySCF 2.14.0 (not re-derived):
/// - `pyscf/mcscf/__init__.py` `CASSCF` builds `mc1step.CASSCF(mf, ncas, nelecas)`
/// - `pyscf/mcscf/mc1step.py` `kernel` is the macro cycle
/// - `casci` is the active-space CI
/// - `gen_g_hop` is the orbital gradient (antisymmetric generalized Fock)
/// - `rotate_mo` applies the stored rotation
/// CASSCF drives both diagonal Newton and the BFGS reference for NEVPT2.

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

namespace ATV {
namespace cpu {
namespace scf {

namespace {

/// @brief Embed active RDMs into full MO space with closed-shell frozen core.
void embed_rdms(int n_mo, int ncore, int ncas,
                const xt::xtensor<double, 2>& act1,
                const xt::xtensor<double, 4>& act2, xt::xtensor<double, 2>& g1,
                xt::xtensor<double, 4>& g2) {
    const std::size_t n = static_cast<std::size_t>(n_mo);
    g1 = xt::zeros<double>({n, n});
    const auto m = static_cast<std::size_t>(ncore + ncas);
    g2 = xt::zeros<double>({m, m, m, m});

    // Core: γ_ii = 2.
    for (int i = 0; i < ncore; ++i)
        g1(i, i) = 2.0;
    // Active block of 1-RDM.
    for (int u = 0; u < ncas; ++u)
        for (int v = 0; v < ncas; ++v)
            g1(ncore + u, ncore + v) = act1(u, v);

    // Core–core 2-RDM (closed shell):
    // Γ_iijj = 4, Γ_ijji = −2 for all core i,j (including i=j: Γ_iiii = 2).
    for (int i = 0; i < ncore; ++i) {
        for (int j = 0; j < ncore; ++j) {
            g2(i, i, j, j) += 4.0;
            g2(i, j, j, i) -= 2.0;
        }
    }
    // Core–active: Γ_iiuv = 2 γ_uv, Γ_iuv i = −γ_uv  (and symmetric slots).
    for (int i = 0; i < ncore; ++i) {
        for (int u = 0; u < ncas; ++u) {
            for (int v = 0; v < ncas; ++v) {
                const int U = ncore + u, V = ncore + v;
                const double d = act1(u, v);
                g2(i, i, U, V) += 2.0 * d;
                g2(U, V, i, i) += 2.0 * d;
                g2(i, V, U, i) -= d;
                g2(U, i, i, V) -= d;
            }
        }
    }
    // Active–active 2-RDM.
    for (int u = 0; u < ncas; ++u)
        for (int v = 0; v < ncas; ++v)
            for (int x = 0; x < ncas; ++x)
                for (int y = 0; y < ncas; ++y)
                    g2(ncore + u, ncore + v, ncore + x, ncore + y) +=
                        act2(u, v, x, y);
}

xt::xtensor<double, 2> generalized_fock(const xt::xtensor<double, 2>& h,
                                        const xt::xtensor<double, 4>& g,
                                        const xt::xtensor<double, 2>& rdm1,
                                        const xt::xtensor<double, 4>& rdm2) {
    const int n = static_cast<int>(h.shape(0));
    xt::xtensor<double, 2> F = xt::zeros<double>(
        {static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    const int m = static_cast<int>(rdm2.shape(0));
    for (int p = 0; p < n; ++p) {
        for (int q = 0; q < m; ++q) {
            double f = 0.0;
            for (int r = 0; r < m; ++r)
                f += h(p, r) * rdm1(r, q);
            for (int r = 0; r < m; ++r)
                for (int s = 0; s < m; ++s)
                    for (int t = 0; t < m; ++t)
                        f += g(p, r, s, t) * rdm2(r, q, s, t);
            F(p, q) = f;
        }
    }
    return F;
}

/// @brief exp(K) for antisymmetric K via scaled Taylor (same as SOSCF).
xt::xtensor<double, 2> exp_antisymmetric(const xt::xtensor<double, 2>& K) {
    const std::size_t m = K.shape(0);
    double fro = 0.0;
    for (std::size_t r = 0; r < m; ++r)
        for (std::size_t c = 0; c < m; ++c)
            fro += K(r, c) * K(r, c);
    fro = std::sqrt(fro);
    int s = 0;
    double scaled = fro;
    while (scaled > 0.25 && s < 60) {
        scaled *= 0.5;
        ++s;
    }
    xt::xtensor<double, 2> A = K / std::pow(2.0, s);
    xt::xtensor<double, 2> U = xt::eye<double>(m);
    xt::xtensor<double, 2> term = U;
    for (int k = 1; k <= 30; ++k) {
        term = xt::linalg::dot(term, A) / static_cast<double>(k);
        U = U + term;
        double t_max = 0.0;
        for (std::size_t r = 0; r < m; ++r)
            for (std::size_t c = 0; c < m; ++c)
                t_max = std::max(t_max, std::abs(term(r, c)));
        if (t_max < 1e-17)
            break;
    }
    for (int k = 0; k < s; ++k)
        U = xt::linalg::dot(U, U);
    return U;
}

/// @brief Approximate diagonal orbital Hessian for pair (p<q).
/// H_pq,pq ≈ 2 (F_pp − F_qq)(γ_qq − γ_pp)/something — use simple
/// 4*(ε_q − ε_p) style with F diagonal as orbital energies.
double approx_hess(const xt::xtensor<double, 2>& F,
                   const xt::xtensor<double, 2>& rdm1, int p, int q) {
    // Standard approx for CASSCF: H_{pq} ≈ 2 (γ_qq − γ_pp)(F_pp/γ − …);
    // practical robust form used by many codes for tiny systems:
    // H ≈ 4 * max(0.1, |F_qq − F_pp|) when rotation mixes occupied-like with
    // virtual-like. Fall back to 1.0 to avoid division by zero.
    const double dF = F(q, q) - F(p, p);
    const double dg = rdm1(p, p) - rdm1(q, q);
    double h = 2.0 * dF * dg;
    // For core→virtual, γ_pp=2, γ_qq=0 → h = 2*(Fqq−Fpp)*(2) = 4(Fqq−Fpp)
    // which is the HF-like Hessian piece. Clamp away from zero.
    if (std::abs(h) < 0.1)
        h = (h >= 0.0) ? 0.1 : -0.1;
    return h;
}

} // namespace

CasscfCycle::CasscfCycle(const internal::IntegralView& view,
                         const SlaterDeterminant& det, double e_scf_ha,
                         int ncas_in, int nelecas_in)
    : ints(view), e_scf(e_scf_ha), ncas(ncas_in), nelecas(nelecas_in) {
    using Spin = SlaterDeterminant::Spin;
    if (ints.ERI.size() == 0) {
        throw std::invalid_argument("casscf_energy: ERI is not materialized; "
                                    "call with compute_eri=true.");
    }
    if (det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta)) {
        throw std::invalid_argument(
            "casscf_energy: closed-shell reference only (n_alpha must equal "
            "n_beta).");
    }
    if (ncas <= 0) {
        throw std::invalid_argument("casscf_energy: ncas must be positive (got "
                                    + std::to_string(ncas) + ")");
    }
    if (nelecas < 0 || (nelecas % 2) != 0) {
        throw std::invalid_argument(
            "casscf_energy: closed-shell CAS requires even nelecas (got "
            + std::to_string(nelecas) + ")");
    }

    C = det.coefficients(Spin::alpha);
    n_mo = static_cast<int>(C.shape(1));
    const int n_alpha = det.n_electrons(Spin::alpha);
    n_act = nelecas / 2;
    ncore = n_alpha - n_act;
    const int nvirt = n_mo - ncore - ncas;

    if (n_act > ncas) {
        throw std::invalid_argument("casscf_energy: nelecas/2="
                                    + std::to_string(n_act)
                                    + " exceeds ncas=" + std::to_string(ncas));
    }
    if (ncore < 0) {
        throw std::invalid_argument(
            "casscf_energy: ncore=" + std::to_string(ncore)
            + " is negative (nelecas too large for the reference occupation)");
    }
    if (nvirt < 0) {
        throw std::invalid_argument(
            "casscf_energy: ncore+ncas="
            + std::to_string(static_cast<long long>(ncore) + ncas)
            + " exceeds n_mo=" + std::to_string(n_mo));
    }

    ci_dimension(ncas, n_act, n_act);

    // Non-redundant orbital pairs: core–active, active–virtual, core–virtual.
    pairs.reserve(
        static_cast<std::size_t>(ncore * ncas + ncas * nvirt + ncore * nvirt));
    for (int i = 0; i < ncore; ++i)
        for (int u = 0; u < ncas; ++u)
            pairs.emplace_back(i, ncore + u);
    for (int u = 0; u < ncas; ++u)
        for (int a = 0; a < nvirt; ++a)
            pairs.emplace_back(ncore + u, ncore + ncas + a);
    for (int i = 0; i < ncore; ++i)
        for (int a = 0; a < nvirt; ++a)
            pairs.emplace_back(i, ncore + ncas + a);

    const auto n = static_cast<std::size_t>(n_mo);
    K = xt::zeros<double>({n, n});
    h_mo.resize({n, n});
    grad.resize(pairs.size());
    const auto m = static_cast<std::size_t>(ncore + ncas);
    const auto na = static_cast<std::size_t>(ncas);
    const auto ao = C.shape(0);
    if (ao == 0 || ao > std::numeric_limits<int>::max() / ao / ao)
        throw std::overflow_error("CASSCF: AO dimensions exceed BLAS range");
    if (ints.ERI.shape() != std::array{ao, ao, ao, ao} || n > ao
        || ints.Hcore.shape() != std::array{ao, ao})
        throw std::invalid_argument("CASSCF: inconsistent AO dimensions");
    first.resize(m * ao * ao * ao);
    second.resize(m * ao * ao);
    third.resize(m * m * m * ao);
    ijkp.resize({m, m, m, n});
    g_mo.resize({n, m, m, m});
    h_eff.resize({na, na});
    g_act.resize({na, na, na, na});
}

void CasscfCycle::rotate() {
    if (!have_step)
        return;
    C = xt::linalg::dot(C, exp_antisymmetric(K));
    have_step = false;
}

void CasscfCycle::casci() {
    const auto start = LogClock::now();
    // The CI and generalized Fock use (pk|ij) with only p unrestricted.
    // Contract three leading AO indices into the core + active block,
    // then leave the full MO index contiguous for the last product.
    using linalg::internal::gemm;
    const int n = static_cast<int>(C.shape(0)), m = ncore + ncas;
    const int cube = n * n * n;
    // Row-major C and Hcore appear transposed to column-major BLAS.
    // The first ERI buffer also fits the n x n_mo one-body intermediate.
    gemm('N', 'N', n_mo, n, n, 1, C.data(), n_mo, ints.Hcore.data(), n, 0,
         first.data(), n_mo);
    gemm('N', 'T', n_mo, n_mo, n, 1, first.data(), n_mo, C.data(), n_mo, 0,
         h_mo.data(), n_mo);
    gemm('N', 'T', cube, m, n, 1, ints.ERI.data(), cube, C.data(), n_mo, 0,
         first.data(), cube);
    for (int i = 0; i < m; ++i) {
        gemm('N', 'T', n * n, m, n, 1,
             first.data() + static_cast<std::size_t>(i) * cube, n * n, C.data(),
             n_mo, 0, second.data(), n * n);
        for (int j = 0; j < m; ++j)
            gemm('N', 'T', n, m, n, 1, second.data() + j * n * n, n, C.data(),
                 n_mo, 0,
                 third.data() + (static_cast<std::size_t>(i) * m + j) * m * n,
                 n);
    }
    gemm('N', 'N', n_mo, m * m * m, n, 1, C.data(), n_mo, third.data(), n, 0,
         ijkp.data(), n_mo);
    g_mo.assign(xt::transpose(ijkp, {3, 2, 0, 1}));
    const auto transformed = LogClock::now();

    // Frozen-core energy (closed-shell).
    double e_core = ints.V_nuc;
    for (int i = 0; i < ncore; ++i) {
        e_core += 2.0 * h_mo(i, i);
        for (int j = 0; j < ncore; ++j)
            e_core += 2.0 * g_mo(i, i, j, j) - g_mo(i, j, j, i);
    }

    // Effective active Hamiltonian.
    for (int u = 0; u < ncas; ++u) {
        const int U = ncore + u;
        for (int v = 0; v < ncas; ++v) {
            const int V = ncore + v;
            double he = h_mo(U, V);
            for (int i = 0; i < ncore; ++i)
                he += 2.0 * g_mo(U, V, i, i) - g_mo(U, i, i, V);
            h_eff(u, v) = he;
            for (int r = 0; r < ncas; ++r) {
                const int R = ncore + r;
                for (int s = 0; s < ncas; ++s) {
                    const int S = ncore + s;
                    g_act(u, v, r, s) = g_mo(U, V, R, S);
                }
            }
        }
    }

    const auto solve = LogClock::now();
    ci = dense_ci_solve(h_eff, g_act, e_core, n_act, n_act);
    e_cas = ci.energy;
    ATV_DEBUG("[casci] transform_ms={:.4f} ci_ms={:.4f}",
              elapsed_ms(start, transformed), elapsed_ms(solve));
}

void CasscfCycle::gradient() {
    // No non-redundant rotations ⇒ the orbital gradient is identically zero
    // and CASSCF ≡ CASCI. Do not invent a step.
    if (pairs.empty()) {
        gmax = 0.0;
        have_step = false;
        return;
    }

    xt::xtensor<double, 4> act2;
    make_rdm12(ci, ncas, active_density, act2);

    xt::xtensor<double, 2> g1;
    xt::xtensor<double, 4> g2;
    embed_rdms(n_mo, ncore, ncas, active_density, act2, g1, g2);
    const xt::xtensor<double, 2> F = generalized_fock(h_mo, g_mo, g1, g2);

    gmax = 0.0;
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        const int p = pairs[k].first;
        const int q = pairs[k].second;
        // grad = 2(F_pq − F_qp). dE/dκ = −grad for κ = K_qp.
        grad[k] = 2.0 * (F(p, q) - F(q, p));
        if (!std::isfinite(grad[k]))
            throw std::runtime_error("CASSCF: nonfinite orbital gradient");
        gmax = std::max(gmax, std::abs(grad[k]));
    }

    if (bfgs) {
        bfgs->update(*this);
        have_step = true;
        return;
    }

    // Diagonal Newton, applied on the next rotate. A converged gradient
    // is published before the step is taken.
    const auto n = static_cast<std::size_t>(n_mo);
    K = xt::zeros<double>({n, n});
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        const int p = pairs[k].first;
        const int q = pairs[k].second;
        const double H = approx_hess(F, g1, p, q);
        // κ = K_qp. dE/dκ = −grad, so κ = −(dE/dκ)/H = grad/H.
        double kap = grad[k] / H;
        // Trust: |κ| ≤ 0.5.
        if (kap > 0.5)
            kap = 0.5;
        if (kap < -0.5)
            kap = -0.5;
        // Antisymmetric generator: K_qp = κ, K_pq = −κ with κ = κ_{p→q}.
        K(q, p) = kap;
        K(p, q) = -kap;
    }
    have_step = true;
}

void CasscfBfgs::update(CasscfCycle& cycle) {
    const auto m = cycle.pairs.size();
    double norm2 = 0;
    for (double x : cycle.grad)
        norm2 += x * x;
    gradient_norm = std::sqrt(norm2);
    if (have_previous) {
        energy_change = std::abs(cycle.e_cas - last_energy);
        double delta2 = 0;
        for (std::size_t i = 0; i < last_density.size(); ++i) {
            const double delta =
                cycle.active_density.data()[i] - last_density.data()[i];
            delta2 += delta * delta;
        }
        density_change = std::sqrt(delta2);
    }
    last_energy = cycle.e_cas;
    std::copy_n(cycle.active_density.data(), last_density.size(),
                last_density.data());
    if (!have_previous) {
        have_previous = true;
        for (std::size_t i = 0; i < m; ++i) {
            auto [p, q] = cycle.pairs[i];
            const double gap = cycle.h_mo(q, q) - cycle.h_mo(p, p);
            inverse(i, i) = 1.0 / std::max(0.5, 4 * std::abs(gap));
        }
    } else {
        double sy = 0, yhy = 0;
        for (std::size_t i = 0; i < m; ++i) {
            y[i] = previous[i] - cycle.grad[i];
            sy += step[i] * y[i];
        }
        if (sy > 0) {
            for (std::size_t i = 0; i < m; ++i) {
                hy[i] = 0;
                for (std::size_t j = 0; j < m; ++j)
                    hy[i] += inverse(i, j) * y[j];
                yhy += y[i] * hy[i];
            }
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < m; ++j)
                    inverse(i, j) += ((1 + yhy / sy) * step[i] * step[j]
                                      - hy[i] * step[j] - step[i] * hy[j])
                                     / sy;
        }
    }
    previous = cycle.grad;
    double largest = 0;
    for (std::size_t i = 0; i < m; ++i) {
        step[i] = 0;
        for (std::size_t j = 0; j < m; ++j)
            step[i] += inverse(i, j) * previous[j];
        largest = std::max(largest, std::abs(step[i]));
    }
    for (std::size_t i = 0; i < m; ++i) {
        auto [p, q] = cycle.pairs[i];
        step[i] /= std::max(1.0, largest / 0.2);
        cycle.K(q, p) = step[i];
        cycle.K(p, q) = -step[i];
    }
}

} // namespace scf
} // namespace cpu
} // namespace ATV
