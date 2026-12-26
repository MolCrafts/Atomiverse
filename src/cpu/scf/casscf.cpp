/// @file cpu/scf/casscf.cpp
/// @brief Closed-shell CASSCF: dense active-space CI + quasi-Newton orbital steps.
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
/// The generator itself is an inverse BFGS step, not
/// `rotate_orb_cc`. The product iteration is `CASSCF` (`Driver<mc::Phase>`).
/// This file does not assign a converged flag; `casscf_energy` only records
/// whether the residual met `orb_tol` for the NEVPT2 integral entry.

#include "atomiverse/cpu/scf/internal/casscf_cycle.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/casscf_pack.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

namespace ATV {
namespace cpu {
namespace scf {

void internal::casscf_fock(const xt::xtensor<double, 2>& h,
                           const xt::xtensor<double, 4>& g,
                           const xt::xtensor<double, 2>& one,
                           const xt::xtensor<double, 4>& two, int core,
                           std::span<double> integrals,
                           std::span<double> density,
                           xt::xtensor<double, 2>& F) {
    const int n = static_cast<int>(h.shape(0));
    const int a = static_cast<int>(one.shape(0));
    F.fill(0.0);

    // External columns vanish. Core columns need only Coulomb and exchange.
    for (int p = 0; p < n; ++p) {
        for (int i = 0; i < core; ++i) {
            if (p < core && p != i)
                continue;
            double f = 2 * h(p, i);
            for (int j = 0; j < core; ++j)
                f += 4 * g(p, i, j, j) - 2 * g(p, j, i, j);
            for (int u = 0; u < a; ++u)
                for (int v = 0; v < a; ++v)
                    f += one(u, v)
                         * (2 * g(p, i, core + u, core + v)
                            - g(p, core + u, i, core + v));
            F(p, i) = f;
        }
    }

    // Pack [h_eff(p,u), (pu|xy)] and [gamma(u,v), Gamma(u,v,x,y)]
    // into rows indexed by p and v. The CI solver bounds a by 14.
    const int width = casscf_row_width(a);
    for (int v = 0; v < a; ++v) {
        auto* d = density.data() + v * width;
        for (int u = 0; u < a; ++u) {
            d[u] = one(u, v);
            std::copy_n(&two(u, v, 0, 0), a * a, d + a + u * a * a);
        }
    }
    for (int p = 0; p < n; ++p) {
        auto* row = integrals.data() + p * width;
        for (int u = 0; u < a; ++u) {
            const int U = core + u;
            row[u] = h(p, U);
            for (int i = 0; i < core; ++i)
                row[u] += 2 * g(p, U, i, i) - g(p, i, U, i);
            for (int x = 0; x < a; ++x)
                std::copy_n(&g(p, U, core + x, core), a,
                            row + a + (u * a + x) * a);
        }
    }

    // BLAS sees row-major F as F^T. Write only core-active and
    // external-active blocks. Within the active block only F_vv is used.
    auto block = [&](int start, int rows) {
        if (rows > 0)
            linalg::internal::gemm('T', 'N', a, rows, width, 1.0,
                                   density.data(), width,
                                   integrals.data() + start * width, width, 0.0,
                                   &F(start, core), n);
    };
    block(0, core);
    block(core + a, n - core - a);
    for (int v = 0; v < a; ++v) {
        const int V = core + v;
        const double* d = density.data() + v * width;
        F(V, V) =
            std::inner_product(d, d + width, integrals.data() + V * width, 0.0);
    }
}

void internal::casscf_core_active_curvature(const xt::xtensor<double, 2>& h_mo,
                                            const xt::xtensor<double, 4>& g,
                                            const xt::xtensor<double, 2>& act1,
                                            const xt::xtensor<double, 4>& act2,
                                            const xt::xtensor<double, 2>& F,
                                            int ncore,
                                            xt::xtensor<double, 2>& curvature) {
    const int ncas = static_cast<int>(act1.shape(0));
    for (int i = 0; i < ncore; ++i) {
        double bii = h_mo(i, i);
        for (int j = 0; j < ncore; ++j)
            bii += 2 * g(i, i, j, j) - g(i, j, i, j);
        for (int t = 0; t < ncas; ++t) {
            const int q = ncore + t;
            // Half the fixed-CI second derivative of the energy under
            // C_i' = C_q, C_q' = -C_i, from differentiating F_qi-F_iq.
            double d = -F(i, i) - F(q, q) + 2 * h_mo(q, q) + act1(t, t) * bii
                       + 2 * (3 * g(i, q, i, q) - g(i, i, q, q));
            for (int j = 0; j < ncore; ++j)
                d += 4 * g(q, q, j, j) - 2 * g(q, j, q, j);
            for (int u = 0; u < ncas; ++u) {
                const int U = ncore + u;
                d -= 2 * act1(t, u) * (3 * g(i, q, i, U) - g(i, i, q, U));
                for (int v = 0; v < ncas; ++v) {
                    const int V = ncore + v;
                    d +=
                        act1(u, v) * (2 * g(q, q, U, V) - g(q, U, q, V))
                        + act2(t, t, u, v) * g(i, i, U, V)
                        + (act2(t, u, t, v) + act2(t, u, v, t)) * g(i, U, i, V);
                }
            }
            curvature(i, t) = 2 * d;
        }
    }
}

namespace {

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

    const auto& coefficients = det.coefficients(Spin::alpha);
    n_mo = static_cast<int>(coefficients.shape(1));
    const int n_alpha = det.n_electrons(Spin::alpha);
    n_act = nelecas / 2;
    ncore = n_alpha - n_act;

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
    if (ncas > n_mo - ncore) {
        throw std::invalid_argument(
            "casscf_energy: ncas=" + std::to_string(ncas)
            + " exceeds n_mo - ncore=" + std::to_string(n_mo - ncore));
    }
    ci_dimension(ncas, n_act, n_act);
    C = coefficients;
    const int nvirt = n_mo - ncore - ncas;
    const auto a = static_cast<std::size_t>(ncas);
    const auto core = static_cast<std::size_t>(ncore);

    // Non-redundant orbital pairs: core–active, active–virtual, core–virtual.
    pairs.reserve(core * a + (a + core) * nvirt);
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
    if (pairs.empty())
        return;

    const auto m = pairs.size();
    const auto width = internal::casscf_row_width(ncas);
    act1.resize({a, a});
    act2.resize({a, a, a, a});
    F.resize({n, n});
    curvature.resize({core, a});
    integrals.resize(n * width);
    density.resize(a * width);
    accepted_C.resize(C.shape());
    inverse_hessian = xt::zeros<double>({m, m});
    grad.resize(m);
    previous_gradient.resize(m);
    step.resize(m);
    y.resize(m);
    by.resize(m);
}

void CasscfCycle::rotate() {
    if (!have_step)
        return;
    C = xt::linalg::dot(accepted_C, exp_antisymmetric(K));
    have_step = false;
}

void CasscfCycle::casci() {
    h_mo = mo_hcore(ints.Hcore, C, n_mo);
    g_mo = ao2mo_full(ints.ERI, C, n_mo);

    // Frozen-core energy (closed-shell).
    double e_core = ints.V_nuc;
    for (int i = 0; i < ncore; ++i) {
        e_core += 2.0 * h_mo(i, i);
        for (int j = 0; j < ncore; ++j)
            e_core += 2.0 * g_mo(i, i, j, j) - g_mo(i, j, j, i);
    }

    // Effective active Hamiltonian.
    const std::size_t na = static_cast<std::size_t>(ncas);
    xt::xtensor<double, 2> h_eff = xt::zeros<double>({na, na});
    xt::xtensor<double, 4> g_act = xt::zeros<double>({na, na, na, na});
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

    ci = dense_ci_solve(h_eff, g_act, e_core, n_act, n_act);
    e_cas = ci.energy;
}

void CasscfCycle::gradient() {
    // No non-redundant rotations ⇒ the orbital gradient is identically zero
    // and CASSCF ≡ CASCI. Do not invent a step.
    if (pairs.empty()) {
        gmax = 0.0;
        have_step = false;
        return;
    }

    make_rdm12(ci, ncas, act1, act2);

    internal::casscf_fock(h_mo, g_mo, act1, act2, ncore, integrals, density, F);
    const auto occupation = [&](int p) {
        if (p < ncore)
            return 2.0;
        return p < ncore + ncas ? act1(p - ncore, p - ncore) : 0.0;
    };

    gmax = 0.0;
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        const int p = pairs[k].first;
        const int q = pairs[k].second;
        // grad = 2(F_pq − F_qp). dE/dκ = −grad for κ = K_qp.
        grad[k] = 2.0 * (F(p, q) - F(q, p));
        gmax = std::max(gmax, std::abs(grad[k]));
    }

    // K(q,p) is the displacement and grad is the negative derivative.
    // Retry uphill steps from the last accepted orbitals. Keep each trial
    // visible to the driver's macroiteration budget. Ignore energy changes
    // at roundoff, where only the gradient resolves progress.
    const auto m = pairs.size();
    if (have_accepted
        && e_cas > accepted_energy
                       + 64 * std::numeric_limits<double>::epsilon()
                             * std::max(1.0, std::abs(accepted_energy))) {
        K *= 0.5;
        have_step = true;
        return;
    }
    std::size_t unstable = m;
    if (!have_accepted) {
        // Compare the strongest first-order coupling in the augmented
        // Hessian with negative core-active curvature at the RHF seed.
        // Symmetry can make the derivative of a downhill rotation zero.
        double lowest = -gmax;
        internal::casscf_core_active_curvature(h_mo, g_mo, act1, act2, F, ncore,
                                               curvature);
        for (std::size_t k = 0; k < curvature.size(); ++k) {
            if (curvature.data()[k] < lowest) {
                lowest = curvature.data()[k];
                unstable = k;
            }
        }
        for (std::size_t k = 0; k < m; ++k) {
            const auto [p, q] = pairs[k];
            const double h =
                2 * (F(q, q) - F(p, p)) * (occupation(p) - occupation(q));
            inverse_hessian(k, k) = 1 / std::max(0.1, std::abs(h));
        }
    } else {
        // Inverse BFGS in the moving MO basis. Positive secant curvature
        // preserves a descent direction even for nearly filled active MOs.
        for (std::size_t k = 0; k < m; ++k) {
            const auto [p, q] = pairs[k];
            step[k] = K(q, p);
            y[k] = previous_gradient[k] - grad[k];
        }
        const double sy =
            std::inner_product(step.begin(), step.end(), y.begin(), 0.0);
        const double ss =
            std::inner_product(step.begin(), step.end(), step.begin(), 0.0);
        const double yy =
            std::inner_product(y.begin(), y.end(), y.begin(), 0.0);
        if (sy > std::sqrt(std::numeric_limits<double>::epsilon() * ss * yy)) {
            for (std::size_t k = 0; k < m; ++k)
                by[k] = std::inner_product(y.begin(), y.end(),
                                           &inverse_hessian(k, 0), 0.0);
            const double scale =
                1
                + std::inner_product(y.begin(), y.end(), by.begin(), 0.0) / sy;
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t j = 0; j < m; ++j)
                    inverse_hessian(i, j) +=
                        (scale * step[i] * step[j] - by[i] * step[j]
                         - step[i] * by[j])
                        / sy;
        }
    }
    double largest = 0;
    for (std::size_t k = 0; k < m; ++k) {
        const auto [p, q] = pairs[k];
        const double kap = std::inner_product(grad.begin(), grad.end(),
                                              &inverse_hessian(k, 0), 0.0);
        largest = std::max(largest, std::abs(kap));
        K(q, p) = kap;
        K(p, q) = -kap;
    }
    if (unstable != m) {
        const auto [i, q] = pairs[unstable];
        K.fill(0);
        K(q, i) = std::copysign(0.5, grad[unstable]);
        K(i, q) = -K(q, i);
    } else if (largest > 0.5)
        K *= 0.5 / largest;
    std::copy_n(C.data(), C.size(), accepted_C.data());
    accepted_energy = e_cas;
    previous_gradient.swap(grad);
    have_accepted = true;
    have_step = true;
}

CASSCFResult casscf_energy(const internal::IntegralView& ints,
                           const SlaterDeterminant& det, double e_scf_ha,
                           int ncas, int nelecas, double orb_tol,
                           int max_macro) {
    // Integral-level entry used by SC-NEVPT2. The product loop is
    // `CASSCF::run` (`Driver<mc::Phase>`). This walk only records whether
    // the same residual the Criterion judges fell under `orb_tol`.
    CasscfCycle cycle(ints, det, e_scf_ha, ncas, nelecas);
    int executed = 0;
    for (int it = 0; it < max_macro; ++it) {
        cycle.rotate();
        cycle.casci();
        cycle.gradient();
        ++executed;
        if (cycle.residual() < orb_tol)
            break;
    }
    const bool met = executed > 0 && cycle.residual() < orb_tol;
    return CASSCFResult{cycle.e_cas, cycle.e_cas - e_scf_ha,
                        ncas,        nelecas,
                        cycle.ncore, executed,
                        met};
}

} // namespace scf
} // namespace cpu
} // namespace ATV
