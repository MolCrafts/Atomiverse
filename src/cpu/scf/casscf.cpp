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
#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/casscf_pack.h"

#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "internal/exact_jk_contraction.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

extern "C" void dsyevd_(const char*, const char*, const int*, double*,
                        const int*, double*, double*, const int*, int*,
                        const int*, int*);

namespace ATV {
namespace cpu {
namespace scf {

internal::CasscfIntegrals::CasscfIntegrals(const xt::xtensor<double, 4>& ao,
                                           int orbitals, int active,
                                           const ExactJK* cache,
                                           std::size_t nao) {
    const auto n = cache ? nao : ao.shape(0),
               m = static_cast<std::size_t>(orbitals),
               a = static_cast<std::size_t>(active);
    if (!n || (!cache && ao.shape() != std::array{n, n, n, n}) || !m || m > n
        || !a || a > m || a > 14)
        throw std::invalid_argument("CASSCF: inconsistent integral dimensions");
    if (n > std::numeric_limits<int>::max() / a / a)
        throw std::overflow_error(
            "CASSCF: integral blocks exceed BLAS dimensions");
    inactive.resize({m, m});
    projected.resize({n, m});
    density.resize({n, n});
    potential.resize({n, n});
    j.resize({n, n, a, a});
    k.resize({n, n, a, a});
    half.resize({m, n, a, a});
    coulomb.resize({m, m, a, a});
    exchange.resize({m, m, a, a});
    // Expand each canonical pair once, before any rotations. Both orders
    // share its storage. Discard only rows that are identically zero.
    if (cache) {
        const auto pairs = n * (n + 1) / 2;
        if (cache->cache_bytes() != pairs * (pairs + 1) / 2 * sizeof(double))
            throw std::invalid_argument("CASSCF: cache dimension mismatch");
        rows.resize(pairs);
#pragma omp parallel
        {
            std::vector<double> scratch(n * n);
#pragma omp for schedule(static)
            for (std::size_t pair = 0; pair < pairs; ++pair) {
                cache->unpack_coulomb_cache_row(pair, scratch.data());
                if (std::any_of(scratch.begin(), scratch.end(),
                                [](double x) { return x != 0; }))
                    rows[pair] = scratch;
            }
        }
    }
    partners.resize(n);
#pragma omp parallel for schedule(static)
    for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
            if (cache) {
                const auto& row = rows[exact_jk_detail::pair_index(mu, nu)];
                if (!row.empty())
                    partners[mu].emplace_back(nu, row.data());
            } else {
                const double* row = &ao(mu, nu, 0, 0);
                if (std::any_of(row, row + n * n,
                                [](double x) { return x != 0; }))
                    partners[mu].emplace_back(nu, row);
            }
        }
}

void internal::CasscfIntegrals::transform(const xt::xtensor<double, 2>& h,
                                          const xt::xtensor<double, 2>& C,
                                          int core) {
    using linalg::internal::gemm;
    const int n = density.shape(0), m = coulomb.shape(0), a = coulomb.shape(2);
    if (C.shape(0) != density.shape(0) || C.shape(1) != coulomb.shape(0)
        || h.shape() != density.shape() || core < 0 || core > m - a)
        throw std::invalid_argument(
            "CASSCF: inconsistent coefficient or core dimensions");
    // D = C_core C_core^T. BLAS views row-major buffers as transposes.
    if (core)
        gemm('T', 'N', n, n, core, 1, C.data(), m, C.data(), m, 0,
             density.data(), n);
    else
        density.fill(0);
    std::copy_n(h.data(), h.size(), potential.data());
    j.fill(0);
    k.fill(0);
    // Share the sigma -> v projection between Coulomb and exchange.
    // Each worker owns complete output rows for one leading AO.
#pragma omp parallel for schedule(static)
    for (int mu = 0; mu < n; ++mu) {
        for (const auto& [nu, block] : partners[mu]) {
            double direct = 0;
            for (int r = 0; r < n; ++r) {
                std::array<double, 14>
                    projected{}; // ci_dimension active-space cap
                double exch = 0;
                const double* row = block + r * n;
                for (int s = 0; s < n; ++s) {
                    const double x = row[s];
                    if (x == 0)
                        continue;
                    direct += x * density(r, s);
                    exch += x * density(nu, s);
                    for (int v = 0; v < a; ++v)
                        projected[v] += x * C(s, core + v);
                }
                potential(mu, r) -= exch;
                for (int u = 0; u < a; ++u) {
                    const double cr = C(r, core + u), cn = C(nu, core + u);
                    for (int v = 0; v < a; ++v) {
                        j(mu, nu, u, v) += cr * projected[v];
                        k(mu, r, u, v) += cn * projected[v];
                    }
                }
            }
            potential(mu, nu) += 2 * direct;
        }
    }
    // C^T potential C, then reuse the rectangular intermediate for h C_core.
    gemm('N', 'N', m, n, n, 1, C.data(), m, potential.data(), n, 0,
         projected.data(), m);
    gemm('N', 'T', m, m, n, 1, projected.data(), m, C.data(), m, 0,
         inactive.data(), m);
    bare_core_trace = 0;
    if (core) {
        gemm('N', 'N', core, n, n, 1, C.data(), m, h.data(), n, 0,
             projected.data(), m);
        for (int i = 0; i < core; ++i)
            for (int mu = 0; mu < n; ++mu)
                bare_core_trace += C(mu, i) * projected(mu, i);
    }
    // Leave the active pair contiguous through both remaining rotations.
    auto rotate = [&](const auto& block, auto& result) {
        gemm('N', 'T', n * a * a, m, n, 1, block.data(), n * a * a, C.data(), m,
             0, half.data(), n * a * a);
        for (int p = 0; p < m; ++p)
            gemm('N', 'T', a * a, m, n, 1, &half(p, 0, 0, 0), a * a, C.data(),
                 m, 0, &result(p, 0, 0, 0), a * a);
    };
    rotate(j, coulomb);
    rotate(k, exchange);
}

void internal::casscf_fock(const CasscfIntegrals& mo,
                           const xt::xtensor<double, 2>& one,
                           const xt::xtensor<double, 4>& two, int core,
                           std::span<double> integrals,
                           std::span<double> density,
                           xt::xtensor<double, 2>& F) {
    const int n = static_cast<int>(mo.inactive.shape(0));
    const int a = static_cast<int>(one.shape(0));
    F.fill(0.0);

    // External columns vanish. Core columns need only Coulomb and exchange.
    for (int p = 0; p < n; ++p) {
        for (int i = 0; i < core; ++i) {
            if (p < core && p != i)
                continue;
            double f = 2 * mo.inactive(p, i);
            for (int u = 0; u < a; ++u)
                for (int v = 0; v < a; ++v)
                    f += one(u, v)
                         * (2 * mo.coulomb(p, i, u, v)
                            - mo.exchange(p, i, u, v));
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
            row[u] = mo.inactive(p, U);
            std::copy_n(&mo.coulomb(p, U, 0, 0), a * a, row + a + u * a * a);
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

void internal::casscf_core_active_curvature(const CasscfIntegrals& mo,
                                            const xt::xtensor<double, 2>& act1,
                                            const xt::xtensor<double, 4>& act2,
                                            const xt::xtensor<double, 2>& F,
                                            int ncore,
                                            xt::xtensor<double, 2>& curvature) {
    const int ncas = static_cast<int>(act1.shape(0));
    for (int i = 0; i < ncore; ++i) {
        const double bii = mo.inactive(i, i);
        for (int t = 0; t < ncas; ++t) {
            const int q = ncore + t;
            // Half the fixed-CI second derivative of the energy under
            // C_i' = C_q, C_q' = -C_i, from differentiating F_qi-F_iq.
            double d =
                -F(i, i) - F(q, q) + 2 * mo.inactive(q, q) + act1(t, t) * bii
                + 2 * (3 * mo.exchange(i, i, t, t) - mo.coulomb(i, i, t, t));
            for (int u = 0; u < ncas; ++u) {
                d -= 2 * act1(t, u)
                     * (3 * mo.exchange(i, i, t, u) - mo.coulomb(i, i, t, u));
                for (int v = 0; v < ncas; ++v)
                    d += act1(u, v)
                             * (2 * mo.coulomb(q, q, u, v)
                                - mo.exchange(q, q, u, v))
                         + act2(t, t, u, v) * mo.coulomb(i, i, u, v)
                         + (act2(t, u, t, v) + act2(t, u, v, t))
                               * mo.exchange(i, i, u, v);
            }
            curvature(i, t) = 2 * d;
        }
    }
}

CasscfCycle::CasscfCycle(const internal::IntegralView& view,
                         const SlaterDeterminant& det, double e_scf_ha,
                         int ncas_in, int nelecas_in,
                         const internal::ExactJK* cache)
    : ints(view), e_scf(e_scf_ha), ncas(ncas_in), nelecas(nelecas_in) {
    using Spin = SlaterDeterminant::Spin;
    if (!cache && ints.ERI.size() == 0) {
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
    const int nd = ci_dimension(ncas, n_act, n_act);
    ci.alphas = enumerate_strings(ncas, n_act);
    ci.betas = ci.alphas;
    ci.c.resize({nd});
    hci.resize({nd, nd});
    h_eff.resize({ncas, ncas});
    g_act.resize({ncas, ncas, ncas, ncas});
    if (nd > 1) {
        eigenvalues.resize(nd);
        const int query = -1;
        double size;
        int isize, info;
        dsyevd_("V", "L", &nd, hci.data(), &nd, eigenvalues.data(), &size,
                &query, &isize, &query, &info);
        if (info != 0)
            throw std::runtime_error("CASSCF: CI workspace query failed");
        work.resize(static_cast<int>(size));
        iwork.resize(isize);
    }
    C = coefficients;
    mo.emplace(ints.ERI, n_mo, ncas, cache, ints.n_basis);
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
    rotation.resize({n, n});
    term.resize({n, n});
    product.resize({n, n});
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
    using linalg::internal::gemm;
    // Scaled Taylor series for exp(K). Keep K intact for backtracking.
    const int m = n_mo;
    double norm = std::sqrt(
        std::inner_product(K.data(), K.data() + K.size(), K.data(), 0.0));
    int squares = 0;
    while (norm > 0.25 && squares < 60) {
        norm *= 0.5;
        ++squares;
    }
    const double scale = std::ldexp(1.0, -squares);
    rotation.fill(0);
    term.fill(0);
    for (int i = 0; i < m; ++i)
        rotation(i, i) = term(i, i) = 1;
    for (int k = 1; k <= 30; ++k) {
        gemm('N', 'N', m, m, m, scale / k, K.data(), m, term.data(), m, 0,
             product.data(), m);
        std::swap(product, term);
        double largest = 0;
        for (std::size_t i = 0; i < term.size(); ++i) {
            rotation.data()[i] += term.data()[i];
            largest = std::max(largest, std::abs(term.data()[i]));
        }
        if (largest < 1e-17)
            break;
    }
    for (int k = 0; k < squares; ++k) {
        gemm('N', 'N', m, m, m, 1, rotation.data(), m, rotation.data(), m, 0,
             product.data(), m);
        std::swap(rotation, product);
    }
    gemm('N', 'N', m, C.shape(0), m, 1, rotation.data(), m, accepted_C.data(),
         m, 0, C.data(), m);
    have_step = false;
}

void CasscfCycle::casci() {
    mo->transform(ints.Hcore, C, ncore);
    double e_core = ints.V_nuc + mo->bare_core_trace;
    for (int i = 0; i < ncore; ++i)
        e_core += mo->inactive(i, i);

    // Effective active Hamiltonian.
    const std::size_t na = static_cast<std::size_t>(ncas);

    for (int u = 0; u < ncas; ++u) {
        const int U = ncore + u;
        for (int v = 0; v < ncas; ++v) {
            const int V = ncore + v;
            h_eff(u, v) = mo->inactive(U, V);
            std::copy_n(&mo->coulomb(U, V, 0, 0), na * na, &g_act(u, v, 0, 0));
        }
    }
    internal::ci_matrix(ci.alphas, ci.betas, h_eff, g_act, e_core, hci);
    const int nd = ci.c.size();
    if (nd == 1) {
        ci.energy = hci(0, 0);
        ci.c(0) = 1;
    } else {
        const int lwork = work.size(), liwork = iwork.size();
        int info;
        dsyevd_("V", "L", &nd, hci.data(), &nd, eigenvalues.data(), work.data(),
                &lwork, iwork.data(), &liwork, &info);
        if (info != 0)
            throw std::runtime_error("CASSCF: CI diagonalization failed");
        ci.energy = eigenvalues.front();
        // LAPACK returns the lowest eigenvector in the first column.
        std::copy_n(hci.data(), nd, ci.c.data());
    }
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

    internal::casscf_fock(*mo, act1, act2, ncore, integrals, density, F);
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
        internal::casscf_core_active_curvature(*mo, act1, act2, F, ncore,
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
