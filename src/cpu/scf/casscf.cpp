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

#include <xtensor/containers/xtensor.hpp>

namespace ATV {
namespace cpu {
namespace scf {

namespace {

/// @brief Embed active RDMs into full MO space with closed-shell frozen core.
void embed_rdms(int ncore, int ncas, const xt::xtensor<double, 2>& act1,
                const xt::xtensor<double, 4>& act2, xt::xtensor<double, 2>& g1,
                xt::xtensor<double, 4>& g2) {
    g1.fill(0);
    g2.fill(0);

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

void generalized_fock(const xt::xtensor<double, 2>& h,
                      const xt::xtensor<double, 4>& ijkp,
                      const xt::xtensor<double, 2>& rdm1,
                      const xt::xtensor<double, 4>& rdm2,
                      xt::xtensor<double, 2>& F) {
    const int n = static_cast<int>(h.shape(0));
    F.fill(0);
    const int m = static_cast<int>(rdm2.shape(0));
    for (int p = 0; p < n; ++p) {
        for (int q = 0; q < m; ++q) {
            double f = 0.0;
            for (int r = 0; r < m; ++r)
                f += h(p, r) * rdm1(r, q);
            F(p, q) = f;
        }
    }
    // (pr|st) is contiguous in p. Each nonzero density element
    // contributes a whole column without transposing the ERI tensor.
    for (int r = 0; r < m; ++r)
        for (int q = 0; q < m; ++q)
            for (int s = 0; s < m; ++s)
                for (int t = 0; t < m; ++t) {
                    const double weight = rdm2(r, q, s, t);
                    if (weight == 0.0)
                        continue;
                    for (int p = 0; p < n; ++p)
                        F(p, q) += ijkp(s, t, r, p) * weight;
                }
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
                         int ncas_in, int nelecas_in,
                         std::span<const double> packed)
    : ints(view), e_scf(e_scf_ha), ncas(ncas_in), nelecas(nelecas_in) {
    using Spin = SlaterDeterminant::Spin;
    packed_eri = packed;
    if (packed.empty() && ints.ERI.size() == 0) {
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

    ci.prepare(ncas, n_act, n_act);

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
    const auto width = packed.empty() ? ao * ao : ao * (ao + 1) / 2;
    if ((packed.empty() ? ints.ERI.shape() != std::array{ao, ao, ao, ao}
                        : packed.size() != ao * ao * width)
        || n > ao || ints.Hcore.shape() != std::array{ao, ao})
        throw std::invalid_argument("CASSCF: inconsistent AO dimensions");
    first.resize(m * ao * width);
    second.resize(m * ao * ao + (packed.empty() ? 0 : m * width));
    third.resize(m * m * m * ao);
    ijkp.resize({m, m, m, n});
    h_eff.resize({na, na});
    g_act.resize({na, na, na, na});
    if (!pairs.empty()) {
        active_density.resize({na, na});
        active_pair_density.resize({na, na, na, na});
        density.resize({n, n});
        pair_density.resize({m, m, m, m});
        fock.resize({n, n});
    }
}

void CasscfCycle::rotate() {
    if (!have_step)
        return;
    // Scaled Taylor series for exp(K). CASCI overwrites these buffers
    // next. Both ERI intermediates fit at least ao x n_mo (ao >= n_mo).
    using linalg::internal::gemm;
    const int n = n_mo, ao = static_cast<int>(C.shape(0));
    const auto size = K.size();
    double norm2 = 0;
    for (double x : K)
        norm2 += x * x;
    int scale = 0;
    for (double norm = std::sqrt(norm2); norm > 0.25 && scale < 60; norm *= 0.5)
        ++scale;
    double* term = first.data();
    double* next = second.data();
    double* rotation = h_mo.data();
    h_mo.fill(0);
    for (int i = 0; i < n; ++i)
        h_mo(i, i) = 1;
    std::copy_n(rotation, size, term);
    for (int k = 1; k <= 30; ++k) {
        gemm('N', 'N', n, n, n, std::ldexp(1.0, -scale), K.data(), n, term, n,
             0, next, n);
        double largest = 0;
        for (std::size_t i = 0; i < size; ++i) {
            next[i] /= k;
            rotation[i] += next[i];
            largest = std::max(largest, std::abs(next[i]));
        }
        std::swap(term, next);
        if (largest < 1e-17)
            break;
    }
    for (int k = 0; k < scale; ++k) {
        gemm('N', 'N', n, n, n, 1, rotation, n, rotation, n, 0, next, n);
        std::swap(rotation, next);
    }
    gemm('N', 'N', n, ao, n, 1, rotation, n, C.data(), n, 0, term, n);
    std::copy_n(term, C.size(), C.data());
    have_step = false;
}

void CasscfCycle::unpack_pairs(const double* source, double* dest,
                               std::size_t rows) const {
    const auto n = C.shape(0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t c = 0; c < n; ++c)
            for (std::size_t d = 0; d <= c; ++d)
                dest[c * n + d] = dest[d * n + c] = *source++;
        dest += n * n;
    }
}

void CasscfCycle::casci() {
    // The CI and generalized Fock use (pk|ij) with only p unrestricted.
    // Contract three leading AO indices into the core + active block,
    // then leave the full MO index contiguous for the last product.
    using linalg::internal::gemm;
    const int n = static_cast<int>(C.shape(0)), m = ncore + ncas;
    const int width = packed_eri.empty() ? n * n : n * (n + 1) / 2;
    const int cube = n * width;
    // Row-major C and Hcore appear transposed to column-major BLAS.
    // The first ERI buffer also fits the n x n_mo one-body intermediate.
    gemm('N', 'N', n_mo, n, n, 1, C.data(), n_mo, ints.Hcore.data(), n, 0,
         first.data(), n_mo);
    gemm('N', 'T', n_mo, n_mo, n, 1, first.data(), n_mo, C.data(), n_mo, 0,
         h_mo.data(), n_mo);
    gemm('N', 'T', cube, m, n, 1,
         packed_eri.empty() ? ints.ERI.data() : packed_eri.data(), cube,
         C.data(), n_mo, 0, first.data(), cube);
    for (int i = 0; i < m; ++i) {
        auto* half = second.data() + (packed_eri.empty() ? 0 : m * n * n);
        gemm('N', 'T', width, m, n, 1,
             first.data() + static_cast<std::size_t>(i) * cube, width, C.data(),
             n_mo, 0, half, width);
        if (!packed_eri.empty())
            unpack_pairs(half, second.data(), m);
        for (int j = 0; j < m; ++j)
            gemm('N', 'T', n, m, n, 1, second.data() + j * n * n, n, C.data(),
                 n_mo, 0,
                 third.data() + (static_cast<std::size_t>(i) * m + j) * m * n,
                 n);
    }
    gemm('N', 'N', n_mo, m * m * m, n, 1, C.data(), n_mo, third.data(), n, 0,
         ijkp.data(), n_mo);
    const auto g_mo = xt::transpose(ijkp, {3, 2, 0, 1});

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

    ci.assemble(h_eff, g_act, e_core);
    ci.diagonalize();
    e_cas = ci.ground.energy;
}

void CasscfCycle::gradient() {
    // No non-redundant rotations ⇒ the orbital gradient is identically zero
    // and CASSCF ≡ CASCI. Do not invent a step.
    if (pairs.empty()) {
        gmax = 0.0;
        have_step = false;
        return;
    }

    make_rdm12(ci.ground, ncas, active_density, active_pair_density);
    embed_rdms(ncore, ncas, active_density, active_pair_density, density,
               pair_density);
    generalized_fock(h_mo, ijkp, density, pair_density, fock);

    gmax = 0.0;
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        const int p = pairs[k].first;
        const int q = pairs[k].second;
        // grad = 2(F_pq − F_qp). dE/dκ = −grad for κ = K_qp.
        grad[k] = 2.0 * (fock(p, q) - fock(q, p));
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
    K.fill(0);
    for (std::size_t k = 0; k < pairs.size(); ++k) {
        const int p = pairs[k].first;
        const int q = pairs[k].second;
        const double H = approx_hess(fock, density, p, q);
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

void internal::CasscfBfgs::update(CasscfCycle& cycle) {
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
