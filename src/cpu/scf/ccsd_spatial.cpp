/// @file cpu/scf/ccsd_spatial.cpp
/// @brief Closed-shell spatial-orbital CCSD (Hirata / Scuseria–Janssen–Schaefer).
///
/// One amplitude iteration, not the loop. `CcsdSpatialCycle::update` evaluates
/// Hirata et al., J. Chem. Phys. 120, 2581 (2004) Eqs. 35–36. `cc2` selects the
/// CC2 doubles residual; singles stay full CCSD. The DIIS step is the mix
/// stage; nothing here decides convergence. The product loops are
/// `cpu::scf::CCSD` and `cpu::scf::CC2` (`Driver<cc::Phase>`).

#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <omp.h>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/cc_diis.h"

namespace ATV::cpu::scf
{

CcsdSpatialCycle::CcsdSpatialCycle(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
                                   int diis_history, bool cc2_on, int frozen, std::optional<double> pno_threshold)
{
    using Spin = SlaterDeterminant::Spin;
    if (!std::isfinite(e_scf_ha))
        throw std::invalid_argument("ccsd_energy_spatial: nonfinite reference energy.");
    e_scf = e_scf_ha;
    if (diis_history > 0)
        diis.emplace(diis_history);
    cc2 = cc2_on;
    trivial = false;
    e_corr = 0.0;
    dt1 = 0.0;
    dt2 = 0.0;
    if (ints.ERI.size() == 0)
    {
        throw std::invalid_argument("ccsd_energy_spatial: ERI is not materialized; need "
                                    "compute_eri=true.");
    }
    if (det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
    {
        throw std::invalid_argument("ccsd_energy_spatial: closed-shell reference only (n_alpha must "
                                    "equal n_beta).");
    }
    if (det.generalized())
        throw std::invalid_argument("ccsd_energy_spatial: GHF (spinor) reference is not supported.");

    no = det.n_electrons(Spin::alpha);
    if (frozen < 0 || frozen >= no)
        throw std::invalid_argument("CCSD: frozen must leave at least one occupied orbital");
    no -= frozen;
    const auto& coeff = det.coefficients(Spin::alpha);
    const xt::xtensor<double, 2> C = xt::view(coeff, xt::all(), xt::range(frozen, coeff.shape(1)));
    const int n_mo = static_cast<int>(C.shape(1));
    nv = n_mo - no;
    if (nv <= 0)
    {
        // No virtuals → no excitations → zero correlation (e.g. He/STO-3G).
        if (pno_threshold)
        {
            const auto occupied = static_cast<std::size_t>(no);
            t2.resize({occupied, occupied, 0, 0});
            domains_.emplace(t2, *pno_threshold);
            first_residual_ = projected_residual_;
        }
        trivial = true;
        return;
    }

    eri = ao2mo_full(ints.ERI, C, n_mo);
    const xt::xtensor<double, 1>& eps = det.orbital_energies(Spin::alpha);
    No = static_cast<std::size_t>(no);
    Nv = static_cast<std::size_t>(nv);

    std::vector<double> eo(No);
    std::vector<double> ev(Nv);
    for (int i = 0; i < no; ++i)
        eo[i] = eps(frozen + i);
    for (int a = 0; a < nv; ++a)
        ev[a] = eps(frozen + no + a);

    eia = xt::zeros<double>({No, Nv});
    for (int i = 0; i < no; ++i)
    {
        for (int a = 0; a < nv; ++a)
        {
            const double d = eo[static_cast<std::size_t>(i)] - ev[static_cast<std::size_t>(a)];
            if (d >= 0.0)
            {
                throw std::invalid_argument("ccsd_energy_spatial: non-negative T1 denominator; "
                                            "reference is degenerate or non-aufbau.");
            }
            eia(i, a) = d;
        }
    }
    eijab = xt::zeros<double>({No, No, Nv, Nv});
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                    eijab(i, j, a, b) = eia(i, a) + eia(j, b);
            }
        }
    }

    // Amplitudes. Initial guess: t1 = 0, t2_ijab = (ia|jb)/D_ijab (MP2).
    // fock_ov = 0 on canonical HF.
    t1 = xt::zeros<double>({No, Nv});
    t2 = xt::zeros<double>({No, No, Nv, Nv});
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                    t2(i, j, a, b) = OVOV(i, a, j, b) / eijab(i, j, a, b);
            }
        }
    }

    if (pno_threshold)
    {
        domains_.emplace(t2, *pno_threshold);
        domains_->project(t2);
    }
    allocate_residuals();
}

void CcsdSpatialCycle::allocate_residuals()
{
    // Pack spin-adapted ERIs once. The free MO p covers both the
    // Fock correction and the three-index terms of the T1 residual.
    const auto n = No + Nv;
    direct_exchange_kcd.resize({n, No, Nv, Nv});
    direct_exchange_kld.resize({n, No, No, Nv});
    occupied_product.resize({No, n});
    virtual_product.resize({Nv, n});
#pragma omp parallel for
    for (int p = 0; p < no + nv; ++p)
    {
        for (int k = 0; k < no; ++k)
        {
            for (int c = 0; c < nv; ++c)
            {
                for (int d = 0; d < nv; ++d)
                    direct_exchange_kcd(p, k, c, d) = 2. * eri(k, no + d, p, no + c) - eri(k, no + c, p, no + d);
            }
            for (int l = 0; l < no; ++l)
            {
                for (int d = 0; d < nv; ++d)
                    direct_exchange_kld(p, k, l, d) = 2. * eri(l, no + d, k, p) - eri(k, no + d, l, p);
            }
        }
    }
    fvv_.resize({Nv, Nv});
    foo_.resize({No, No});
    fov_.resize({No, Nv});
    t1new.resize(t1.shape());
    t2new.resize(t2.shape());
    if (cc2)
    {
        const auto workers = std::min(n, static_cast<std::size_t>(omp_get_max_threads()));
        virtual_panel.resize({workers, n, Nv});
        occupied_panel.resize({workers, n, No * Nv});
        pajb.resize({n, Nv, No, Nv});
        iajb.resize({No, Nv, No, Nv});
    }
    else
    {
        const auto workers = std::min(Nv, static_cast<std::size_t>(omp_get_max_threads()));
        virtual_panel.resize({workers, No, Nv});
        woooo_.resize({No, No, No, No});
        wvvvv_.resize({Nv, Nv, Nv, Nv});
        a_.resize({No, Nv, Nv, Nv});
        b_.resize({No, No, Nv, No});
        singles_.resize(t2.shape());
        for (auto* block : {&w_, &v_, &ring_, &exchange_, &t_, &x_, &dressed_})
            block->resize({No, Nv, No, Nv});
    }

    const std::size_t nflat = No * Nv + No * No * Nv * Nv;
    amp.assign(nflat, 0.0);
    err.assign(nflat, 0.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
void CcsdSpatialCycle::update()
{
    if (trivial)
        return;
    // ── Fock-like intermediates (fov = 0; energy on the denominators) ─
    // Fvv_bar(a,c), Foo_bar(k,i): the correlation part only (the diagonal
    // ε is moved into the amplitude denominators).
    // Before packing the increment, amp and err are free for the two
    // unfoldings of tau: (i,kcd) and (c,ikd), respectively.
    const int n = no + nv;
    const int ov = no * nv;
    const int kcd = ov * nv;
    const int kld = ov * no;
#pragma omp parallel for
    for (int i = 0; i < no; ++i)
    {
        for (int k = 0; k < no; ++k)
        {
            for (int c = 0; c < nv; ++c)
            {
                for (int d = 0; d < nv; ++d)
                {
                    const double tau = t2(i, k, c, d) + t1(i, c) * t1(k, d);
                    amp[((i * No + k) * Nv + c) * Nv + d] = tau;
                    err[((c * No + i) * No + k) * Nv + d] = tau;
                }
            }
        }
    }
    using linalg::internal::gemm;
    gemm('T', 'N', n, no, kcd, 1., direct_exchange_kcd.data(), kcd, amp.data(), kcd, 0., occupied_product.data(), n);
    gemm('T', 'N', n, nv, kld, -1., direct_exchange_kld.data(), kld, err.data(), kld, 0., virtual_product.data(), n);
    for (int a = 0; a < nv; ++a)
    {
        for (int c = 0; c < nv; ++c)
            fvv_(a, c) = virtual_product(a, no + c);
    }
    for (int k = 0; k < no; ++k)
    {
        for (int i = 0; i < no; ++i)
            foo_(k, i) = occupied_product(i, k);
    }
    for (int k = 0; k < no; ++k)
    {
        for (int c = 0; c < nv; ++c)
        {
            double s = 0.0;
            for (int l = 0; l < no; ++l)
            {
                for (int d = 0; d < nv; ++d)
                    s += 2.0 * OVOV(k, c, l, d) * t1(l, d) - OVOV(k, d, l, c) * t1(l, d);
            }
            fov_(k, c) = s;
        }
    }

    // ── T1 residual (before division) ───────────────────────────────
#pragma omp parallel for
    for (int i = 0; i < no; ++i)
    {
        for (int a = 0; a < nv; ++a)
        {
            double s = occupied_product(i, no + a) + virtual_product(a, i);
            for (int c = 0; c < nv; ++c)
                s += fvv_(a, c) * t1(i, c);
            for (int k = 0; k < no; ++k)
                s -= foo_(k, i) * t1(k, a);
            for (int k = 0; k < no; ++k)
            {
                for (int c = 0; c < nv; ++c)
                {
                    s += 2.0 * fov_(k, c) * t2(k, i, c, a) - fov_(k, c) * t2(i, k, c, a) +
                         fov_(k, c) * t1(i, c) * t1(k, a);
                }
            }
            for (int k = 0; k < no; ++k)
            {
                for (int c = 0; c < nv; ++c)
                    s += 2.0 * OVVO(k, c, a, i) * t1(k, c) - OOVV(k, i, a, c) * t1(k, c);
            }
            t1new(i, a) = s / eia(i, a);
        }
    }

    if (cc2)
    {
        update_cc2_doubles();
    }
    else
    {
        update_ccsd_doubles();
    }

    if (domains_)
    {
        double singles = 0;
        for (std::size_t k = 0; k < t1.size(); ++k)
            singles = std::max(singles, std::abs(eia.data()[k] * (t1new.data()[k] - t1.data()[k])));
        projected_residual_ = {singles, domains_->update(t2, eijab, t2new)};
        if (!first_residual_)
            first_residual_ = projected_residual_;
    }
    // Jacobi increment Δt = t_new − t. The mix stage consumes amp/err.
    std::size_t p = 0;
    const auto pack = [&](const auto& current, const auto& next) {
        double largest = 0.0;
        for (std::size_t i = 0; i < current.size(); ++i, ++p)
        {
            const double d = next.data()[i] - current.data()[i];
            // std::max would silently discard a NaN increment.
            if (!std::isfinite(d))
                throw std::invalid_argument("ccsd_energy_spatial: nonfinite amplitude update.");
            largest = std::max(largest, std::abs(d));
            amp[p] = next.data()[i];
            err[p] = d;
        }
        return largest;
    };
    dt1 = pack(t1, t1new);
    dt2 = pack(t2, t2new);
}

// For canonical RHF the CC2 doubles numerator is the single integral
// (i' a' | j' b'), i' = i + sum_c t_ic c, a' = a - sum_k t_ka k.
// Apply one index at a time to avoid both sixth-order ladder products.
void CcsdSpatialCycle::update_cc2_doubles()
{
    using linalg::internal::gemm;
    const int n = no + nv;
    const int ov = no * nv;
#pragma omp parallel for num_threads(static_cast<int>(virtual_panel.shape(0)))
    for (int p = 0; p < n; ++p)
    {
        const int thread = omp_get_thread_num();
        double* rb = &virtual_panel(thread, 0, 0);
        double* qjb = &occupied_panel(thread, 0, 0);
        for (int q = 0; q < n; ++q)
        {
            // (pq|rb') then (pq|j'b'). BLAS sees the row-major transposes.
            for (int r = 0; r < n; ++r)
                std::copy_n(&eri(p, q, r, no), nv, rb + static_cast<std::ptrdiff_t>(r) * nv);
            gemm('N', 'N', nv, n, no, -1., t1.data(), nv, &eri(p, q, 0, 0), n, 1., rb, nv);
            std::copy_n(rb, ov, qjb + static_cast<std::ptrdiff_t>(q) * ov);
            gemm('N', 'N', nv, no, nv, 1., rb + ov, nv, t1.data(), nv, 1., qjb + static_cast<std::ptrdiff_t>(q) * ov,
                 nv);
        }
        auto* ajb = &pajb(p, 0, 0, 0);
        std::copy_n(qjb + static_cast<std::ptrdiff_t>(no) * ov, nv * ov, ajb);
        gemm('N', 'T', ov, nv, no, -1., qjb, ov, t1.data(), nv, 1., ajb, ov);
    }
    const int width = nv * ov;
    std::copy_n(pajb.data(), iajb.size(), iajb.data());
    gemm('N', 'N', width, no, nv, 1., &pajb(no, 0, 0, 0), width, t1.data(), nv, 1., iajb.data(), width);
#pragma omp parallel for
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                    t2new(i, j, a, b) = iajb(i, a, j, b) / eijab(i, j, a, b);
            }
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
void CcsdSpatialCycle::update_ccsd_doubles()
{
    // Flatten adjacent index pairs. Row-major C = AB is Cᵀ = BᵀAᵀ in BLAS.
    using linalg::internal::gemm;
    const int oo = no * no;
    const int vv = nv * nv;
    const int ov = no * nv;
    // update() already packed tau in (ij,ab) order for the Fock products.
    const double* tau = amp.data();
    auto& Lvv = fvv_;
    auto& Loo = foo_;
    {
        // Lvv_bar(a,c) = Fvv_bar + 2·(kd|ac)t1 − (kc|ad)t1;
        // Loo_bar(k,i) = Foo_bar + 2·(lc|ki)t1 − (kc|li)t1.
        for (int a = 0; a < nv; ++a)
        {
            for (int c = 0; c < nv; ++c)
            {
                double s = 0.0;
                for (int k = 0; k < no; ++k)
                {
                    for (int d = 0; d < nv; ++d)
                        s += 2.0 * OVVV(k, d, a, c) * t1(k, d) - OVVV(k, c, a, d) * t1(k, d);
                }
                Lvv(a, c) += s;
            }
        }
        for (int k = 0; k < no; ++k)
        {
            for (int i = 0; i < no; ++i)
            {
                double s = 0.0;
                for (int l = 0; l < no; ++l)
                {
                    for (int c = 0; c < nv; ++c)
                        s += 2.0 * OVOO(l, c, k, i) * t1(l, c) - OVOO(k, c, l, i) * t1(l, c);
                }
                Loo(k, i) += s;
            }
        }
    }

    // ── W intermediates ─────────────────────────────────────────────
    // Woooo(k,l,i,j)
    auto& Woooo = woooo_;
#pragma omp parallel for
    for (int k = 0; k < no; ++k)
    {
        for (int l = 0; l < no; ++l)
        {
            for (int i = 0; i < no; ++i)
            {
                for (int j = 0; j < no; ++j)
                {
                    double s = OO(k, i, l, j);
                    for (int c = 0; c < nv; ++c)
                    {
                        s += OVOO(l, c, k, i) * t1(j, c);
                        s += OVOO(k, c, l, j) * t1(i, c);
                    }
                    Woooo(k, l, i, j) = s;
                }
            }
        }
    }
    {
        // W(kl,ij) += (kc|ld) τ(ij,cd).
        auto& pairs = t2new; // Free until the ladder contractions.
#pragma omp parallel for
        for (int k = 0; k < no; ++k)
        {
            for (int l = 0; l < no; ++l)
            {
                for (int c = 0; c < nv; ++c)
                {
                    for (int d = 0; d < nv; ++d)
                        pairs(k, l, c, d) = OVOV(k, c, l, d);
                }
            }
        }
        gemm('T', 'N', oo, oo, vv, 1.0, tau, vv, pairs.data(), vv, 1.0, Woooo.data(), oo);
    }

    // Ring intermediates in particle-hole pair order (ia,kc).
    auto& ring = ring_;
    auto& exchange = exchange_;
    {
        // The final GEMMs overwrite the direct and crossed integrals.
        auto& direct = ring;
        auto& crossed = exchange;
        auto& W = w_;
        auto& V = v_;
        auto& T = t_;
        auto& X = x_;
        auto& dressed = dressed_;
#pragma omp parallel for
        for (int i = 0; i < no; ++i)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int k = 0; k < no; ++k)
                {
                    for (int c = 0; c < nv; ++c)
                    {
                        W(i, a, k, c) = OVVO(k, c, a, i);
                        V(i, a, k, c) = OOVV(k, i, a, c);
                        direct(i, a, k, c) = OVOV(i, a, k, c);
                        crossed(i, a, k, c) = OVOV(i, c, k, a);
                        T(i, a, k, c) = t2(i, k, a, c);
                        X(i, a, k, c) = t2(i, k, c, a);
                        dressed(i, a, k, c) = 0.5 * t2(i, k, c, a) + t1(i, c) * t1(k, a);
                    }
                }
            }
        }
        // For each a, add t(i,d) A(kc,d). For each i, subtract t(l,a) B(kc,l).
        // Pack once per free index in the unused singles buffers. The two
        // contractions still cost O(o²v³ + o³v²), with contiguous inner sums.
        for (const bool swap : {false, true})
        {
            auto& block = swap ? V : W;
#pragma omp parallel for
            for (int a = 0; a < nv; ++a)
            {
                double* panel = a_.data() + a * No * Nv * Nv;
                for (int k = 0; k < no; ++k)
                {
                    for (int c = 0; c < nv; ++c)
                    {
                        for (int d = 0; d < nv; ++d)
                            panel[(k * Nv + c) * Nv + d] = swap ? OVVV(k, d, a, c) : OVVV(k, c, a, d);
                    }
                }
                gemm('T', 'N', ov, no, nv, 1., panel, nv, t1.data(), nv, 1., &block(0, a, 0, 0), nv * ov);
            }
#pragma omp parallel for
            for (int i = 0; i < no; ++i)
            {
                for (int k = 0; k < no; ++k)
                {
                    for (int c = 0; c < nv; ++c)
                    {
                        for (int l = 0; l < no; ++l)
                            b_(i, k, c, l) = swap ? OVOO(l, c, k, i) : OVOO(k, c, l, i);
                    }
                }
                gemm('T', 'T', ov, nv, no, -1., &b_(i, 0, 0, 0), no, t1.data(), nv, 1., &block(i, 0, 0, 0), ov);
            }
        }
        // W += T (direct - crossed/2) - dressed direct
        // V -= dressed crossed
        gemm('N', 'N', ov, ov, ov, -1.0, direct.data(), ov, dressed.data(), ov, 1.0, W.data(), ov);
        gemm('N', 'N', ov, ov, ov, -1.0, crossed.data(), ov, dressed.data(), ov, 1.0, V.data(), ov);
        for (std::size_t p = 0; p < T.size(); ++p)
        {
            direct.data()[p] -= 0.5 * crossed.data()[p];
            dressed.data()[p] = 2.0 * T.data()[p] - X.data()[p];
        }
        gemm('N', 'N', ov, ov, ov, 1.0, direct.data(), ov, T.data(), ov, 1.0, W.data(), ov);
        // The last term V X enters with a and b exchanged.
        gemm('N', 'N', ov, ov, ov, 1.0, dressed.data(), ov, W.data(), ov, 0.0, ring.data(), ov);
        gemm('N', 'N', ov, ov, ov, -1.0, T.data(), ov, V.data(), ov, 1.0, ring.data(), ov);
        gemm('N', 'N', ov, ov, ov, 1.0, X.data(), ov, V.data(), ov, 0.0, exchange.data(), ov);
    }

    // Pack (kd|ac) once per (a,c) for reuse across b. Both integrals
    // then stream along d, preserving the occupied sum order in each row.
    auto& Wvvvv = wvvvv_;
#pragma omp parallel num_threads(static_cast<int>(virtual_panel.shape(0)))
    {
        double* packed = &virtual_panel(omp_get_thread_num(), 0, 0);
#pragma omp for
        for (int a = 0; a < nv; ++a)
        {
            for (int c = 0; c < nv; ++c)
            {
                for (int k = 0; k < no; ++k)
                {
                    for (int d = 0; d < nv; ++d)
                        packed[k * Nv + d] = OVVV(k, d, a, c);
                }
                for (int b = 0; b < nv; ++b)
                {
                    double* row = &Wvvvv(a, b, c, 0);
                    for (int d = 0; d < nv; ++d)
                        row[d] = VVVV(a, c, b, d);
                    for (int k = 0; k < no; ++k)
                    {
                        const double ta = t1(k, a);
                        const double tb = t1(k, b);
                        for (int d = 0; d < nv; ++d)
                            row[d] += -packed[k * Nv + d] * tb - OVVV(k, c, b, d) * ta;
                    }
                }
            }
        }
    }

    // ── T2 residual (before division) ───────────────────────────────
    // Both ladders write directly into the doubles residual.
    gemm('N', 'T', vv, oo, oo, 1.0, tau, vv, Woooo.data(), oo, 0.0, t2new.data(), vv);
    gemm('T', 'N', vv, oo, vv, 1.0, Wvvvv.data(), vv, tau, vv, 1.0, t2new.data(), vv);

    // Contract the inner singles once, independently of j (A) or b (B).
    auto& A = a_;
    auto& B = b_;
#pragma omp parallel for
    for (int i = 0; i < no; ++i)
    {
        for (int a = 0; a < nv; ++a)
        {
            for (int b = 0; b < nv; ++b)
            {
                for (int c = 0; c < nv; ++c)
                {
                    double v = OVVV(i, a, c, b);
                    for (int k = 0; k < no; ++k)
                        v -= OOVV(k, i, b, c) * t1(k, a);
                    A(i, a, b, c) = v;
                }
            }
            for (int j = 0; j < no; ++j)
            {
                for (int k = 0; k < no; ++k)
                {
                    double v = OVOO(i, a, j, k);
                    for (int c = 0; c < nv; ++c)
                        v += OVVO(k, c, a, i) * t1(j, c);
                    B(i, j, a, k) = v;
                }
            }
        }
    }
    auto& singles = singles_;
#pragma omp parallel for
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                {
                    double s = 0.0;
                    for (int c = 0; c < nv; ++c)
                        s += A(i, a, b, c) * t1(j, c);
                    for (int k = 0; k < no; ++k)
                        s -= B(i, j, a, k) * t1(k, b);
                    singles(i, j, a, b) = s;
                }
            }
        }
    }

#pragma omp parallel for
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                {
                    double s = t2new(i, j, a, b) + OVOV(i, a, j, b);
                    s += singles(i, j, a, b) + singles(j, i, b, a);
                    {
                        // Lvv / Loo dressings (P-symmetrized)
                        double fvvp = 0.0;
                        double fvvq = 0.0;
                        for (int c = 0; c < nv; ++c)
                        {
                            fvvp += Lvv(a, c) * t2(i, j, c, b);
                            fvvq += Lvv(b, c) * t2(j, i, c, a);
                        }
                        s += fvvp + fvvq;
                        double foop = 0.0;
                        double fooq = 0.0;
                        for (int k = 0; k < no; ++k)
                        {
                            foop += Loo(k, i) * t2(k, j, a, b);
                            fooq += Loo(k, j) * t2(k, i, b, a);
                        }
                        s -= foop + fooq;

                        s += ring(i, a, j, b) + ring(j, b, i, a);
                        s -= exchange(i, b, j, a) + exchange(j, a, i, b);
                    }

                    t2new(i, j, a, b) = s / eijab(i, j, a, b);
                }
            }
        }
    }
}

void CcsdSpatialCycle::mix()
{
    if (trivial)
        return;
    // Extrapolate, or keep the Jacobi amplitudes when DIIS is off (same fixed
    // point).
    if (diis)
    {
        const std::vector<double> ext = diis->step(amp, err);
        std::copy_n(ext.data(), t1.size(), t1.data());
        std::copy_n(ext.data() + t1.size(), t2.size(), t2.data());
        if (domains_)
            domains_->project(t2);
    }
    else
    {
        t1 = t1new;
        t2 = t2new;
    }
}

double CcsdSpatialCycle::energy()
{
    if (trivial)
    {
        e_corr = 0.0;
        return 0.0;
    }
    // Σ τ_ijab [2(ia|jb) − (ib|ja)].
    double e = 0.0;
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                {
                    const double tau = t2(i, j, a, b) + t1(i, a) * t1(j, b);
                    const double L = 2.0 * OVOV(i, a, j, b) - OVOV(i, b, j, a);
                    e += tau * L;
                }
            }
        }
    }
    if (!std::isfinite(e) || !std::isfinite(e_scf + e))
        throw std::invalid_argument("ccsd_energy_spatial: nonfinite energy.");
    e_corr = e;
    return e;
}

} // namespace ATV::cpu::scf
