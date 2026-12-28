/// @file src/cpu/semiempirical/gfn1.cpp
/// GFN1-xTB energy and analytic nuclear forces (organic H/C/N/O).
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "gfn1_geometry.h"
#include "gfn1_mixing.h"
#include "gfn1_predictor.h"
#include "gfn1_symmetry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <spdlog/fmt/fmt.h>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace {
using ATV::electronic::internal::kPairRangeBohr;
using ATV::electronic::internal::kShortRangeBohr;
using ATV::electronic::internal::kSwitchWidthBohr;
using ATV::electronic::internal::screen_primitive;

using basis_data::kGfn1D3a1;
using basis_data::kGfn1D3a2;
using basis_data::kGfn1D3k1;
using basis_data::kGfn1D3s6;
using basis_data::kGfn1D3s8;
using basis_data::kGfn1GExp;
using basis_data::kGfn1RepKExp;
using internal::Gfn1System;

using internal::basis::cart_pow;
using internal::basis::d3_rcov_bohr;
using internal::basis::element_row;
using internal::basis::fill_shell_prims;
using internal::basis::hscale_pair;
using internal::basis::kA2Bohr;
using internal::basis::kPi;
using internal::basis::ov3d;
using internal::basis::Shell;
void ov1d_grad(int la, int lb, double alpha, double beta, double Aa, double Ba,
               double& I, double& dI_dA) {
    const double gamma = alpha + beta;
    const double mu = alpha * beta / gamma;
    const double dx = Aa - Ba;
    const double I00 = std::sqrt(kPi / gamma) * std::exp(-mu * dx * dx);
    const double dI00 = -2.0 * mu * dx * I00;
    const double P = (alpha * Aa + beta * Ba) / gamma;
    if (la == 0 && lb == 0) {
        I = I00;
        dI_dA = dI00;
        return;
    }
    const double I10 = (P - Aa) * I00;
    const double I01 = (P - Ba) * I00;
    const double dP = alpha / gamma;
    const double dI10 = (dP - 1.0) * I00 + (P - Aa) * dI00;
    const double dI01 = dP * I00 + (P - Ba) * dI00;
    if (la == 1 && lb == 0) {
        I = I10;
        dI_dA = dI10;
        return;
    }
    if (la == 0 && lb == 1) {
        I = I01;
        dI_dA = dI01;
        return;
    }
    I = (P - Aa) * I01 + 0.5 / gamma * I00;
    dI_dA = (dP - 1.0) * I01 + (P - Aa) * dI01 + 0.5 / gamma * dI00;
}

void ov3d_grad(int lxa, int lya, int lza, double alpha, const double A[3],
               int lxb, int lyb, int lzb, double beta, const double B[3],
               double& s, double ds_dA[3]) {
    double Ix = 0, Iy = 0, Iz = 0, dIx = 0, dIy = 0, dIz = 0;
    ov1d_grad(lxa, lxb, alpha, beta, A[0], B[0], Ix, dIx);
    ov1d_grad(lya, lyb, alpha, beta, A[1], B[1], Iy, dIy);
    ov1d_grad(lza, lzb, alpha, beta, A[2], B[2], Iz, dIz);
    s = Ix * Iy * Iz;
    ds_dA[0] = dIx * Iy * Iz;
    ds_dA[1] = Ix * dIy * Iz;
    ds_dA[2] = Ix * Iy * dIz;
}

void add_shell_block(const Shell& a, const double A[3], const Shell& b,
                     const double B[3], linalg::RealMatrix& S,
                     linalg::RealMatrix& H, double hij) {
    double r2 = 0;
    for (int k = 0; k < 3; ++k) {
        const double delta = A[k] - B[k];
        r2 += delta * delta;
    }
    int pa[3][3] = {}, pb[3][3] = {};
    for (int ia = 0; ia < a.nao; ++ia)
        cart_pow(a.l, ia, pa);
    for (int ib = 0; ib < b.nao; ++ib)
        cart_pow(b.l, ib, pb);
    for (int ia = 0; ia < a.nao; ++ia) {
        for (int ib = 0; ib < b.nao; ++ib) {
            double sij = 0;
            for (const auto& p : a.prim)
                for (const auto& q : b.prim) {
                    if (screen_primitive(p.a, q.a, r2))
                        continue;
                    sij += p.c * q.c
                           * ov3d(pa[ia][0], pa[ia][1], pa[ia][2], p.a, A,
                                  pb[ib][0], pb[ib][1], pb[ib][2], q.a, B);
                }
            const int mu = a.ao0 + ia;
            const int nu = b.ao0 + ib;
            S(nu, mu) = S(mu, nu) = sij;
            H(nu, mu) = H(mu, nu) = sij * hij;
        }
    }
}

double gamma_ko(double r, double eta_a, double eta_b) {
    // Harmonic-mean hardness; Klopman–Ohno with gexp = 2.
    const double eta = 2.0 / (1.0 / eta_a + 1.0 / eta_b);
    const double g = kGfn1GExp;
    return 1.0 / std::pow(std::pow(r, g) + std::pow(eta, -g), 1.0 / g);
}

double d3_cn(double r, double rcovab) {
    if (r < 1e-14 || r > kShortRangeBohr)
        return 0;
    const double ee = std::exp(-kGfn1D3k1 * (rcovab / r - 1.0));
    return 1.0 / (1.0 + ee);
}

double pair_hscale(const Gfn1System& sys, int i, int j) {
    const Shell& si = sys.sh[static_cast<std::size_t>(i)];
    const Shell& sj = sys.sh[static_cast<std::size_t>(j)];
    if (si.atom == sj.atom)
        return 1.0;
    const auto& Ai = sys.xyz[static_cast<std::size_t>(si.atom)];
    const auto& Bj = sys.xyz[static_cast<std::size_t>(sj.atom)];
    const double dx = Ai[0] - Bj[0];
    const double dy = Ai[1] - Bj[1];
    const double dz = Ai[2] - Bj[2];
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    // The Hamiltonian uses Pyykkö radii in Bohr.
    const double rr = std::sqrt(r / ((si.rad + sj.rad) * kA2Bohr));
    const double pi = 1.0 + si.shpoly * rr;
    const double pj = 1.0 + sj.shpoly * rr;
    const auto& ea = *sys.el[static_cast<std::size_t>(si.atom)];
    const auto& eb = *sys.el[static_cast<std::size_t>(sj.atom)];
    const int ish = i - sys.atom_sh0[static_cast<std::size_t>(si.atom)];
    const int jsh = j - sys.atom_sh0[static_cast<std::size_t>(sj.atom)];
    return hscale_pair(ea, ish, eb, jsh) * pi * pj;
}

} // namespace

namespace internal {
void prepare_basis(Gfn1System& sys, const int* type, int n_at, int charge,
                   int multiplicity) {
    sys.n_at = n_at;
    sys.el.resize(static_cast<std::size_t>(n_at));
    sys.xyz.resize(static_cast<std::size_t>(n_at));
    BigInt n_elec = -static_cast<BigInt>(charge);
    BigInt capacity = 0;
    for (int a = 0; a < n_at; ++a) {
        sys.el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        n_elec += sys.el[a]->n_val;
        capacity += 2 * sys.el[a]->n_ao;
    }
    if (n_elec < 0 || n_elec > capacity)
        throw std::invalid_argument(
            "GFN1: charge puts electron count outside orbital capacity");
    if (multiplicity < 1)
        throw std::invalid_argument("GFN1: multiplicity must be positive");
    sys.unpaired = multiplicity - 1;
    if (sys.unpaired > n_elec || (n_elec - sys.unpaired) % 2 != 0
        || sys.unpaired > capacity - n_elec)
        throw std::invalid_argument("GFN1: multiplicity incompatible with "
                                    "electron count or orbital capacity");
    sys.n_occ = static_cast<int>((n_elec - sys.unpaired) / 2);

    sys.atom_sh0.resize(static_cast<std::size_t>(n_at) + 1, 0);
    sys.sh.reserve(2 * static_cast<std::size_t>(n_at));
    int ao = 0;
    for (int a = 0; a < n_at; ++a) {
        const auto& ea = *sys.el[static_cast<std::size_t>(a)];
        sys.atom_sh0[static_cast<std::size_t>(a)] =
            static_cast<int>(sys.sh.size());
        const Shell* s_val = nullptr;
        for (int ish = 0; ish < ea.n_shell; ++ish) {
            Shell sh;
            sh.atom = a;
            sh.l = ea.ang[ish];
            sh.nao = (sh.l == 0) ? 1 : 3;
            sh.ao0 = ao;
            sh.valence = ea.valence[ish];
            sh.kcn = ea.kcn[ish];
            sh.shpoly = ea.shpoly[ish];
            sh.hardness = ea.gam * ea.lgam[ish];
            sh.n0 = ea.refocc[ish];
            sh.gam3 =
                -ea.gam3; // the parameter is for positive charge, q here is electron excess.
            sh.rad = ea.rad;
            fill_shell_prims(sh, ea, ish,
                             (sh.l == 0 && !sh.valence) ? s_val : nullptr);
            ao += sh.nao;
            sys.sh.push_back(std::move(sh));
            if (sys.sh.back().l == 0 && sys.sh.back().valence)
                s_val = &sys.sh.back();
        }
    }
    sys.atom_sh0[static_cast<std::size_t>(n_at)] =
        static_cast<int>(sys.sh.size());
    sys.n_sh = static_cast<int>(sys.sh.size());
    sys.n_ao = ao;

    auto n = static_cast<std::size_t>(ao);
    sys.S.resize({n, n});
    sys.H0.resize({n, n});
    sys.cn.resize(n_at);
    sys.gamma.resize(static_cast<std::size_t>(sys.n_sh) * sys.n_sh);
}

void update_geometry(Gfn1System& sys, const StorageReal* x,
                     const StorageReal* y, const StorageReal* z,
                     const int* type, double length) {
    const int n_at = sys.n_at;
    for (int a = 0; a < n_at; ++a)
        sys.xyz[a] = {x[a] * length * kA2Bohr, y[a] * length * kA2Bohr,
                      z[a] * length * kA2Bohr};
    sys.cn.assign(static_cast<std::size_t>(n_at), 0.0);
    for (int a = 0; a < n_at; ++a) {
        const double ra = d3_rcov_bohr(type[a]);
        for (int b = 0; b < n_at; ++b) {
            if (a == b)
                continue;
            const double dx = sys.xyz[static_cast<std::size_t>(a)][0]
                              - sys.xyz[static_cast<std::size_t>(b)][0];
            const double dy = sys.xyz[static_cast<std::size_t>(a)][1]
                              - sys.xyz[static_cast<std::size_t>(b)][1];
            const double dz = sys.xyz[static_cast<std::size_t>(a)][2]
                              - sys.xyz[static_cast<std::size_t>(b)][2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double rb = d3_rcov_bohr(type[b]);
            sys.cn[static_cast<std::size_t>(a)] += d3_cn(r, ra + rb);
        }
    }

    for (int a = 0; a < n_at; ++a)
        for (int j = 0; j < sys.el[a]->n_shell; ++j) {
            auto& sh = sys.sh[sys.atom_sh0[a] + j];
            sh.h = sys.el[a]->level[j] - sh.kcn * sys.cn[a];
        }
    sys.S.fill(0.);
    sys.H0.fill(0.);
    for (int i = 0; i < sys.n_sh; ++i) {
        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
        const double* Ai = sys.xyz[static_cast<std::size_t>(si.atom)].data();
        for (int j = 0; j <= i; ++j) {
            const Shell& sj = sys.sh[static_cast<std::size_t>(j)];
            const double* Bj =
                sys.xyz[static_cast<std::size_t>(sj.atom)].data();
            const double hij = 0.5 * (si.h + sj.h) * pair_hscale(sys, i, j);
            add_shell_block(si, Ai, sj, Bj, sys.S, sys.H0, hij);
        }
    }

    for (int i = 0; i < sys.n_sh; ++i) {
        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
        const auto& Ai = sys.xyz[static_cast<std::size_t>(si.atom)];
        for (int j = 0; j <= i; ++j) {
            const Shell& sj = sys.sh[static_cast<std::size_t>(j)];
            const auto& Bj = sys.xyz[static_cast<std::size_t>(sj.atom)];
            const double dx = Ai[0] - Bj[0];
            const double dy = Ai[1] - Bj[1];
            const double dz = Ai[2] - Bj[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            sys.gamma[static_cast<std::size_t>(j * sys.n_sh + i)] =
                sys.gamma[static_cast<std::size_t>(i * sys.n_sh + j)] =
                    gamma_ko(r, si.hardness, sj.hardness);
        }
    }
}

} // namespace internal

namespace {
double repulsive_e(const Gfn1System& sys) {
    double e = 0;
    for (int a = 0; a < sys.n_at; ++a) {
        const auto& ea = *sys.el[static_cast<std::size_t>(a)];
        const auto& A = sys.xyz[static_cast<std::size_t>(a)];
        for (int b = a + 1; b < sys.n_at; ++b) {
            const auto& eb = *sys.el[static_cast<std::size_t>(b)];
            const auto& B = sys.xyz[static_cast<std::size_t>(b)];
            const double dx = A[0] - B[0];
            const double dy = A[1] - B[1];
            const double dz = A[2] - B[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-12 || r > kShortRangeBohr)
                continue;
            const double kexp =
                std::sqrt(ea.alpha * eb.alpha) * std::pow(r, kGfn1RepKExp);
            e += ea.zeff * eb.zeff / r * std::exp(-kexp);
        }
    }
    return e;
}

struct SccOut {
    double entropy = 0, electron_count = 0;
    double energy_eh = 0;
    double residual = 0;
    int iterations = 0;
    linalg::RealMatrix P;
    linalg::RealMatrix W;
    std::vector<double> q;
    std::vector<double> V;
};

struct ThermalScc {
    Gfn1System sys;
    SccOut out;
    std::optional<internal::ChargeMixer> mixer;
    std::vector<double> q_out, q_at, ao_shift;
    linalg::RealMatrix H;
    linalg::RealVector energies;
    std::optional<internal::FactoredOrbitals> orbitals;
    std::optional<internal::Gfn1Filling> filling;
    internal::Gfn1Predictor predictor;
    int overlap_band = 0;
    double target = 0, tolerance = 0;
    double shell_boost = 0, relaxation = 0;
    internal::SccResidual criterion{out.residual, tolerance};
    SccDriver scc;

    void prepare() {
        const int n = sys.n_ao;
        predictor.resize(n);
        orbitals.emplace(n);
        energies.resize({static_cast<std::size_t>(n)});
        for (auto* matrix : {&H, &out.P, &out.W})
            matrix->resize(sys.S.shape());
        ao_shift.resize(n);
        q_out.resize(sys.n_sh);
        q_at.resize(sys.n_at);
        out.V.resize(sys.n_sh);
        out.q.resize(sys.n_sh);
        mixer.emplace(0.4, internal::gfn1_history_depth(sys.n_sh));
        mixer->reset(sys.n_sh, 0.4);
        using Phase = ATV::scc::Phase;
        using internal::SccStep;
        scc.on(Phase::shift)
            .add(SccStep{
                Phase::shift, "scc_shift", [this] {
                    auto& q = out.q;
                    std::fill(q_at.begin(), q_at.end(), 0.);
                    for (int i = 0; i < sys.n_sh; ++i)
                        q_at[static_cast<std::size_t>(
                            sys.sh[static_cast<std::size_t>(i)].atom)] +=
                            q[static_cast<std::size_t>(i)];
                    auto& V = out.V;
                    for (int i = 0; i < sys.n_sh; ++i) {
                        double v = 0;
                        for (int j = 0; j < sys.n_sh; ++j)
                            v += sys.gamma[static_cast<std::size_t>(i * sys.n_sh
                                                                    + j)]
                                 * q[static_cast<std::size_t>(j)];
                        const int ia = sys.sh[static_cast<std::size_t>(i)].atom;
                        v += sys.sh[static_cast<std::size_t>(i)].gam3
                             * q_at[static_cast<std::size_t>(ia)]
                             * q_at[static_cast<std::size_t>(ia)];
                        V[static_cast<std::size_t>(i)] = v;
                    }
                    // Expand each shell shift once, then stream contiguous AO columns.
                    for (int i = 0; i < sys.n_sh; ++i) {
                        const Shell& sh = sys.sh[i];
                        std::fill_n(ao_shift.data() + sh.ao0, sh.nao, V[i]);
                    }
                    for (int j = 0; j < sys.n_ao; ++j)
                        for (int i = 0; i < sys.n_ao; ++i)
                            H(i, j) = sys.H0(i, j)
                                      + 0.5 * (ao_shift[i] + ao_shift[j])
                                            * sys.S(i, j);
                }});
        scc.on(Phase::diagonalize)
            .add(SccStep{Phase::diagonalize, "scc_diagonalize", [this] {
                             // A predictor iteration can never satisfy SccResidual.
                             tolerance = predictor.active() ? 0. : target;
                             if (predictor.active()) {
                                 predictor.density(sys.S, H, energies, *filling,
                                                   out.P, out.W);
                                 return;
                             }
                             orbitals->diagonalize(
                                 H, energies, [this](const auto& spectrum) {
                                     filling->fill(spectrum);
                                     return filling->active_columns();
                                 });
                             orbitals->backtransform(H,
                                                     filling->active_columns());
                             filling->density(H, out.P, false, overlap_band);
                         }});
        scc.on(Phase::charges)
            .add(SccStep{
                Phase::charges, "scc_charges", [this] {
                    auto& q = out.q;
                    out.electron_count = 0;
                    for (int i = 0; i < sys.n_sh; ++i) {
                        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                        double pop = 0;
                        for (int ia = 0; ia < si.nao; ++ia) {
                            const int mu = si.ao0 + ia;
                            const int end =
                                std::min(sys.n_ao, mu + overlap_band + 1);
                            for (int nu = std::max(0, mu - overlap_band);
                                 nu < end; ++nu)
                                pop += out.P(nu, mu) * sys.S(nu, mu);
                        }
                        out.electron_count += pop;
                        // Electron excess Δn = pop − n0 (DFTB2 / GFN2 SCC).
                        q_out[static_cast<std::size_t>(i)] = pop - si.n0;
                    }
                    out.residual = 0;
                    for (int i = 0; i < sys.n_sh; ++i) {
                        const auto shell = static_cast<std::size_t>(i);
                        const double delta = std::fabs(q_out[shell] - q[shell]);
                        // Preserve invalid inputs for SccResidual::accepts().
                        if (!std::isfinite(delta)) {
                            out.residual = delta;
                            break;
                        }
                        out.residual = std::max(out.residual, delta);
                    }
                }});
        scc.on(Phase::mix).add(SccStep{Phase::mix, "scc_mix", [this] {
                                           mix();
                                       }});
        scc.add_criterion_ref(criterion);
    }
    void mix() {
        if (criterion.accepts()) {
            out.q = q_out;
            return;
        }
        // Only the atomic monopole couples through the long-range 1/r
        // term. Relax the neutral shell contrast more aggressively,
        // keeping the raw residual for convergence and the accepted q.
        for (int a = 0; a < sys.n_at; ++a) {
            const int first = sys.atom_sh0[a];
            const int end = sys.atom_sh0[a + 1];
            double mean = 0;
            for (int i = first; i < end; ++i)
                mean += q_out[i] - out.q[i];
            mean /= end - first;
            for (int i = first; i < end; ++i)
                q_out[i] += shell_boost * (q_out[i] - out.q[i] - mean);
        }
        out.q = mixer->next(out.q, q_out);
        if (predictor.active()) {
            predictor.advance(out.residual);
            if (!predictor.active())
                mixer->reset(sys.n_sh, relaxation);
        }
    }
    void solve(Runtime& host, int max_scc, double scc_tol, double mix_beta,
               bool want_grad) {
        if (max_scc < 0 || !std::isfinite(scc_tol) || !(scc_tol > 0))
            throw std::invalid_argument(
                "GFN1: invalid SCC budget or tolerance");
        target = scc_tol;
        relaxation = mix_beta;
        predictor.start(sys, max_scc);
        auto& q = out.q;
        std::fill(q.begin(), q.end(), 0.);
        mixer->reset(sys.n_sh, mix_beta);
        shell_boost = 1 - mix_beta; // Neutral relaxation 1 - (1 - β)².
        // S = L L^T is independent of the SCC charge shifts.
        orbitals->factor(sys.S);
        // Measure exact support once. Wide panels cost more than dense SYRK.
        overlap_band = 0;
        for (int j = 0; j < sys.n_ao; ++j)
            for (int i = sys.n_ao - 1; i > j + overlap_band; --i)
                if (sys.S(i, j) != 0.) {
                    overlap_band = i - j;
                    break;
                }
        if (overlap_band + 128 >= sys.n_ao / 2)
            overlap_band = sys.n_ao - 1;
        out.residual = 0;
        out.iterations = scc.run_nested(host.context(), host.frame(), max_scc);
        if (!scc.converged())
            throw std::runtime_error(fmt::format(
                "GFN1: SCC did not converge in {} iterations (residual {:.12e} "
                "e >= scc_tol {:.12e}); raise max_scc or lower mix_beta",
                max_scc, out.residual, scc_tol));

        // H0 and its derivatives can extend beyond nonzero overlaps.
        if (overlap_band < sys.n_ao - 1)
            filling->density(H, out.P, false);
        // At fixed N the occupation derivative cancels against -T dS.
        if (want_grad)
            filling->density(H, out.W, true);
        out.entropy = filling->entropy;

        double e_h0 = 0;
        for (int mu = 0; mu < sys.n_ao; ++mu)
            for (int nu = 0; nu < sys.n_ao; ++nu)
                e_h0 += out.P(mu, nu) * sys.H0(mu, nu);
        double e2 = 0;
        for (int i = 0; i < sys.n_sh; ++i)
            for (int j = 0; j < sys.n_sh; ++j)
                e2 += 0.5 * q[static_cast<std::size_t>(i)]
                      * sys.gamma[static_cast<std::size_t>(i * sys.n_sh + j)]
                      * q[static_cast<std::size_t>(j)];
        std::fill(q_at.begin(), q_at.end(), 0.);
        for (int i = 0; i < sys.n_sh; ++i)
            q_at[static_cast<std::size_t>(
                sys.sh[static_cast<std::size_t>(i)].atom)] +=
                q[static_cast<std::size_t>(i)];
        double e3 = 0;
        for (int a = 0; a < sys.n_at; ++a) {
            const int s0 = sys.atom_sh0[static_cast<std::size_t>(a)];
            const double qa = q_at[static_cast<std::size_t>(a)];
            e3 += (1.0 / 3.0) * sys.sh[static_cast<std::size_t>(s0)].gam3 * qa
                  * qa * qa;
        }
        out.energy_eh = e_h0 + e2 + e3;
    }
};

double dgamma_ko_dr(double r, double eta_a, double eta_b) {
    if (r < 1e-14)
        return 0;
    const double g = kGfn1GExp;
    const double eta = 2.0 / (1.0 / eta_a + 1.0 / eta_b);
    const double u = std::pow(r, g) + std::pow(eta, -g);
    const double gam = 1.0 / std::pow(u, 1.0 / g);
    return -std::pow(r, g - 1.0) * std::pow(gam, g + 1.0);
}

// dE/dR [Hartree/Bohr] of the GFN1 energy at frozen SCC density.
void nuclear_gradient(const Gfn1System& sys, const SccOut& scc, const int* type,
                      std::vector<std::array<double, 3>>& g,
                      std::vector<double>& dEdh, std::vector<double>& dEdcn) {
    const int n_at = sys.n_at;
    g.assign(static_cast<std::size_t>(n_at), {0.0, 0.0, 0.0});
    const auto& P = scc.P;
    const auto& W = scc.W;
    const auto& q = scc.q;

    std::fill(dEdh.begin(), dEdh.end(), 0.);
    for (int i = 0; i < sys.n_sh; ++i) {
        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
        for (int j = 0; j < sys.n_sh; ++j) {
            const Shell& sj = sys.sh[static_cast<std::size_t>(j)];
            const double scale = pair_hscale(sys, i, j);
            for (int ia = 0; ia < si.nao; ++ia)
                for (int ja = 0; ja < sj.nao; ++ja)
                    dEdh[static_cast<std::size_t>(i)] +=
                        P(si.ao0 + ia, sj.ao0 + ja) * scale
                        * sys.S(si.ao0 + ia, sj.ao0 + ja);
        }
    }
    std::fill(dEdcn.begin(), dEdcn.end(), 0.);
    for (int i = 0; i < sys.n_sh; ++i) {
        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
        dEdcn[static_cast<std::size_t>(si.atom)] +=
            dEdh[static_cast<std::size_t>(i)] * (-si.kcn);
    }

    // Unique atom pairs: Tr(P dH0 − W dS) needs the factor 2 for μν+νμ.
    for (int i = 0; i < sys.n_sh; ++i) {
        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
        const int a = si.atom;
        const double* A = sys.xyz[static_cast<std::size_t>(a)].data();
        int pa[3][3] = {};
        for (int ia = 0; ia < si.nao; ++ia)
            cart_pow(si.l, ia, pa);
        for (int j = 0; j < sys.n_sh; ++j) {
            const Shell& sj = sys.sh[static_cast<std::size_t>(j)];
            const int b = sj.atom;
            if (a >= b)
                continue;
            const double* B = sys.xyz[static_cast<std::size_t>(b)].data();
            const double dx = A[0] - B[0];
            const double dy = A[1] - B[1];
            const double dz = A[2] - B[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-14)
                continue;
            const double dir[3] = {dx / r, dy / r, dz / r};
            const double radsum = (si.rad + sj.rad) * kA2Bohr;
            const double rr = std::sqrt(r / radsum);
            const double pi = 1.0 + si.shpoly * rr;
            const double pj = 1.0 + sj.shpoly * rr;
            const auto& ea = *sys.el[static_cast<std::size_t>(a)];
            const auto& eb = *sys.el[static_cast<std::size_t>(b)];
            const int ish = i - sys.atom_sh0[static_cast<std::size_t>(a)];
            const int jsh = j - sys.atom_sh0[static_cast<std::size_t>(b)];
            const double hs = hscale_pair(ea, ish, eb, jsh);
            const double scale = hs * pi * pj;
            const double drr_dr = 0.5 * rr / r;
            const double dscale_dr =
                hs * (si.shpoly * pj + sj.shpoly * pi) * drr_dr;
            const double havg = 0.5 * (si.h + sj.h);
            const double vij = 0.5
                               * (scc.V[static_cast<std::size_t>(i)]
                                  + scc.V[static_cast<std::size_t>(j)]);
            const double dgdR = dgamma_ko_dr(r, si.hardness, sj.hardness);
            const double qg = q[static_cast<std::size_t>(i)]
                              * q[static_cast<std::size_t>(j)] * dgdR;

            const double r2 = dx * dx + dy * dy + dz * dz;
            int pb[3][3] = {};
            for (int ib = 0; ib < sj.nao; ++ib)
                cart_pow(sj.l, ib, pb);
            for (int ia = 0; ia < si.nao; ++ia) {
                for (int ib = 0; ib < sj.nao; ++ib) {
                    double sij = 0;
                    double ds[3] = {0, 0, 0};
                    for (const auto& p : si.prim) {
                        for (const auto& qq : sj.prim) {
                            if (screen_primitive(p.a, qq.a, r2))
                                continue;
                            double sp = 0;
                            double dsp[3];
                            ov3d_grad(pa[ia][0], pa[ia][1], pa[ia][2], p.a, A,
                                      pb[ib][0], pb[ib][1], pb[ib][2], qq.a, B,
                                      sp, dsp);
                            const double c = p.c * qq.c;
                            sij += c * sp;
                            ds[0] += c * dsp[0];
                            ds[1] += c * dsp[1];
                            ds[2] += c * dsp[2];
                        }
                    }
                    const int mu = si.ao0 + ia;
                    const int nu = sj.ao0 + ib;
                    const double Pmn = P(mu, nu);
                    const double Wmn = W(mu, nu);
                    for (int k = 0; k < 3; ++k) {
                        const double dH0 =
                            havg * (dscale_dr * dir[k] * sij + scale * ds[k]);
                        const double dE =
                            2.0 * (Pmn * dH0 + (vij * Pmn - Wmn) * ds[k]);
                        g[static_cast<std::size_t>(a)]
                         [static_cast<std::size_t>(k)] += dE;
                        g[static_cast<std::size_t>(b)]
                         [static_cast<std::size_t>(k)] -= dE;
                    }
                }
            }
            for (int k = 0; k < 3; ++k) {
                const double t = qg * dir[k];
                g[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)] +=
                    t;
                g[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] -=
                    t;
            }
        }
    }

    for (int a = 0; a < n_at; ++a) {
        const double ra = d3_rcov_bohr(type[a]);
        const auto& A = sys.xyz[static_cast<std::size_t>(a)];
        for (int b = a + 1; b < n_at; ++b) {
            const double rb = d3_rcov_bohr(type[b]);
            const auto& B = sys.xyz[static_cast<std::size_t>(b)];
            const double dx = A[0] - B[0];
            const double dy = A[1] - B[1];
            const double dz = A[2] - B[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-14 || r > kShortRangeBohr)
                continue;
            const double dir[3] = {dx / r, dy / r, dz / r};
            const double rcov = ra + rb;
            const double f = d3_cn(r, rcov);
            const double dfdr = f * (1.0 - f) * (-kGfn1D3k1 * rcov / (r * r));
            const double chain = (dEdcn[static_cast<std::size_t>(a)]
                                  + dEdcn[static_cast<std::size_t>(b)])
                                 * dfdr;
            for (int k = 0; k < 3; ++k) {
                const double t = chain * dir[k];
                g[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)] +=
                    t;
                g[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] -=
                    t;
            }

            const auto& ea = *sys.el[static_cast<std::size_t>(a)];
            const auto& eb = *sys.el[static_cast<std::size_t>(b)];
            const double kpre = std::sqrt(ea.alpha * eb.alpha);
            const double kexp = kpre * std::pow(r, kGfn1RepKExp);
            const double epair = ea.zeff * eb.zeff / r * std::exp(-kexp);
            const double dEdr =
                epair
                * (-1.0 / r
                   - kGfn1RepKExp * kpre * std::pow(r, kGfn1RepKExp - 1.0));
            for (int k = 0; k < 3; ++k) {
                const double t = dEdr * dir[k];
                g[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)] +=
                    t;
                g[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)] -=
                    t;
            }
        }
    }
}

} // namespace

struct GFN1::Workspace {
    ThermalScc thermal;
    gpw::D3MolecularWorkspace d3;
    std::vector<std::array<double, 3>> forces, grad_ha_bohr;
    std::vector<double> dEdh, dEdcn;
    std::optional<Runtime> local;
    std::optional<Runtime::ScopedFrame> binding;
    std::exception_ptr invalid_basis;
    double length = 1, energy = 1, force = 1, charge = 1;

    double evaluate(const LaunchContext& ctx, const GFN1& method,
                    bool want_grad) {
        auto& f = ctx.frame;
        const int* type = f.span(kAtom_atomic_number);
        const int n_at = f.nlocal();
        if (invalid_basis)
            std::rethrow_exception(invalid_basis);
        if (n_at != thermal.sys.n_at
            || !std::equal(d3.z.begin(), d3.z.end(), type))
            throw std::runtime_error("GFN1: rebuild after changing species");
        auto& sys = thermal.sys;
        update_geometry(sys, f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z),
                        type, length);
        thermal.solve(local ? *local : *ctx.runtime.exec.runtime,
                      method.max_scc, method.scc_tol, method.mix_beta,
                      want_grad);
        const double e_rep = repulsive_e(sys);
        // The compact table lacks C and N. Use the full molecular BJ
        // references.
        d3.pos = sys.xyz;
        double e_disp = 0;
        d3.evaluate(gpw::d3_molecular_reference(), kGfn1D3s6, kGfn1D3s8,
                    kGfn1D3a1, kGfn1D3a2, kShortRangeBohr, kPairRangeBohr,
                    e_disp, forces, nullptr, kSwitchWidthBohr);
        if (want_grad) {
            nuclear_gradient(sys, thermal.out, type, grad_ha_bohr, dEdh, dEdcn);
            internal::Gfn1Symmetry symmetry;
            for (int k = 0; k < 3; ++k) {
                auto [lo, hi] = std::minmax_element(
                    sys.xyz.begin(), sys.xyz.end(),
                    [k](const auto& a, const auto& b) { return a[k] < b[k]; });
                symmetry.center[k] = 0.5 * ((*lo)[k] + (*hi)[k]);
            }
            unsigned group = 0xff;
            for (int i = 0; i < n_at && group != 1; ++i) {
                unsigned row = 0;
                for (int j = 0; j < n_at; ++j)
                    if (type[i] == type[j])
                        row |= symmetry.matches(sys.xyz[i].data(),
                                                sys.xyz[j].data());
                group &= row;
            }
            for (int a = 0; a < n_at; ++a)
                for (int k = 0; k < 3; ++k)
                    grad_ha_bohr[a][k] -= forces[a][k];
            for (int a = 0; a < n_at; ++a)
                symmetry.project(group, sys.xyz[a].data(),
                                 grad_ha_bohr[a].data());
        }
        return (thermal.out.energy_eh + e_rep + e_disp) * units::kHartreeInEv;
    }
};

GFN1::GFN1(int charge, int multiplicity, double kelvin)
    : charge(charge), multiplicity(multiplicity),
      electronic_temperature(kelvin) {
    electronic::internal::Gfn1Fermi::width(kelvin);
}

void GFN1::build(const BuildContext& ctx) {
    (void)gpw::d3_molecular_reference();
    auto& f = ctx.frame;
    const int n = f.nlocal();
    work_ = std::make_shared<Workspace>();
    auto& w = *work_;
    if (n < 1)
        return;
    const int* type = f.span(kAtom_atomic_number);
    try {
        auto& sys = w.thermal.sys;
        prepare_basis(sys, type, n, charge, multiplicity);
        w.thermal.filling.emplace(sys.n_ao, sys.n_occ, electronic_temperature,
                                  sys.unpaired);
    } catch (const std::logic_error&) {
        w.invalid_basis = std::current_exception();
        return;
    } catch (const std::runtime_error&) {
        w.invalid_basis = std::current_exception();
        return;
    }
    if (units::needs_conversion(f, "electronic")) {
        const auto from = units::PhysicalUnits::from_style(
            units::frame_profile(f), units::reduced_reference(f));
        const auto to = units::PhysicalUnits::from_style("electronic");
        w.length = units::convert(1., from.length(), to.length());
        w.energy = units::convert(1., to.energy(), from.energy());
        w.charge = units::convert(1., to.charge(), from.charge());
        w.force = units::convert(1., to.force(), from.force());
    }
    w.thermal.prepare();
    w.d3.resize(n);
    std::copy_n(type, n, w.d3.z.begin());
    w.grad_ha_bohr.resize(n);
    w.forces.resize(n);
    w.dEdh.resize(w.thermal.sys.n_sh);
    w.dEdcn.resize(n);
    occupations_.reserve(w.thermal.sys.n_ao);
    charges_.reserve(n);
    auto* host = ctx.runtime.exec.runtime;
    if (!host) {
        host = &w.local.emplace();
        host->init();
        w.binding.emplace(*host, f);
    }
    w.thermal.scc.build_on(*host);
    // Register nested profiling sites before the first geometry launch.
    Runtime::ScopedPlan prepare_sites(*host, w.thermal.scc.plan());
}

void GFN1::destroy(const DestroyContext& ctx) {
    if (work_ && work_->thermal.scc.execution_plan())
        work_->thermal.scc.destroy_on(work_->local ? *work_->local
                                                   : *ctx.runtime.exec.runtime);
    work_.reset();
}

void GFN1::launch(const LaunchContext& ctx) {
    clear_results_();
    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("GFN1: empty frame");
    if (!work_)
        throw std::logic_error("GFN1: build before launch");
    if (!(mix_beta > 0.0) || mix_beta > 1.0)
        throw std::invalid_argument("GFN1: mix_beta must be in (0, 1]");
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const bool do_f = ctx.forces_requested;
    internal_energy_ = work_->evaluate(ctx, *this, do_f);
    auto& thermal = work_->thermal;
    const auto& out = thermal.out;
    occupations_ = thermal.filling->occ;
    charges_.resize(n_at);
    for (int i = 0; i < n_at; ++i)
        charges_[i] = -thermal.q_at[i];
    auto charge_column = f.span(kAtom_charge);
    for (int i = 0; i < n_at; ++i)
        charge_column[i] = charges_[i] * work_->charge;
    electron_count_ = out.electron_count;
    entropy_ = out.entropy;

    energy_ = internal_energy_ - thermal.filling->ts_eh() * units::kHartreeInEv;
    accept_results_(f);
    scc_residual_ = out.residual;
    scc_iterations_ = out.iterations;
    f.meta.get(kEnergy) += energy_ * work_->energy;
    f.meta.get(kEnergyElectronic) += energy_ * work_->energy;

    if (do_f) {
        const double fac = units::kHartreePerBohrInEvPerAngstrom * work_->force;
        const auto& grad_ha_bohr = work_->grad_ha_bohr;
        for (int a = 0; a < n_at; ++a) {
            fx[a] += static_cast<AccReal>(
                -grad_ha_bohr[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(
                -grad_ha_bohr[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(
                -grad_ha_bohr[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
