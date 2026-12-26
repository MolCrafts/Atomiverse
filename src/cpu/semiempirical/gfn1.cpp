/// @file src/cpu/semiempirical/gfn1.cpp
/// GFN1-xTB energy and analytic nuclear forces (organic H/C/N/O).
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/units/frame.h"
#include "gfn1_basis.h"
#include "gfn1_single_point.h"
#include "gfn1_symmetry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace {

using basis_data::Gfn1Element;
using basis_data::kGfn1D3a1;
using basis_data::kGfn1D3a2;
using basis_data::kGfn1D3k1;
using basis_data::kGfn1D3s6;
using basis_data::kGfn1D3s8;
using basis_data::kGfn1GExp;
using basis_data::kGfn1RepKExp;

constexpr double kPi = 3.14159265358979323846;
constexpr double kA2Bohr = units::kAngstromInBohr;
constexpr double kHa2eV = units::kHartreeInEv;

using internal::basis::cart_pow;
using internal::basis::d3_rcov_bohr;
using internal::basis::element_row;
using internal::basis::fill_shell_prims;
using internal::basis::hscale_pair;
using internal::basis::ov3d;
using internal::basis::Prim;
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
    int pa[3][3] = {}, pb[3][3] = {};
    for (int ia = 0; ia < a.nao; ++ia)
        cart_pow(a.l, ia, pa);
    for (int ib = 0; ib < b.nao; ++ib)
        cart_pow(b.l, ib, pb);
    for (int ia = 0; ia < a.nao; ++ia) {
        for (int ib = 0; ib < b.nao; ++ib) {
            double sij = 0;
            for (const auto& p : a.prim)
                for (const auto& q : b.prim)
                    sij += p.c * q.c
                           * ov3d(pa[ia][0], pa[ia][1], pa[ia][2], p.a, A,
                                  pb[ib][0], pb[ib][1], pb[ib][2], q.a, B);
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
    if (r < 1e-14)
        return 0;
    const double ee = std::exp(-kGfn1D3k1 * (rcovab / r - 1.0));
    return 1.0 / (1.0 + ee);
}

struct Gfn1System {
    int n_at = 0;
    int n_ao = 0;
    int n_sh = 0;
    int n_occ = 0;
    std::vector<const Gfn1Element*> el;
    std::vector<std::array<double, 3>> xyz; // Bohr
    std::vector<double> cn;
    std::vector<Shell> sh;
    std::vector<int> atom_sh0; // first shell of atom
    linalg::RealMatrix S;
    linalg::RealMatrix H0;
    std::vector<double> gamma; // n_sh * n_sh
};

void prepare_basis(Gfn1System& sys, const int* type, int n_at, int charge) {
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
    if (n_elec % 2 != 0)
        throw std::runtime_error(
            "GFN1: closed shell requires an even electron count");
    sys.n_occ = static_cast<int>(n_elec / 2);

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
                -ea.gam3; // xtb uses positive charge, q here is electron excess.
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
            double hij = 0.5 * (si.h + sj.h);
            if (si.atom != sj.atom) {
                const double dx = Ai[0] - Bj[0];
                const double dy = Ai[1] - Bj[1];
                const double dz = Ai[2] - Bj[2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = std::sqrt(r2);
                // tblite get_hamiltonian: rr = sqrt(rab / (rad_i+rad_j))
                // with Pyykkö radii in Bohr (get_atomic_rad).
                const double rr = std::sqrt(r / ((si.rad + sj.rad) * kA2Bohr));
                const double pi = 1.0 + si.shpoly * rr;
                const double pj = 1.0 + sj.shpoly * rr;
                const auto& ea = *sys.el[static_cast<std::size_t>(si.atom)];
                const auto& eb = *sys.el[static_cast<std::size_t>(sj.atom)];
                const int ish =
                    i - sys.atom_sh0[static_cast<std::size_t>(si.atom)];
                const int jsh =
                    j - sys.atom_sh0[static_cast<std::size_t>(sj.atom)];
                hij *= hscale_pair(ea, ish, eb, jsh) * pi * pj;
            }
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
            if (r < 1e-12)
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
    internal::ChargeMixer mixer{0.4, 6};
    std::vector<double> work, q_out, q_at;
    std::vector<xt::blas_index_t> iwork;
    linalg::RealMatrix H, transformed, coefficients, X;
    linalg::RealVector spectrum;
    std::optional<internal::Gfn1Filling> filling;
    double tolerance = 0;
    internal::SccResidual criterion{out.residual, tolerance};
    SccDriver scc;

    void diagonalize() {
        const int n = sys.n_ao;
        const int info = cxxlapack::syevd<xt::blas_index_t>(
            'V', 'L', n, transformed.data(), n, spectrum.data(), work.data(),
            static_cast<xt::blas_index_t>(work.size()), iwork.data(),
            static_cast<xt::blas_index_t>(iwork.size()));
        if (info)
            throw std::runtime_error("GFN1: syevd failed, info="
                                     + std::to_string(info));
    }

    void prepare(double kelvin) {
        const int n = sys.n_ao;
        if (1.0 + 6.0 * n + 2.0 * n * n
            > std::numeric_limits<xt::blas_index_t>::max())
            throw std::length_error(
                "GFN1: eigensolver workspace exceeds LAPACK range");
        for (auto* matrix :
             {&H, &transformed, &coefficients, &X, &out.P, &out.W})
            matrix->resize(sys.S.shape());
        spectrum.resize({static_cast<std::size_t>(n)});
        work.resize(1 + 6 * n + 2 * n * n);
        iwork.resize(3 + 5 * n);
        filling.emplace(n, sys.n_occ, kelvin);
        q_out.resize(sys.n_sh);
        q_at.resize(sys.n_at);
        out.V.resize(sys.n_sh);
        out.q.resize(sys.n_sh);
        mixer.reset(sys.n_sh, 0.4);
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
                    std::copy_n(sys.H0.data(), sys.H0.size(), H.data());
                    for (int i = 0; i < sys.n_sh; ++i) {
                        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                        for (int j = 0; j < sys.n_sh; ++j) {
                            const Shell& sj =
                                sys.sh[static_cast<std::size_t>(j)];
                            const double vij =
                                0.5
                                * (V[static_cast<std::size_t>(i)]
                                   + V[static_cast<std::size_t>(j)]);
                            for (int ia = 0; ia < si.nao; ++ia)
                                for (int ja = 0; ja < sj.nao; ++ja)
                                    H(si.ao0 + ia, sj.ao0 + ja) +=
                                        vij * sys.S(si.ao0 + ia, sj.ao0 + ja);
                        }
                    }
                }});
        scc.on(Phase::diagonalize)
            .add(SccStep{Phase::diagonalize, "scc_diagonalize", [this, n] {
                             using linalg::internal::gemm;
                             gemm('N', 'N', n, n, n, 1., H.data(), n, X.data(),
                                  n, 0., coefficients.data(), n);
                             gemm('T', 'N', n, n, n, 1., X.data(), n,
                                  coefficients.data(), n, 0.,
                                  transformed.data(), n);
                             diagonalize();
                             filling->fill(spectrum);
                             gemm('N', 'N', n, n, n, 1., X.data(), n,
                                  transformed.data(), n, 0.,
                                  coefficients.data(), n);
                             filling->density(coefficients, out.P, false);
                         }});
        scc.on(Phase::charges)
            .add(SccStep{
                Phase::charges, "scc_charges", [this] {
                    auto& q = out.q;
                    out.electron_count = 0;
                    for (int i = 0; i < sys.n_sh; ++i) {
                        const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                        double pop = 0;
                        for (int ia = 0; ia < si.nao; ++ia)
                            for (int nu = 0; nu < sys.n_ao; ++nu)
                                pop += out.P(si.ao0 + ia, nu)
                                       * sys.S(si.ao0 + ia, nu);
                        out.electron_count += pop;
                        // Electron excess Δn = pop − n0 (DFTB2 / GFN2 / tblite SCC).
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
                                           out.q =
                                               criterion.accepts()
                                                   ? q_out
                                                   : mixer.next(out.q, q_out);
                                       }});
        scc.add_criterion_ref(criterion);
    }
    void solve(Runtime& host, int max_scc, double scc_tol, double mix_beta,
               bool want_grad) {
        if (max_scc < 0 || !std::isfinite(scc_tol) || !(scc_tol > 0))
            throw std::invalid_argument(
                "GFN1: invalid SCC budget or tolerance");
        tolerance = scc_tol;
        auto& q = out.q;
        std::fill(q.begin(), q.end(), 0.);
        mixer.reset(sys.n_sh, mix_beta);
        const int n = sys.n_ao;
        // Löwdin S^(-1/2) uses the same lower-triangle solve and scratch as H.
        std::copy_n(sys.S.data(), sys.S.size(), transformed.data());
        diagonalize();
        for (int j = 0; j < n; ++j) {
            const double scale = std::pow(spectrum[j], -0.5);
            if (!std::isfinite(scale))
                throw std::runtime_error(
                    "GFN1: overlap is not positive definite");
            for (int i = 0; i < n; ++i)
                coefficients(i, j) = transformed(i, j) * scale;
        }
        linalg::internal::gemm('N', 'T', n, n, n, 1., coefficients.data(), n,
                               transformed.data(), n, 0., X.data(), n);
        out.residual = 0;
        out.iterations = scc.run_nested(host.context(), host.frame(), max_scc);
        if (!scc.converged())
            throw std::runtime_error(
                "GFN1: SCC did not converge in " + std::to_string(max_scc)
                + " iterations (residual " + std::to_string(out.residual)
                + " e >= scc_tol " + std::to_string(scc_tol)
                + "); raise max_scc or lower mix_beta");

        // At fixed N the occupation derivative cancels against -T dS.
        if (want_grad)
            filling->density(coefficients, out.W, true);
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
    const double rr = std::sqrt(r / ((si.rad + sj.rad) * kA2Bohr));
    const double pi = 1.0 + si.shpoly * rr;
    const double pj = 1.0 + sj.shpoly * rr;
    const auto& ea = *sys.el[static_cast<std::size_t>(si.atom)];
    const auto& eb = *sys.el[static_cast<std::size_t>(sj.atom)];
    const int ish = i - sys.atom_sh0[static_cast<std::size_t>(si.atom)];
    const int jsh = j - sys.atom_sh0[static_cast<std::size_t>(sj.atom)];
    return hscale_pair(ea, ish, eb, jsh) * pi * pj;
}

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

            int pb[3][3] = {};
            for (int ib = 0; ib < sj.nao; ++ib)
                cart_pow(sj.l, ib, pb);
            for (int ia = 0; ia < si.nao; ++ia) {
                for (int ib = 0; ib < sj.nao; ++ib) {
                    double sij = 0;
                    double ds[3] = {0, 0, 0};
                    for (const auto& p : si.prim) {
                        for (const auto& qq : sj.prim) {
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
            if (r < 1e-14)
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
    double length = 1, energy = 1, force = 1;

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
        // The CP2K subset lacks C and N. Use the full molecular BJ references.
        d3.pos = sys.xyz;
        double e_disp = 0;
        std::fill(forces.begin(), forces.end(), std::array<double, 3>{});
        d3.evaluate(gpw::d3_molecular_reference(), kGfn1D3s6, kGfn1D3s8,
                    kGfn1D3a1, kGfn1D3a2, 40., 94.2, e_disp, forces);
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
        return (thermal.out.energy_eh + e_rep + e_disp) * kHa2eV;
    }
};

GFN1::GFN1(int charge, int multiplicity, double kelvin)
    : charge(charge), multiplicity(multiplicity),
      electronic_temperature(kelvin) {
    internal::Gfn1Filling::validate_temperature(kelvin);
}

void GFN1::run(cpu::Frame& frame) {
    cpu::semiempirical::internal::gfn1_single_point(
        frame, with_forces, false,
        [this](cpu::Frame& staged) { cpu::single_point(staged, *this); });
}

void GFN1::forces(cpu::Frame& frame) {
    cpu::semiempirical::internal::gfn1_single_point(
        frame, with_forces, true,
        [this](cpu::Frame& staged) { cpu::single_point(staged, *this); });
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
        prepare_basis(w.thermal.sys, type, n, charge);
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
        w.force = units::convert(1., to.force(), from.force());
    }
    w.thermal.prepare(electronic_temperature);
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
    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("GFN1: empty frame");
    if (!(mix_beta > 0.0) || mix_beta > 1.0)
        throw std::invalid_argument("GFN1: mix_beta must be in (0, 1]");
    if (multiplicity != 1)
        throw std::runtime_error(
            "GFN1: open shell (multiplicity!=1) is not a product path; "
            "closed-shell only (see queue spin-gfn-xtb)");
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const bool do_f = with_forces && ctx.forces_requested;
    internal_energy_ = work_->evaluate(ctx, *this, do_f);
    auto& thermal = work_->thermal;
    const auto& out = thermal.out;
    occupations_ = thermal.filling->occ;
    charges_.resize(n_at);
    for (int i = 0; i < n_at; ++i)
        charges_[i] = -thermal.q_at[i];
    electron_count_ = out.electron_count;
    entropy_ = out.entropy;

    energy_ = internal_energy_
              - units::kB_ev_per_k * electronic_temperature * entropy_;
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
