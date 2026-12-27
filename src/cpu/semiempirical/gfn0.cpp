/// @file src/cpu/semiempirical/gfn0.cpp
/// GFN0-xTB energy + analytic nuclear gradient (H/C/N/O): Pracht 2019.
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "gfn0_basis.h"

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace {

using internal::AO;
using internal::build_basis;
using internal::dshell_poly;
using internal::pauling_en;
using internal::primitive_overlap;
using internal::primitive_overlap_grad;

using basis_data::Gfn0Element;
using basis_data::kGfn0D4a1;
using basis_data::kGfn0D4a2;
using basis_data::kGfn0D4s8;
using basis_data::kGfn0EvToAu;
using basis_data::kGfn0RepEnScale;
using basis_data::kGfn0SrbPrefactor;
using basis_data::kGfn0SrbShift;

constexpr double kSqrtPi = 1.7724538509055160273;
// Match the XYZ coordinates in the xTB 6.8.0 gradient file. The fitted
// Hamiltonian still uses its own kGfn0EvToAu energy scale.
constexpr double kAatoau = units::kAngstromInBohr;

using Grad3 = std::array<double, 3>;

// The s/p overlap and its first derivative contain at most a cubic
// polynomial times exp(-ab R²/(a+b)). At exponent 80 the Gaussian is
// below 2e-35. Screen both contractions with the same exponent bound.
constexpr double kOverlapExponent = 80.0;

double ao_overlap(const AO& u, const double Ru[3], const AO& v,
                  const double Rv[3], double r2, Grad3* derivative = nullptr) {
    double s = 0;
    for (std::size_t i = 0; i < u.alp.size(); ++i) {
        for (std::size_t j = 0; j < v.alp.size(); ++j) {
            const double a = u.alp[i], b = v.alp[j];
            if (a * b * r2 > kOverlapExponent * (a + b))
                continue;
            const double c = u.cont[i] * v.cont[j];
            if (derivative) {
                double sp, dsp[3];
                primitive_overlap_grad(a, Ru, u.L, b, Rv, v.L, sp, dsp);
                s += c * sp;
                for (int k = 0; k < 3; ++k)
                    (*derivative)[k] += c * dsp[k];
            } else {
                s += c * primitive_overlap(a, Ru, u.L, b, Rv, v.L);
            }
        }
    }
    return s;
}

// dcndr[moved * n_at + cn_atom][xyz] = d CN_{cn_atom} / d R_{moved,xyz}
void coordination_numbers(const std::vector<const Gfn0Element*>& el,
                          const std::vector<Grad3>& xyz, int n_at,
                          std::vector<double>& cn, bool want_grad,
                          std::vector<Grad3>& dcndr) {
    constexpr double kcn = 7.5;
    constexpr double cutoff = 40.0;
    constexpr double cnmax = 8.0;
    cn.assign(static_cast<std::size_t>(n_at), 0.0);
    if (want_grad)
        dcndr.assign(static_cast<std::size_t>(n_at)
                         * static_cast<std::size_t>(n_at),
                     Grad3{0, 0, 0});
    const double cut2 = cutoff * cutoff;
    for (int i = 0; i < n_at; ++i) {
        const double ri =
            el[static_cast<std::size_t>(i)]->rcov_d3_ang * kAatoau * 4.0 / 3.0;
        for (int j = 0; j <= i; ++j) {
            double rij[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k) {
                rij[k] = xyz[static_cast<std::size_t>(i)]
                            [static_cast<std::size_t>(k)]
                         - xyz[static_cast<std::size_t>(j)]
                              [static_cast<std::size_t>(k)];
                r2 += rij[k] * rij[k];
            }
            if (r2 > cut2 || r2 < 1.0e-12)
                continue;
            const double r = std::sqrt(r2);
            const double rj = el[static_cast<std::size_t>(j)]->rcov_d3_ang
                              * kAatoau * 4.0 / 3.0;
            const double r0 = ri + rj;
            const double c = 0.5 * (1.0 + std::erf(-kcn * (r - r0) / r0));
            cn[static_cast<std::size_t>(i)] += c;
            if (i != j)
                cn[static_cast<std::size_t>(j)] += c;
            if (want_grad) {
                const double derf =
                    -kcn / (kSqrtPi * r0)
                    * std::exp(-kcn * kcn * (r - r0) * (r - r0) / (r0 * r0));
                const double invr = 1.0 / r;
                const int n = n_at;
                for (int k = 0; k < 3; ++k) {
                    const double d = derf * rij[k] * invr;
                    dcndr[static_cast<std::size_t>(i * n + i)]
                         [static_cast<std::size_t>(k)] += d;
                    dcndr[static_cast<std::size_t>(j * n + j)]
                         [static_cast<std::size_t>(k)] -= d;
                    dcndr[static_cast<std::size_t>(i * n + j)]
                         [static_cast<std::size_t>(k)] += d;
                    dcndr[static_cast<std::size_t>(j * n + i)]
                         [static_cast<std::size_t>(k)] -= d;
                }
            }
        }
    }
    const double logcut = std::log(1.0 + std::exp(cnmax));
    for (int i = 0; i < n_at; ++i) {
        const double cni = cn[static_cast<std::size_t>(i)];
        if (want_grad) {
            const double dcut =
                std::exp(cnmax) / (std::exp(cnmax) + std::exp(cni));
            for (int m = 0; m < n_at; ++m) {
                auto& g = dcndr[static_cast<std::size_t>(m * n_at + i)];
                g[0] *= dcut;
                g[1] *= dcut;
                g[2] *= dcut;
            }
        }
        cn[static_cast<std::size_t>(i)] =
            logcut - std::log(1.0 + std::exp(cnmax - cni));
    }
}

struct Workspace {
    std::span<double> lu;
    std::span<int> pivots;
    std::span<Grad3> residual_derivative;
    std::span<double> extent, gradient, cn_gradient, lambda;
};

void eeq_charges(const std::vector<const Gfn0Element*>& el,
                 const std::vector<Grad3>& xyz, int n_at, int chrg,
                 const std::vector<double>& cn, std::vector<double>& qat,
                 double& e_ies, bool want_grad, const std::vector<Grad3>& dcndr,
                 std::vector<Grad3>& g, const Workspace& work) {
    const int ndim = n_at + 1;
    linalg::RealMatrix J = xt::zeros<double>({ndim, ndim});
    linalg::RealVector x = xt::zeros<double>({ndim});
    std::vector<double> dxdcn(static_cast<std::size_t>(n_at), 0.0);
    for (int i = 0; i < n_at; ++i) {
        const auto& ei = *el[static_cast<std::size_t>(i)];
        const double tmp =
            ei.eeq_kcn / (std::sqrt(cn[static_cast<std::size_t>(i)]) + 1.0e-14);
        x(i) = -ei.eeq_chi + tmp * cn[static_cast<std::size_t>(i)];
        dxdcn[static_cast<std::size_t>(i)] = 0.5 * tmp;
        const double gii = std::sqrt(0.5) / ei.eeq_alp;
        J(i, i) = 2.0 / kSqrtPi * gii + ei.eeq_gam;
        J(i, n_at) = 1.0;
        J(n_at, i) = 1.0;
        for (int j = 0; j < i; ++j) {
            const auto& ej = *el[static_cast<std::size_t>(j)];
            double r2 = 0;
            for (int k = 0; k < 3; ++k) {
                const double d = xyz[static_cast<std::size_t>(i)]
                                    [static_cast<std::size_t>(k)]
                                 - xyz[static_cast<std::size_t>(j)]
                                      [static_cast<std::size_t>(k)];
                r2 += d * d;
            }
            const double r = std::sqrt(r2);
            const double gij =
                1.0
                / std::sqrt(ei.eeq_alp * ei.eeq_alp + ej.eeq_alp * ej.eeq_alp);
            const double t = std::erf(gij * r) / r;
            J(i, j) = t;
            J(j, i) = t;
        }
    }
    x(n_at) = static_cast<double>(chrg);
    J(n_at, n_at) = 0.0;
    std::copy_n(J.data(), J.size(), work.lu.data());
    linalg::RealVector q = x;
    if (cxxlapack::gesv(ndim, 1, work.lu.data(), ndim, work.pivots.data(),
                        q.data(), ndim)
        != 0)
        throw std::runtime_error("GFN0: singular EEQ matrix");
    qat.resize(static_cast<std::size_t>(n_at));
    for (int i = 0; i < n_at; ++i)
        qat[static_cast<std::size_t>(i)] = q(i);
    linalg::RealVector Jq = xt::linalg::dot(J, q);
    e_ies = 0;
    for (int i = 0; i < ndim; ++i)
        e_ies += q(i) * (0.5 * Jq(i) - x(i));
    if (!want_grad)
        return;

    // Same [moved * n_at + atom] layout as dcndr. The charge constraint
    // is independent of geometry, so it needs no derivative column.
    auto& djdr = work.residual_derivative;
    std::fill_n(djdr.begin(), dcndr.size(), Grad3{});
    std::vector<Grad3> djdtr(static_cast<std::size_t>(n_at), Grad3{0, 0, 0});
    for (int i = 0; i < n_at; ++i) {
        const auto& ei = *el[static_cast<std::size_t>(i)];
        for (int j = 0; j < i; ++j) {
            const auto& ej = *el[static_cast<std::size_t>(j)];
            double vec[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k) {
                // vec = R_j - R_i (pprcht)
                vec[k] = xyz[static_cast<std::size_t>(j)]
                            [static_cast<std::size_t>(k)]
                         - xyz[static_cast<std::size_t>(i)]
                              [static_cast<std::size_t>(k)];
                r2 += vec[k] * vec[k];
            }
            const double gij2 =
                1.0 / (ei.eeq_alp * ei.eeq_alp + ej.eeq_alp * ej.eeq_alp);
            const double g1 = std::erf(std::sqrt(gij2 * r2)) / std::sqrt(r2);
            const double pref =
                (2.0 * std::sqrt(gij2) * std::exp(-gij2 * r2) / kSqrtPi - g1)
                / r2;
            double dG[3] = {pref * vec[0], pref * vec[1], pref * vec[2]};
            const double qi = q(i);
            const double qj = q(j);
            for (int k = 0; k < 3; ++k) {
                djdr[static_cast<std::size_t>(i * n_at + j)]
                    [static_cast<std::size_t>(k)] -= dG[k] * qi;
                djdr[static_cast<std::size_t>(j * n_at + i)]
                    [static_cast<std::size_t>(k)] += dG[k] * qj;
                djdtr[static_cast<std::size_t>(j)]
                     [static_cast<std::size_t>(k)] += dG[k] * qi;
                djdtr[static_cast<std::size_t>(i)]
                     [static_cast<std::size_t>(k)] -= dG[k] * qj;
            }
        }
    }
    for (int iat = 0; iat < n_at; ++iat) {
        const double dx = dxdcn[static_cast<std::size_t>(iat)];
        for (int moved = 0; moved < n_at; ++moved) {
            const auto index = static_cast<std::size_t>(moved * n_at + iat);
            for (std::size_t k = 0; k < 3; ++k)
                djdr[index][k] -= dx * dcndr[index][k];
        }
    }
    for (int moved = 0; moved < n_at; ++moved) {
        for (int col = 0; col < n_at; ++col) {
            const auto& dr = djdr[static_cast<std::size_t>(moved * n_at + col)];
            for (std::size_t k = 0; k < 3; ++k)
                g[static_cast<std::size_t>(moved)][k] += dr[k] * q(col);
        }
    }
    for (int iat = 0; iat < n_at; ++iat) {
        for (int k = 0; k < 3; ++k)
            djdr[static_cast<std::size_t>(iat * n_at + iat)]
                [static_cast<std::size_t>(k)] +=
                djdtr[static_cast<std::size_t>(iat)]
                     [static_cast<std::size_t>(k)];
    }
}

double repulsion_energy(const std::vector<const Gfn0Element*>& el,
                        const std::vector<Grad3>& xyz, int n_at, bool want_grad,
                        std::vector<Grad3>& g) {
    double erep = 0;
    constexpr double rthr = 1600.0;
    for (int i = 0; i < n_at; ++i) {
        const auto& ei = *el[static_cast<std::size_t>(i)];
        for (int j = 0; j < i; ++j) {
            const auto& ej = *el[static_cast<std::size_t>(j)];
            double rij[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k) {
                rij[k] = xyz[static_cast<std::size_t>(i)]
                            [static_cast<std::size_t>(k)]
                         - xyz[static_cast<std::size_t>(j)]
                              [static_cast<std::size_t>(k)];
                r2 += rij[k] * rij[k];
            }
            if (r2 > rthr || r2 < 1.0e-6)
                continue;
            const double r = std::sqrt(r2);
            const double den2 =
                (ei.en_ham - ej.en_ham) * (ei.en_ham - ej.en_ham);
            const double den4 = den2 * den2;
            const double alpha =
                std::sqrt(ei.rep_alpha * ej.rep_alpha)
                * (1.0 + (0.01 * den2 + 0.01 * den4) * kGfn0RepEnScale);
            const double repab = ei.zeff * ej.zeff;
            const double r2top34 = std::pow(r2, 0.75);
            const double expterm = std::exp(-alpha * r2top34) * repab;
            erep += expterm / r;
            if (want_grad) {
                const double r2top34top2 = r2top34 * r2top34;
                const double dtmp =
                    expterm * (1.5 * alpha * r2top34 + 1.0) / r2top34top2;
                for (int k = 0; k < 3; ++k) {
                    g[static_cast<std::size_t>(i)]
                     [static_cast<std::size_t>(k)] -= dtmp * rij[k];
                    g[static_cast<std::size_t>(j)]
                     [static_cast<std::size_t>(k)] += dtmp * rij[k];
                }
            }
        }
    }
    return erep;
}

double srb_energy(const std::vector<const Gfn0Element*>& el,
                  const std::vector<Grad3>& xyz, int n_at,
                  const std::vector<double>& cn, bool want_grad,
                  const std::vector<Grad3>& dcndr, std::vector<Grad3>& g) {
    double esrb = 0;
    for (int i = 0; i < n_at; ++i) {
        const int zi = el[static_cast<std::size_t>(i)]->z;
        if (!internal::srb_element(zi))
            continue;
        for (int j = i + 1; j < n_at; ++j) {
            const int zj = el[static_cast<std::size_t>(j)]->z;
            if (!internal::srb_pair(zi, zj))
                continue;
            double rij[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k) {
                rij[k] = xyz[static_cast<std::size_t>(i)]
                            [static_cast<std::size_t>(k)]
                         - xyz[static_cast<std::size_t>(j)]
                              [static_cast<std::size_t>(k)];
                r2 += rij[k] * rij[k];
            }
            if (r2 > 200.0)
                continue;
            const auto& ei = *el[static_cast<std::size_t>(i)];
            const auto& ej = *el[static_cast<std::size_t>(j)];
            const double ra = ei.srb_r0
                              + ei.srb_cnfak * cn[static_cast<std::size_t>(i)]
                              + kGfn0SrbShift;
            const double rb = ej.srb_r0
                              + ej.srb_cnfak * cn[static_cast<std::size_t>(j)]
                              + kGfn0SrbShift;
            const double ff = internal::srb_scale(ei.srb_en, ej.srb_en);
            const double rab0 = (ra + rb) * ff;
            const double rab = std::sqrt(r2);
            const double dr = rab - rab0;
            const double pre =
                internal::srb_steepness(pauling_en(zi), pauling_en(zj));
            const double expterm = kGfn0SrbPrefactor * std::exp(-pre * dr * dr);
            esrb += expterm;
            if (want_grad) {
                const double dtmp = 2.0 * pre * dr * expterm;
                const double invrab = 1.0 / rab;
                for (int k = 0; k < 3; ++k) {
                    g[static_cast<std::size_t>(i)]
                     [static_cast<std::size_t>(k)] -= dtmp * rij[k] * invrab;
                    g[static_cast<std::size_t>(j)]
                     [static_cast<std::size_t>(k)] += dtmp * rij[k] * invrab;
                }
                // dE/d rab0 = dtmp; rab0 = ff*(r0i(CN_i)+r0j(CN_j))
                for (int moved = 0; moved < n_at; ++moved) {
                    const auto& dci =
                        dcndr[static_cast<std::size_t>(moved * n_at + i)];
                    const auto& dcj =
                        dcndr[static_cast<std::size_t>(moved * n_at + j)];
                    for (int k = 0; k < 3; ++k) {
                        const double drab0 =
                            ff
                            * (ei.srb_cnfak * dci[static_cast<std::size_t>(k)]
                               + ej.srb_cnfak
                                     * dcj[static_cast<std::size_t>(k)]);
                        g[static_cast<std::size_t>(moved)]
                         [static_cast<std::size_t>(k)] += dtmp * drab0;
                    }
                }
            }
        }
    }
    return esrb;
}

void self_energies(const std::vector<const Gfn0Element*>& el, int n_at,
                   const std::vector<double>& cn,
                   const std::vector<double>& qat,
                   std::vector<std::array<double, 2>>& se,
                   std::vector<std::array<double, 2>>& dSEdcn,
                   std::vector<std::array<double, 2>>& dSEdq, bool want_grad) {
    se.resize(static_cast<std::size_t>(n_at));
    if (want_grad) {
        dSEdcn.resize(static_cast<std::size_t>(n_at));
        dSEdq.resize(static_cast<std::size_t>(n_at));
    }
    for (int a = 0; a < n_at; ++a) {
        const auto& e = *el[static_cast<std::size_t>(a)];
        const double cna = cn[static_cast<std::size_t>(a)];
        const double qa = qat[static_cast<std::size_t>(a)];
        for (int sh = 0; sh < e.n_shell; ++sh) {
            se[static_cast<std::size_t>(a)][static_cast<std::size_t>(sh)] =
                e.self_e[sh] - e.k_cn[sh] * cna - e.k_q_shell[sh] * qa
                - e.k_q_atom * qa * qa;
            if (want_grad) {
                dSEdcn[static_cast<std::size_t>(a)]
                      [static_cast<std::size_t>(sh)] = -e.k_cn[sh];
                dSEdq[static_cast<std::size_t>(a)]
                     [static_cast<std::size_t>(sh)] =
                         -e.k_q_shell[sh] - 2.0 * e.k_q_atom * qa;
            }
        }
    }
}

double eht_energy(const std::vector<const Gfn0Element*>& el,
                  const std::vector<Grad3>& xyz, int n_at,
                  const std::vector<AO>& aos,
                  const std::vector<std::array<double, 2>>& se, int n_occ,
                  bool want_grad,
                  const std::vector<std::array<double, 2>>& dSEdcn,
                  const std::vector<std::array<double, 2>>& dSEdq,
                  const std::vector<Grad3>& dcndr, const Workspace& work,
                  std::vector<Grad3>& g) {
    const int nao = static_cast<int>(aos.size());
    linalg::RealMatrix H = xt::zeros<double>({nao, nao});
    linalg::RealMatrix S = xt::zeros<double>({nao, nao});
    // R² > 80/min(a) + 80/min(b) excludes every primitive pair.
    const auto extent = work.extent.first(aos.size());
    std::transform(aos.begin(), aos.end(), extent.begin(), [](const AO& ao) {
        return kOverlapExponent
               / *std::min_element(ao.alp.begin(), ao.alp.end());
    });
    const auto distance_squared = [](const double* Ri, const double* Rj) {
        double r2 = 0;
        for (int k = 0; k < 3; ++k) {
            const double d = Ri[k] - Rj[k];
            r2 += d * d;
        }
        return r2;
    };
    // Each AO pair owns both symmetric entries. Distribute the triangular
    // rows cyclically to balance the number of overlap integrals.
#pragma omp parallel for schedule(static, 1) if (nao > 64)
    for (int mu = 0; mu < nao; ++mu) {
        const auto& u = aos[static_cast<std::size_t>(mu)];
        const double hii = se[static_cast<std::size_t>(u.atom)]
                             [static_cast<std::size_t>(u.shell)];
        S(mu, mu) = 1.0;
        H(mu, mu) = hii;
        for (int nu = 0; nu < mu; ++nu) {
            const auto& v = aos[static_cast<std::size_t>(nu)];
            if (u.atom == v.atom)
                continue;
            const auto& ei = *el[static_cast<std::size_t>(u.atom)];
            const auto& ej = *el[static_cast<std::size_t>(v.atom)];
            const double* Ri = xyz[static_cast<std::size_t>(u.atom)].data();
            const double* Rj = xyz[static_cast<std::size_t>(v.atom)].data();
            const double r2 = distance_squared(Ri, Rj);
            if (r2 > extent[mu] + extent[nu])
                continue;
            const double r = std::sqrt(r2);
            const double sij = ao_overlap(u, Ri, v, Rj, r2);
            const double km =
                internal::hamiltonian_scale(u, v, ei.en_ham - ej.en_ham);
            const double hjj = se[static_cast<std::size_t>(v.atom)]
                                 [static_cast<std::size_t>(v.shell)];
            const double hav = 0.5 * km * (hii + hjj);
            const double rr = ei.rad_ang * kAatoau + ej.rad_ang * kAatoau;
            const double rrab = r / rr;
            const double rf1 =
                1.0 + 0.01 * ei.shell_poly[u.ang] * std::sqrt(rrab);
            const double rf2 =
                1.0 + 0.01 * ej.shell_poly[v.ang] * std::sqrt(rrab);
            const double shpoly = rf1 * rf2;
            S(mu, nu) = S(nu, mu) = sij;
            H(mu, nu) = H(nu, mu) = hav * shpoly * sij;
        }
    }
    linalg::GeneralizedEigenSolver solver(nao);
    solver.solve(H, S);
    const auto& eps = solver.eigenvalues();
    const auto& C = solver.eigenvectors();
    double e_ev = 0;
    for (int o = 0; o < n_occ; ++o)
        e_ev += 2.0 * eps(o);
    const double e_ha = e_ev * kGfn0EvToAu;
    if (!want_grad)
        return e_ha;

    // H and S are dead after diagonalization. Reuse their storage for
    // 2 C_occ diag(eps in Hartree) and its product W with C_occ^T.
    auto& weighted = H;
    auto& W = S;
    for (int o = 0; o < n_occ; ++o) {
        const double weight = 2.0 * eps(o) * kGfn0EvToAu;
        for (int mu = 0; mu < nao; ++mu)
            weighted(mu, o) = weight * C(mu, o);
    }
    linalg::internal::gemm('N', 'T', nao, nao, n_occ, 1.0, weighted.data(), nao,
                           C.data(), nao, 0.0, W.data(), nao);
    // The gradient reads only P(mu, nu) for nu <= mu. Once W is complete,
    // overwrite the weighted coefficients with that triangle of 2 Cocc Cocc^T.
    auto& P = H;
    linalg::internal::syrk_lower('N', nao, n_occ, 2.0, C.data(), nao, 0.0,
                                 P.data(), nao);

    // Reflection through a common Cartesian plane leaves H and S invariant.
    // Only the normal p orbital is odd. P and W therefore have no elements
    // between opposite parities, even if the eigensolver mixes in roundoff.
    std::array<int, 4> parity{};
    for (int axis = 0; axis < 3; ++axis)
        if (std::all_of(xyz.begin(), xyz.end(), [&](const Grad3& r) {
                return r[axis] == xyz.front()[axis];
            }))
            parity[axis + 1] = axis + 1;

    // Each pair contributes to both atoms. Reduce the Cartesian, CN and
    // charge derivatives together before the single EEQ adjoint solve.
    const auto n = static_cast<std::size_t>(n_at);
    double* direct = work.gradient.data();
    double* dHdcn = work.cn_gradient.data();
    double* dHdq = work.lambda.data();
    std::fill_n(direct, 3 * n, 0.0);
    std::fill_n(dHdcn, n, 0.0);
    std::fill_n(dHdq, n + 1, 0.0);
#if defined(_OPENMP) && _OPENMP >= 201511
#pragma omp parallel for schedule(static, 1) if (nao > 64)                     \
    reduction(+ : direct[ : 3 * n_at], dHdcn[ : n_at], dHdq[ : n_at])
#endif
    for (int mu = 0; mu < nao; ++mu) {
        const auto& u = aos[static_cast<std::size_t>(mu)];
        const int iat = u.atom;
        const double Pii = P(mu, mu) * kGfn0EvToAu;
        dHdcn[static_cast<std::size_t>(iat)] +=
            Pii
            * dSEdcn[static_cast<std::size_t>(iat)]
                    [static_cast<std::size_t>(u.shell)];
        dHdq[static_cast<std::size_t>(iat)] +=
            Pii
            * dSEdq[static_cast<std::size_t>(iat)]
                   [static_cast<std::size_t>(u.shell)];
        const double hii = se[static_cast<std::size_t>(iat)]
                             [static_cast<std::size_t>(u.shell)];
        for (int nu = 0; nu < mu; ++nu) {
            const auto& v = aos[static_cast<std::size_t>(nu)];
            const int jat = v.atom;
            if (jat == iat || parity[u.L] != parity[v.L])
                continue;
            const auto& ei = *el[static_cast<std::size_t>(iat)];
            const auto& ej = *el[static_cast<std::size_t>(jat)];
            const double* Ri = xyz[static_cast<std::size_t>(iat)].data();
            const double* Rj = xyz[static_cast<std::size_t>(jat)].data();
            const double r2 = distance_squared(Ri, Rj);
            if (r2 > extent[mu] + extent[nu])
                continue;
            const double km =
                internal::hamiltonian_scale(u, v, ei.en_ham - ej.en_ham);
            const double hjj = se[static_cast<std::size_t>(jat)]
                                 [static_cast<std::size_t>(v.shell)];
            const double hav = 0.5 * km * (hii + hjj);
            double shpoly = 0;
            double dsh[3];
            dshell_poly(ei.shell_poly[u.ang], ej.shell_poly[v.ang],
                        ei.rad_ang * kAatoau, ej.rad_ang * kAatoau, Ri, Rj,
                        shpoly, dsh);
            Grad3 ds{};
            const double sij = ao_overlap(u, Ri, v, Rj, r2, &ds);
            const double Pij = P(mu, nu) * kGfn0EvToAu;
            const double Hij = hav * shpoly;
            const double HPij = Hij * Pij;
            const double stmp = 2.0 * (HPij - W(nu, mu));
            // Differentiate the polynomial directly, including at its zeros.
            const double H0sr = 2.0 * hav * Pij * sij;
            for (int k = 0; k < 3; ++k) {
                const double component = stmp * ds[k] + H0sr * dsh[k];
                direct[3 * iat + k] += component;
                direct[3 * jat + k] -= component;
            }
            const double HPkm = km * shpoly * Pij * sij;
            dHdcn[static_cast<std::size_t>(iat)] +=
                HPkm
                * dSEdcn[static_cast<std::size_t>(iat)]
                        [static_cast<std::size_t>(u.shell)];
            dHdcn[static_cast<std::size_t>(jat)] +=
                HPkm
                * dSEdcn[static_cast<std::size_t>(jat)]
                        [static_cast<std::size_t>(v.shell)];
            dHdq[static_cast<std::size_t>(iat)] +=
                HPkm
                * dSEdq[static_cast<std::size_t>(iat)]
                       [static_cast<std::size_t>(u.shell)];
            dHdq[static_cast<std::size_t>(jat)] +=
                HPkm
                * dSEdq[static_cast<std::size_t>(jat)]
                       [static_cast<std::size_t>(v.shell)];
        }
    }
    // J q = x, so dE/dq · dq = -lambda^T (dJ q - dx). The constraint
    // multiplier has zero energy sensitivity. Reuse the charge solve's LU.
    const int ndim = n_at + 1;
    if (cxxlapack::getrs('T', ndim, 1, work.lu.data(), ndim, work.pivots.data(),
                         dHdq, ndim)
        != 0)
        throw std::runtime_error("GFN0: EEQ adjoint solve failed");
    for (int moved = 0; moved < n_at; ++moved) {
        for (int k = 0; k < 3; ++k)
            g[static_cast<std::size_t>(moved)][static_cast<std::size_t>(k)] +=
                direct[3 * moved + k];
        for (int a = 0; a < n_at; ++a) {
            const auto index = static_cast<std::size_t>(moved * n_at + a);
            const auto& dr = work.residual_derivative[index];
            for (std::size_t k = 0; k < 3; ++k)
                g[static_cast<std::size_t>(moved)][k] +=
                    dcndr[index][k] * dHdcn[a] - dr[k] * dHdq[a];
        }
    }
    return e_ha;
}

double energy_gfn0(std::vector<double>& qat, const StorageReal* x,
                   const StorageReal* y, const StorageReal* z, const int* type,
                   int n_at, int chrg, bool want_grad, std::vector<Grad3>& g,
                   const Workspace& work) {
    std::vector<const Gfn0Element*> el;
    const auto n_elec = internal::resolve_elements(
        {type, static_cast<std::size_t>(n_at)}, chrg, el);
    if (n_elec <= 0 || n_elec % 2 != 0)
        throw std::runtime_error(
            "GFN0: nonpositive or odd valence electron count not supported");

    std::vector<AO> aos;
    build_basis(el, n_at, aos);
    if (n_elec / 2 > static_cast<std::int64_t>(aos.size()))
        throw std::runtime_error(
            "GFN0: occupied orbital count exceeds basis size");
    const int n_occ = static_cast<int>(n_elec / 2);

    std::vector<Grad3> xyz(static_cast<std::size_t>(n_at));
    for (int a = 0; a < n_at; ++a) {
        xyz[static_cast<std::size_t>(a)] = {static_cast<double>(x[a]) * kAatoau,
                                            static_cast<double>(y[a]) * kAatoau,
                                            static_cast<double>(z[a])
                                                * kAatoau};
    }

    if (want_grad)
        g.assign(static_cast<std::size_t>(n_at), Grad3{});
    std::vector<double> cn;
    std::vector<Grad3> dcndr;
    coordination_numbers(el, xyz, n_at, cn, want_grad, dcndr);
    double e_ies = 0;
    eeq_charges(el, xyz, n_at, chrg, cn, qat, e_ies, want_grad, dcndr, g, work);
    const double e_rep = repulsion_energy(el, xyz, n_at, want_grad, g);
    const double e_srb = srb_energy(el, xyz, n_at, cn, want_grad, dcndr, g);

    std::vector<int> Z(static_cast<std::size_t>(n_at));
    for (int a = 0; a < n_at; ++a)
        Z[static_cast<std::size_t>(a)] = type[a];
    const double cell[3] = {1.0, 1.0, 1.0};
    double e_d4 = 0;
    if (want_grad) {
        const auto d4 = cpu::scf::dftd4(
            Z, xyz, cell, /*periodic=*/false, /*s6=*/1.0, kGfn0D4s8, kGfn0D4a1,
            kGfn0D4a2, /*ga=*/3.0, /*gc=*/2.0, /*wf=*/6.0,
            static_cast<double>(chrg), /*cn_cut=*/30.0, /*disp2_cut=*/60.0,
            /*s9=*/0.0);
        e_d4 = d4.energy;
        for (int a = 0; a < n_at; ++a) {
            g[static_cast<std::size_t>(a)][0] -=
                d4.forces[static_cast<std::size_t>(a)][0];
            g[static_cast<std::size_t>(a)][1] -=
                d4.forces[static_cast<std::size_t>(a)][1];
            g[static_cast<std::size_t>(a)][2] -=
                d4.forces[static_cast<std::size_t>(a)][2];
        }
    } else {
        e_d4 = cpu::scf::dftd4_energy(
            Z, xyz, cell, /*periodic=*/false, /*s6=*/1.0, kGfn0D4s8, kGfn0D4a1,
            kGfn0D4a2, /*ga=*/3.0, /*gc=*/2.0, /*wf=*/6.0,
            static_cast<double>(chrg), /*cn_cut=*/30.0, /*disp2_cut=*/60.0,
            /*s9=*/0.0);
    }

    std::vector<std::array<double, 2>> se, dSEdcn, dSEdq;
    self_energies(el, n_at, cn, qat, se, dSEdcn, dSEdq, want_grad);
    const double e_h0 = eht_energy(el, xyz, n_at, aos, se, n_occ, want_grad,
                                   dSEdcn, dSEdq, dcndr, work, g);
    return e_h0 + e_rep + e_ies + e_d4 + e_srb;
}

} // namespace

void GFN0::build(const BuildContext& ctx) {
    const auto n = static_cast<std::size_t>(ctx.frame.nlocal());
    eeq_lu_.resize((n + 1) * (n + 1));
    eeq_pivots_.resize(n + 1);
    residual_derivative_.resize(n * n);
    // H has two s functions, C/N/O have one s and three p functions.
    extent_.resize(4 * n);
    // Forces can be enabled between launches without rebuilding.
    gradient_.resize(3 * n);
    cn_gradient_.resize(n);
    lambda_.resize(n + 1);
}

void GFN0::launch(const LaunchContext& ctx) {
    if (units::needs_conversion(ctx.frame, "electronic")) {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch({ctx.runtime, native, ctx.stage, ctx.step,
                    ctx.forces_requested, ctx.stress_requested});
        });
        return;
    }

    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("GFN0: empty frame");

    if (static_cast<std::size_t>(n_at) > cn_gradient_.size())
        throw std::logic_error("GFN0: rebuild after increasing the atom count");

    const auto type = f.span(kAtom_atomic_number);
    StorageReal* x = f.span(kAtom_x);
    StorageReal* y = f.span(kAtom_y);
    StorageReal* z = f.span(kAtom_z);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);
    double& energy_meta = f.meta.get(kEnergy);

    const bool do_f = with_forces && ctx.forces_requested;
    std::vector<Grad3> grad;
    std::vector<double> qat;
    const double e_ha =
        energy_gfn0(qat, x, y, z, type, n_at, charge, do_f, grad,
                    {eeq_lu_, eeq_pivots_, residual_derivative_, extent_,
                     gradient_, cn_gradient_, lambda_});
    std::copy(qat.begin(), qat.end(), f.span(kAtom_charge).data());
    energy_ = e_ha * units::kHartreeInEv;
    energy_meta += energy_;

    if (do_f) {
        // F[eV/Å] = −(dE_Ha/dR_Bohr) * (Hartree/eV) / a0[Å]
        const double fac = units::kHartreeInEv * kAatoau;
        for (int a = 0; a < n_at; ++a) {
            fx[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][0]
                                          * fac);
            fy[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][1]
                                          * fac);
            fz[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][2]
                                          * fac);
        }
    }
}

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
