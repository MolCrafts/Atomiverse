/// @file src/cpu/semiempirical/gfn0.cpp
/// GFN0-xTB energy + analytic nuclear gradient (H/C/N/O/F/P/S/Cl): Pracht 2019.
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/semiempirical/internal/gfn0_filling.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "gfn0_basis.h"
#include "xtb_system.h"

namespace ATV::cpu::semiempirical
{
namespace
{

using internal::pauling_en;
using internal::ShellOverlap;
using internal::ShellPolynomial;
using internal::basis::Shell;

using basis_data::Gfn0Element;
using basis_data::kGfn0D4a1;
using basis_data::kGfn0D4a2;
using basis_data::kGfn0D4s8;
using basis_data::kGfn0RepEnScale;
using basis_data::kGfn0SrbPrefactor;
using basis_data::kGfn0SrbShift;
using basis_data::kXtbEvInHartree;

constexpr double kSqrtPi = 1.7724538509055160273;
// Bohr radius of the reference gradient coordinates. The fitted
// Hamiltonian still uses its own kXtbEvInHartree energy scale.
constexpr double kAatoau = units::kAngstromInBohr;

using Grad3 = std::array<double, 3>;

// At exponent 80 the Gaussian is below 2e-35. Both contractions
// and the whole-shell extent test use the same bound.
constexpr double kOverlapExponent = 80.0;

// One immutable primitive contraction per element and shell. An instance
// on a particular atom adds its AO offset and its geometry-dependent level.
struct Contraction
{
    Shell shell;
    double extent = 0;
};

struct Gfn0Shell
{
    const Contraction* contraction;
    int atom, ao0, ang, valence;
    double zeta;
    double level, dcn, dq;
};

// dcndr[moved * n_at + cn_atom][xyz] = d CN_{cn_atom} / d R_{moved,xyz}
void coordination_numbers(const std::vector<const Gfn0Element*>& el, const std::vector<Grad3>& xyz, int n_at,
                          std::vector<double>& cn, bool want_grad, std::vector<Grad3>& dcndr)
{
    constexpr double kcn = 7.5;
    constexpr double cutoff = 40.0;
    constexpr double cnmax = 8.0;
    cn.assign(static_cast<std::size_t>(n_at), 0.0);
    if (want_grad)
        dcndr.assign(static_cast<std::size_t>(n_at) * static_cast<std::size_t>(n_at), Grad3{0, 0, 0});
    const double cut2 = cutoff * cutoff;
    for (int i = 0; i < n_at; ++i)
    {
        const double ri = el[static_cast<std::size_t>(i)]->rcov_d3_ang * kAatoau * 4.0 / 3.0;
        for (int j = 0; j <= i; ++j)
        {
            double rij[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                rij[k] = xyz[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -
                         xyz[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];
                r2 += rij[k] * rij[k];
            }
            if (r2 > cut2 || r2 < 1.0e-12)
                continue;
            const double r = std::sqrt(r2);
            const double rj = el[static_cast<std::size_t>(j)]->rcov_d3_ang * kAatoau * 4.0 / 3.0;
            const double r0 = ri + rj;
            const double c = 0.5 * (1.0 + std::erf(-kcn * (r - r0) / r0));
            cn[static_cast<std::size_t>(i)] += c;
            if (i != j)
                cn[static_cast<std::size_t>(j)] += c;
            if (want_grad)
            {
                const double derf = -kcn / (kSqrtPi * r0) * std::exp(-kcn * kcn * (r - r0) * (r - r0) / (r0 * r0));
                const double invr = 1.0 / r;
                const int n = n_at;
                for (int k = 0; k < 3; ++k)
                {
                    const double d = derf * rij[k] * invr;
                    dcndr[static_cast<std::size_t>(i) * n + i][static_cast<std::size_t>(k)] += d;
                    dcndr[static_cast<std::size_t>(j) * n + j][static_cast<std::size_t>(k)] -= d;
                    dcndr[static_cast<std::size_t>(i) * n + j][static_cast<std::size_t>(k)] += d;
                    dcndr[static_cast<std::size_t>(j) * n + i][static_cast<std::size_t>(k)] -= d;
                }
            }
        }
    }
    const double logcut = std::log(1.0 + std::exp(cnmax));
    for (int i = 0; i < n_at; ++i)
    {
        const double cni = cn[static_cast<std::size_t>(i)];
        if (want_grad)
        {
            const double dcut = std::exp(cnmax) / (std::exp(cnmax) + std::exp(cni));
            for (int m = 0; m < n_at; ++m)
            {
                auto& g = dcndr[static_cast<std::size_t>(m) * n_at + i];
                g[0] *= dcut;
                g[1] *= dcut;
                g[2] *= dcut;
            }
        }
        cn[static_cast<std::size_t>(i)] = logcut - std::log(1.0 + std::exp(cnmax - cni));
    }
}

constexpr int kDensityBlock = 128;

struct Workspace
{
    std::span<double> lu;
    std::span<int> pivots;
    std::span<Grad3> residual_derivative;
    std::span<double> gradient, cn_gradient, lambda;
    std::span<Gfn0Shell> shells;
    const std::array<Contraction, 3>* contractions;
    std::vector<const Gfn0Element*>& elements;
    double width_ha;
    std::span<double> scaled;
    std::vector<double>& occupations;
    double& entropy;
};

void eeq_charges(const std::vector<const Gfn0Element*>& el, const std::vector<Grad3>& xyz, int n_at, int chrg,
                 const std::vector<double>& cn, std::vector<double>& qat, double& e_ies, bool want_grad,
                 const std::vector<Grad3>& dcndr, std::vector<Grad3>& g, const Workspace& work)
{
    const int ndim = n_at + 1;
    linalg::RealMatrix J = xt::zeros<double>({ndim, ndim});
    linalg::RealVector x = xt::zeros<double>({ndim});
    std::vector<double> dxdcn(static_cast<std::size_t>(n_at), 0.0);
    for (int i = 0; i < n_at; ++i)
    {
        const auto& ei = *el[static_cast<std::size_t>(i)];
        const double tmp = ei.eeq_kcn / (std::sqrt(cn[static_cast<std::size_t>(i)]) + 1.0e-14);
        x(i) = -ei.eeq_chi + tmp * cn[static_cast<std::size_t>(i)];
        dxdcn[static_cast<std::size_t>(i)] = 0.5 * tmp;
        const double gii = std::sqrt(0.5) / ei.eeq_alp;
        J(i, i) = 2.0 / kSqrtPi * gii + ei.eeq_gam;
        J(i, n_at) = 1.0;
        J(n_at, i) = 1.0;
        for (int j = 0; j < i; ++j)
        {
            const auto& ej = *el[static_cast<std::size_t>(j)];
            double r2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                const double d = xyz[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -
                                 xyz[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];
                r2 += d * d;
            }
            const double r = std::sqrt(r2);
            const double gij = 1.0 / std::sqrt(ei.eeq_alp * ei.eeq_alp + ej.eeq_alp * ej.eeq_alp);
            const double t = std::erf(gij * r) / r;
            J(i, j) = t;
            J(j, i) = t;
        }
    }
    x(n_at) = static_cast<double>(chrg);
    J(n_at, n_at) = 0.0;
    std::copy_n(J.data(), J.size(), work.lu.data());
    linalg::RealVector q = x;
    if (cxxlapack::gesv(ndim, 1, work.lu.data(), ndim, work.pivots.data(), q.data(), ndim) != 0)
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
    const auto& djdr = work.residual_derivative;
    std::fill_n(djdr.begin(), dcndr.size(), Grad3{});
    std::vector<Grad3> djdtr(static_cast<std::size_t>(n_at), Grad3{0, 0, 0});
    for (int i = 0; i < n_at; ++i)
    {
        const auto& ei = *el[static_cast<std::size_t>(i)];
        for (int j = 0; j < i; ++j)
        {
            const auto& ej = *el[static_cast<std::size_t>(j)];
            double vec[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                // vec = R_j - R_i (pprcht)
                vec[k] = xyz[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] -
                         xyz[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
                r2 += vec[k] * vec[k];
            }
            const double gij2 = 1.0 / (ei.eeq_alp * ei.eeq_alp + ej.eeq_alp * ej.eeq_alp);
            const double g1 = std::erf(std::sqrt(gij2 * r2)) / std::sqrt(r2);
            const double pref = (2.0 * std::sqrt(gij2) * std::exp(-gij2 * r2) / kSqrtPi - g1) / r2;
            double dG[3] = {pref * vec[0], pref * vec[1], pref * vec[2]};
            const double qi = q(i);
            const double qj = q(j);
            for (int k = 0; k < 3; ++k)
            {
                djdr[static_cast<std::size_t>(i) * n_at + j][static_cast<std::size_t>(k)] -= dG[k] * qi;
                djdr[static_cast<std::size_t>(j) * n_at + i][static_cast<std::size_t>(k)] += dG[k] * qj;
                djdtr[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] += dG[k] * qi;
                djdtr[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -= dG[k] * qj;
            }
        }
    }
    for (int iat = 0; iat < n_at; ++iat)
    {
        const double dx = dxdcn[static_cast<std::size_t>(iat)];
        for (int moved = 0; moved < n_at; ++moved)
        {
            const auto index = static_cast<std::size_t>(moved) * n_at + iat;
            for (std::size_t k = 0; k < 3; ++k)
                djdr[index][k] -= dx * dcndr[index][k];
        }
    }
    for (int moved = 0; moved < n_at; ++moved)
    {
        for (int col = 0; col < n_at; ++col)
        {
            const auto& dr = djdr[static_cast<std::size_t>(moved) * n_at + col];
            for (std::size_t k = 0; k < 3; ++k)
                g[static_cast<std::size_t>(moved)][k] += dr[k] * q(col);
        }
    }
    for (int iat = 0; iat < n_at; ++iat)
    {
        for (int k = 0; k < 3; ++k)
        {
            djdr[static_cast<std::size_t>(iat) * n_at + iat][static_cast<std::size_t>(k)] +=
                djdtr[static_cast<std::size_t>(iat)][static_cast<std::size_t>(k)];
        }
    }
}

double repulsion_energy(const std::vector<const Gfn0Element*>& el, const std::vector<Grad3>& xyz, int n_at,
                        bool want_grad, std::vector<Grad3>& g)
{
    double erep = 0;
    constexpr double rthr = 1600.0;
    for (int i = 0; i < n_at; ++i)
    {
        const auto& ei = *el[static_cast<std::size_t>(i)];
        for (int j = 0; j < i; ++j)
        {
            const auto& ej = *el[static_cast<std::size_t>(j)];
            double rij[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                rij[k] = xyz[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -
                         xyz[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];
                r2 += rij[k] * rij[k];
            }
            if (r2 > rthr || r2 < 1.0e-6)
                continue;
            const double r = std::sqrt(r2);
            const double den2 = (ei.en_ham - ej.en_ham) * (ei.en_ham - ej.en_ham);
            const double den4 = den2 * den2;
            const double alpha =
                std::sqrt(ei.rep_alpha * ej.rep_alpha) * (1.0 + (0.01 * den2 + 0.01 * den4) * kGfn0RepEnScale);
            const double repab = ei.zeff * ej.zeff;
            const double r2top34 = std::pow(r2, 0.75);
            const double expterm = std::exp(-alpha * r2top34) * repab;
            erep += expterm / r;
            if (want_grad)
            {
                const double r2top34top2 = r2top34 * r2top34;
                const double dtmp = expterm * (1.5 * alpha * r2top34 + 1.0) / r2top34top2;
                for (int k = 0; k < 3; ++k)
                {
                    g[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -= dtmp * rij[k];
                    g[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] += dtmp * rij[k];
                }
            }
        }
    }
    return erep;
}

double srb_energy(const std::vector<const Gfn0Element*>& el, const std::vector<Grad3>& xyz, int n_at,
                  const std::vector<double>& cn, bool want_grad, const std::vector<Grad3>& dcndr, std::vector<Grad3>& g)
{
    double esrb = 0;
    for (int i = 0; i < n_at; ++i)
    {
        const int zi = el[static_cast<std::size_t>(i)]->z;
        if (!internal::srb_element(zi))
            continue;
        for (int j = i + 1; j < n_at; ++j)
        {
            const int zj = el[static_cast<std::size_t>(j)]->z;
            if (!internal::srb_pair(zi, zj))
                continue;
            double rij[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                rij[k] = xyz[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -
                         xyz[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];
                r2 += rij[k] * rij[k];
            }
            if (r2 > 200.0)
                continue;
            const auto& ei = *el[static_cast<std::size_t>(i)];
            const auto& ej = *el[static_cast<std::size_t>(j)];
            const double ra = ei.srb_r0 + ei.srb_cnfak * cn[static_cast<std::size_t>(i)] + kGfn0SrbShift;
            const double rb = ej.srb_r0 + ej.srb_cnfak * cn[static_cast<std::size_t>(j)] + kGfn0SrbShift;
            const double ff = internal::srb_scale(ei.srb_en, ej.srb_en);
            const double rab0 = (ra + rb) * ff;
            const double rab = std::sqrt(r2);
            const double dr = rab - rab0;
            const double pre = internal::srb_steepness(pauling_en(zi), pauling_en(zj));
            const double expterm = kGfn0SrbPrefactor * std::exp(-pre * dr * dr);
            esrb += expterm;
            if (want_grad)
            {
                const double dtmp = 2.0 * pre * dr * expterm;
                const double invrab = 1.0 / rab;
                for (int k = 0; k < 3; ++k)
                {
                    g[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -= dtmp * rij[k] * invrab;
                    g[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] += dtmp * rij[k] * invrab;
                }
                // dE/d rab0 = dtmp; rab0 = ff*(r0i(CN_i)+r0j(CN_j))
                for (int moved = 0; moved < n_at; ++moved)
                {
                    const auto& dci = dcndr[static_cast<std::size_t>(moved) * n_at + i];
                    const auto& dcj = dcndr[static_cast<std::size_t>(moved) * n_at + j];
                    for (int k = 0; k < 3; ++k)
                    {
                        const double drab0 = ff * (ei.srb_cnfak * dci[static_cast<std::size_t>(k)] +
                                                   ej.srb_cnfak * dcj[static_cast<std::size_t>(k)]);
                        g[static_cast<std::size_t>(moved)][static_cast<std::size_t>(k)] += dtmp * drab0;
                    }
                }
            }
        }
    }
    return esrb;
}

// Assembly and response must use the same shell pairs, radial factors
// and primitive screening. Each row visits earlier centres only.
template <class Visit>
void shell_pairs(const std::vector<const Gfn0Element*>& el, const std::vector<Grad3>& xyz,
                 std::span<const Gfn0Shell> shells, int i, Visit visit)
{
    const auto& u = shells[i];
    const auto& a = u.contraction->shell;
    for (int j = 0; j < i; ++j)
    {
        const auto& v = shells[j];
        if (u.atom == v.atom)
            continue;
        double d[3];
        const double r = internal::distance(xyz[u.atom], xyz[v.atom], d);
        if (r * r > u.contraction->extent + v.contraction->extent)
            continue;
        const auto& b = v.contraction->shell;
        const ShellOverlap overlap(a, b, r * r, kOverlapExponent);
        const ShellPolynomial poly(a, b, r);
        const double km = internal::hamiltonian_scale(u, v, el[u.atom]->en_ham - el[v.atom]->en_ham);
        visit(v, overlap, poly, km, d, r);
    }
}

// Sum occupied levels [Eh]. For forces, replace H and S by the density
// and energy-weighted density. The entropy correction enters the total once.
double band_energy(const linalg::GeneralizedEigenSolver& solver, internal::Gfn0Filling filling, bool want_grad,
                   const Workspace& work, linalg::RealMatrix& H, linalg::RealMatrix& S)
{
    const auto& eps = solver.eigenvalues();
    const auto& C = solver.eigenvectors();
    const int nao = static_cast<int>(eps.size());
    auto& occ = work.occupations;
    occ.resize(nao);
    int n_occ = filling.occupied();
    if (work.width_ha > 0)
    {
        // The eigensolver retains C. Borrow the first column of H for alpha.
        work.entropy =
            internal::Gfn1Filling::thermal_occupations({eps.data(), eps.size()}, work.width_ha / kXtbEvInHartree,
                                                       filling.pairs(), n_occ, occ, {H.data(), eps.size()});
        n_occ = nao;
        while (n_occ && occ[n_occ - 1] == 0)
            --n_occ;
    }
    else
    {
        for (int o = 0; o < nao; ++o)
            occ[o] = filling.occupation(o);
    }
    double e_ev = 0;
    for (int o = 0; o < n_occ; ++o)
        e_ev += occ[o] * eps(o);
    const double e_ha = e_ev * kXtbEvInHartree;
    if (!want_grad)
        return e_ha;

    // H and S are dead after diagonalization. Reuse their storage for
    // C_occ diag(f eps in Hartree) and its product W with C_occ^T.
    auto& weighted = H;
    auto& W = S;
    for (int o = 0; o < n_occ; ++o)
    {
        const double weight = occ[o] * eps(o) * kXtbEvInHartree;
        for (int mu = 0; mu < nao; ++mu)
            weighted(mu, o) = weight * C(mu, o);
    }
    linalg::internal::gemm('N', 'T', nao, nao, n_occ, 1.0, weighted.data(), nao, C.data(), nao, 0.0, W.data(), nao);
    // The gradient reads only P(mu, nu) for nu <= mu. Once W is complete,
    // overwrite the weighted coefficients with that triangle of C diag(f) C^T.
    auto& P = H;
    // The occupation response cancels d(TS) at fixed spin counts. Both
    // densities therefore use the same f, including the virtual tails.
    if (work.width_ha > 0)
    {
        for (int first = 0; first < n_occ; first += kDensityBlock)
        {
            const int count = std::min(kDensityBlock, n_occ - first);
            for (int j = 0; j < count; ++j)
            {
                const double weight = std::sqrt(occ[first + j]);
                for (int mu = 0; mu < nao; ++mu)
                    work.scaled[j * nao + mu] = weight * C(mu, first + j);
            }
            linalg::internal::syrk_lower('N', nao, count, 1., work.scaled.data(), nao, first ? 1. : 0., P.data(), nao);
        }
    }
    else
    {
        const int pairs = filling.pairs();
        if (pairs > 0)
            linalg::internal::syrk_lower('N', nao, pairs, 2.0, C.data(), nao, 0.0, P.data(), nao);
        if (pairs < n_occ)
        {
            linalg::internal::syrk_lower('N', nao, n_occ - pairs, 1.0, &C(0, pairs), nao, pairs > 0 ? 1.0 : 0.0,
                                         P.data(), nao);
        }
    }
    return e_ha;
}

double eht_energy(const std::vector<const Gfn0Element*>& el, const std::vector<Grad3>& xyz, int n_at,
                  std::span<const Gfn0Shell> shells, int nao, internal::Gfn0Filling filling, bool want_grad,
                  const std::vector<Grad3>& dcndr, const Workspace& work, std::vector<Grad3>& g)
{
    linalg::RealMatrix H = xt::zeros<double>({nao, nao});
    linalg::RealMatrix S = xt::zeros<double>({nao, nao});
    const int nsh = static_cast<int>(shells.size());
    // Each shell pair owns both symmetric blocks. Contract its primitive
    // pairs once, then evaluate all (2l+1)(2l'+1) real harmonics.
#pragma omp parallel for schedule(static, 1) if (nao > 64)
    for (int i = 0; i < nsh; ++i)
    {
        const auto& u = shells[i];
        const auto& a = u.contraction->shell;
        for (int m = 0; m < a.nao; ++m)
        {
            const int mu = u.ao0 + m;
            S(mu, mu) = 1;
            H(mu, mu) = u.level;
        }
        shell_pairs(el, xyz, shells, i,
                    [&](const Gfn0Shell& v, const ShellOverlap& overlap, const ShellPolynomial& poly, double km,
                        const double* d, double /*r*/) {
                        const auto& b = v.contraction->shell;
                        const double h = 0.5 * km * (u.level + v.level) * poly.a * poly.b;
                        for (int t = 0; t < b.nao; ++t)
                        {
                            const int nu = v.ao0 + t;
                            for (int m = 0; m < a.nao; ++m)
                            {
                                const int mu = u.ao0 + m;
                                const double sij = overlap.value(m, t, d);
                                S(mu, nu) = S(nu, mu) = sij;
                                H(mu, nu) = H(nu, mu) = h * sij;
                            }
                        }
                    });
    }
    linalg::GeneralizedEigenSolver solver(nao);
    solver.solve(H, S);
    const double e_ha = band_energy(solver, filling, want_grad, work, H, S);
    if (!want_grad)
        return e_ha;
    const auto& P = H;
    const auto& W = S;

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
#pragma omp parallel for schedule(static, 1) if (nao > 64)                                                             \
    reduction(+ : direct[ : 3 * n_at], dHdcn[ : n_at], dHdq[ : n_at])
#endif
    for (int i = 0; i < nsh; ++i)
    {
        const auto& u = shells[i];
        const auto& a = u.contraction->shell;
        double population = 0;
        for (int m = 0; m < a.nao; ++m)
            population += P(u.ao0 + m, u.ao0 + m) * kXtbEvInHartree;
        shell_pairs(el, xyz, shells, i,
                    [&](const Gfn0Shell& v, const ShellOverlap& overlap, const ShellPolynomial& poly, double km,
                        const double* d, double r) {
                        const auto& b = v.contraction->shell;
                        const double hav = 0.5 * km * (u.level + v.level);
                        const double h = hav * poly.a * poly.b;
                        Grad3 pair{};
                        double ps = 0;
                        for (int t = 0; t < b.nao; ++t)
                        {
                            const int nu = v.ao0 + t;
                            for (int m = 0; m < a.nao; ++m)
                            {
                                const int mu = u.ao0 + m;
                                double ds[3];
                                const double sij = overlap.value(m, t, d, ds);
                                const double pij = P(mu, nu) * kXtbEvInHartree;
                                ps += pij * sij;
                                const double slope = 2 * (h * pij - W(mu, nu));
                                for (int k = 0; k < 3; ++k)
                                    pair[k] += slope * ds[k];
                            }
                        }
                        // Differentiate the polynomial directly, including at its zeros.
                        const double radial = 2 * hav * ps * poly.slope / r;
                        for (int k = 0; k < 3; ++k)
                        {
                            const double component = pair[k] + radial * d[k];
                            direct[3 * u.atom + k] += component;
                            direct[3 * v.atom + k] -= component;
                        }
                        const double weight = km * poly.a * poly.b * ps;
                        population += weight;
                        dHdcn[v.atom] += weight * v.dcn;
                        dHdq[v.atom] += weight * v.dq;
                    });
        dHdcn[u.atom] += population * u.dcn;
        dHdq[u.atom] += population * u.dq;
    }
    // J q = x, so dE/dq · dq = -lambda^T (dJ q - dx). The constraint
    // multiplier has zero energy sensitivity. Reuse the charge solve's LU.
    const int ndim = n_at + 1;
    if (cxxlapack::getrs('T', ndim, 1, work.lu.data(), ndim, work.pivots.data(), dHdq, ndim) != 0)
        throw std::runtime_error("GFN0: EEQ adjoint solve failed");
    for (int moved = 0; moved < n_at; ++moved)
    {
        for (int k = 0; k < 3; ++k)
            g[static_cast<std::size_t>(moved)][static_cast<std::size_t>(k)] += direct[3 * moved + k];
        for (int a = 0; a < n_at; ++a)
        {
            const auto index = static_cast<std::size_t>(moved) * n_at + a;
            const auto& dr = work.residual_derivative[index];
            for (std::size_t k = 0; k < 3; ++k)
                g[static_cast<std::size_t>(moved)][k] += dcndr[index][k] * dHdcn[a] - dr[k] * dHdq[a];
        }
    }
    return e_ha;
}

double energy_gfn0(std::vector<double>& qat, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                   const int* type, int n_at, int chrg, int multiplicity, bool want_grad, std::vector<Grad3>& g,
                   const Workspace& work)
{
    auto& el = work.elements;
    const auto n_elec = internal::resolve_elements({type, static_cast<std::size_t>(n_at)}, chrg, el);
    int nao = 0;
    std::size_t nsh = 0;
    for (int i = 0; i < n_at; ++i)
    {
        const auto& e = *el[i];
        const auto& contractions = work.contractions[el[i] - basis_data::kGfn0Elements];
        for (int j = 0; j < e.n_shell; ++j)
        {
            work.shells[nsh++] = {&contractions[j], i,           nao,        e.ang[j],       e.valence[j],
                                  e.zeta[j],        e.self_e[j], -e.k_cn[j], -e.k_q_shell[j]};
            nao += contractions[j].shell.nao;
        }
    }
    const internal::Gfn0Filling filling(n_elec, multiplicity - 1, nao);

    std::vector<Grad3> xyz(static_cast<std::size_t>(n_at));
    for (int a = 0; a < n_at; ++a)
    {
        xyz[static_cast<std::size_t>(a)] = {static_cast<double>(x[a]) * kAatoau, static_cast<double>(y[a]) * kAatoau,
                                            static_cast<double>(z[a]) * kAatoau};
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
    if (want_grad)
    {
        const auto d4 =
            cpu::scf::dftd4(Z, xyz, cell, /*periodic=*/false, /*s6=*/1.0, kGfn0D4s8, kGfn0D4a1, kGfn0D4a2, /*ga=*/3.0,
                            /*gc=*/2.0, /*wf=*/6.0, static_cast<double>(chrg), /*cn_cut=*/40.0, /*disp2_cut=*/60.0,
                            /*s9=*/0.0);
        e_d4 = d4.energy;
        for (int a = 0; a < n_at; ++a)
        {
            g[static_cast<std::size_t>(a)][0] -= d4.forces[static_cast<std::size_t>(a)][0];
            g[static_cast<std::size_t>(a)][1] -= d4.forces[static_cast<std::size_t>(a)][1];
            g[static_cast<std::size_t>(a)][2] -= d4.forces[static_cast<std::size_t>(a)][2];
        }
    }
    else
    {
        e_d4 = cpu::scf::dftd4_energy(Z, xyz, cell, /*periodic=*/false, /*s6=*/1.0, kGfn0D4s8, kGfn0D4a1, kGfn0D4a2,
                                      /*ga=*/3.0, /*gc=*/2.0, /*wf=*/6.0, static_cast<double>(chrg), /*cn_cut=*/40.0,
                                      /*disp2_cut=*/60.0,
                                      /*s9=*/0.0);
    }

    for (auto& sh : work.shells.first(nsh))
    {
        const double q = qat[sh.atom];
        const double quadratic = el[sh.atom]->k_q_atom * q;
        sh.level += sh.dcn * cn[sh.atom] + (sh.dq - quadratic) * q;
        sh.dq -= 2 * quadratic;
    }
    const double e_h0 = eht_energy(el, xyz, n_at, work.shells.first(nsh), nao, filling, want_grad, dcndr, work, g);
    return e_h0 + e_rep + e_ies + e_d4 + e_srb;
}

} // namespace

struct GFN0::Basis
{
    std::array<Contraction, 3> contractions[basis_data::kGfn0NElements];
    std::vector<Gfn0Shell> shells;
    std::vector<const Gfn0Element*> elements;
};

GFN0::GFN0(int charge, int multiplicity, double electronic_temperature)
    : charge_(charge), multiplicity_(multiplicity), electronic_temperature_(electronic_temperature)
{
    if (!std::isfinite(electronic_temperature) || electronic_temperature < 0)
        throw std::invalid_argument("GFN0: electronic temperature must be finite and nonnegative [K]");
    if (multiplicity < 1)
        throw std::invalid_argument("GFN0: multiplicity must be positive");
}

double GFN0::last_electron_count() const { return std::accumulate(occupations_.begin(), occupations_.end(), 0.); }

void GFN0::clear_results_()
{
    Semiempirical::clear_results_();
    occupations_.clear();
    entropy_ = 0;
}

void GFN0::build(const BuildContext& ctx)
{
    const auto n = static_cast<std::size_t>(ctx.frame.nlocal());
    // Up to nine orbitals (s, p and d) per atom, even after a change of species.
    occupations_.reserve(9 * n);
    if (electronic_temperature_ > 0.1)
        scaled_.resize(9 * n * std::min<std::size_t>(9 * n, kDensityBlock));
    eeq_lu_.resize((n + 1) * (n + 1));
    eeq_pivots_.resize(n + 1);
    residual_derivative_.resize(n * n);
    basis_ = std::make_shared<Basis>();
    basis_->elements.reserve(n);
    basis_->shells.resize(3 * n);
    for (std::size_t i = 0; i < basis_data::kGfn0NElements; ++i)
    {
        const auto& e = basis_data::kGfn0Elements[i];
        auto& row = basis_->contractions[i];
        for (int j = 0; j < e.n_shell; ++j)
        {
            auto& sh = row[j].shell;
            sh.l = e.ang[j];
            sh.nao = 2 * sh.l + 1;
            sh.rad = e.rad_ang;
            sh.shpoly = 0.01 * e.shell_poly[sh.l];
            internal::basis::fill_shell_prims(sh, e, j, e.valence[j] ? nullptr : &row[0].shell);
            // R² > 80/min(alpha) + 80/min(beta) excludes all primitive pairs.
            row[j].extent = kOverlapExponent / std::ranges::min_element(sh.prim, {}, &internal::basis::Prim::a)->a;
        }
    }
    // A driver phase can request forces at any launch.
    gradient_.resize(3 * n);
    cn_gradient_.resize(n);
    lambda_.resize(n + 1);
}

void GFN0::launch(const LaunchContext& ctx)
{
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch({ctx.runtime, native, ctx.stage, ctx.step, ctx.forces_requested, ctx.stress_requested});
        });
        accept_results_(ctx.frame);
        return;
    }
    const cpu::internal::OpenPositions open(ctx.frame);

    clear_results_();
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

    const bool do_f = ctx.forces_requested;
    std::vector<Grad3> grad;
    const double width =
        electronic_temperature_ > 0.1 ? electronic_temperature_ * internal::Gfn1Filling::reference_kb_eh : 0.;
    const double e_ha =
        energy_gfn0(mutable_charges_(), x, y, z, type, n_at, charge_, multiplicity_, do_f, grad,
                    {eeq_lu_, eeq_pivots_, residual_derivative_, gradient_, cn_gradient_, lambda_, basis_->shells,
                     basis_->contractions, basis_->elements, width, scaled_, occupations_, entropy_});
    std::ranges::copy(last_charges(), f.span(kAtom_charge).data());
    internal_energy_ = e_ha * units::kHartreeInEv;
    set_energy_ev_((e_ha - width * entropy_) * units::kHartreeInEv);
    accept_results_(f);
    f.meta.get(kEnergy) += energy_ev_();
    f.meta.get(kEnergyElectronic) += energy_ev_();

    if (do_f)
    {
        // F[eV/Å] = −(dE_Ha/dR_Bohr) * (Hartree/eV) / a0[Å]
        const double fac = units::kHartreeInEv * kAatoau;
        for (int a = 0; a < n_at; ++a)
        {
            fx[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}

} // namespace ATV::cpu::semiempirical
