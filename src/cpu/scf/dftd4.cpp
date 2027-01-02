/// @file cpu/scf/dftd4.cpp
/// @brief DFT-D4 two-body + optional ATM three-body energy/forces
///        (molecular + orthorhombic periodic).
///
/// Algorithm of Caldeweyher et al.: EN-weighted erf CNs, EEQ2019 charges (Ewald
/// A-matrix when periodic), BJ-damped pair sum over lattice images. ATM (`s9`)
/// uses the neutral C6 reweight.
///
/// Forces are fully analytic. Two-body: explicit BJ pair derivatives, the
/// CN_d4 chain through reference Gaussian weights, and an EEQ adjoint for
/// charge response (A λ = ∂E/∂q). ATM (`s9 ≠ 0`): explicit triple-geometry
/// derivatives of the damped Axilrod–Teller angle term plus the C9 → C6 → CN_d4
/// chain; the neutral-charge reweight is geometry-independent, so the ATM leg
/// needs no EEQ adjoint.

#include "atomiverse/cpu/scf/dftd4.h"
#include "internal/d4_basis.h"
#include "internal/d4_neighbors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/dftd4_tables.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"

namespace ATV::cpu::scf
{
namespace
{

using internal::d4_idx2;
using internal::d4_idx_aiw;
using internal::d4_idx_sec;
using internal::kD4Alphaiw;
using internal::kD4Ascale;
using internal::kD4Clsh;
using internal::kD4Clsq;
using internal::kD4EeqChi;
using internal::kD4EeqEta;
using internal::kD4EeqKcn;
using internal::kD4EeqRad;
using internal::kD4En;
using internal::kD4Hardness;
using internal::kD4Hcount;
using internal::kD4MaxElem;
using internal::kD4MaxRef;
using internal::kD4NFreq;
using internal::kD4NRef;
using internal::kD4R4r2;
using internal::kD4Rcov;
using internal::kD4RefCn;
using internal::kD4RefCovCn;
using internal::kD4RefSys;
using internal::kD4SecAiw;
using internal::kD4Sscale;
using internal::kD4Zeff;

constexpr double kSqrtPi = 1.7724538509055160273;
constexpr double kSqrt2Pi = 0.79788456080286535588; // sqrt(2/pi)
constexpr double kThoPi = 3.0 / units::pi;
constexpr double kKcn = 7.5;
constexpr double kCnMaxEeq = 8.0;
constexpr double kK4 = 4.10451;
constexpr double kK5 = 19.08857;
constexpr double kK6 = 2.0 * 11.28174 * 11.28174;

// Casimir–Polder quadrature (trapezoid weights).
constexpr std::array<double, kD4NFreq> kFreq = {0.000001, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                                                1.2,      1.4,  1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0};

std::array<double, kD4NFreq> trapzd_weights()
{
    std::array<double, kD4NFreq> w{};
    w[0] = 0.5 * (kFreq[1] - kFreq[0]);
    for (int i = 1; i < kD4NFreq - 1; ++i)
    {
        w[static_cast<std::size_t>(i)] =
            0.5 *
            ((kFreq[static_cast<std::size_t>(i)] - kFreq[static_cast<std::size_t>(i - 1)]) + (kFreq[i + 1] - kFreq[i]));
    }
    w[kD4NFreq - 1] = 0.5 * (kFreq[kD4NFreq - 1] - kFreq[kD4NFreq - 2]);
    return w;
}

const std::array<double, kD4NFreq> kTrapW = trapzd_weights();

double trapzd(const std::array<double, kD4NFreq>& pol)
{
    double s = 0.0;
    for (int k = 0; k < kD4NFreq; ++k)
        s += pol[static_cast<std::size_t>(k)] * kTrapW[static_cast<std::size_t>(k)];
    return s;
}

// At qmod = Zeff + q -> 0+, the inner exponential vanishes faster
// than qmod squared. The saturated scale exp(a) therefore has zero slope.
double zeta(double a, double c, double qref, double qmod, double* derivative = nullptr)
{
    const double expc = qmod <= 0. ? 0. : std::exp(c * (1. - qref / qmod));
    const double value = std::exp(a * (1. - expc));
    if (derivative)
    {
        *derivative = expc == 0. ? 0. : value * (-a * c * (qref / (qmod * qmod)) * expc);
    }
    return value;
}

double weight_cn(double wf, double cn, double cnref)
{
    const double d = cn - cnref;
    return std::exp(-wf * d * d);
}

/// @brief ∂weight_cn/∂cn.
double dweight_cn_dcn(double wf, double cn, double cnref)
{
    const double d = cn - cnref;
    return -2.0 * wf * d * weight_cn(wf, cn, cnref);
}

double erf_count(double r, double rc, double kcn) { return 0.5 * (1.0 + std::erf(-kcn * (r - rc) / rc)); }

/// @brief ∂erf_count/∂r.
double derf_count(double r, double rc, double kcn)
{
    const double u = -kcn * (r - rc) / rc;
    // ½ · (2/√π) exp(−u²) · (−kcn/rc) = −(kcn/(rc √π)) exp(−u²)
    return -(kcn / (rc * kSqrtPi)) * std::exp(-u * u);
}

double en_factor(double eni, double enj)
{
    const double d = std::abs(eni - enj) + kK5;
    return kK4 * std::exp(-d * d / kK6);
}

double log_cn_cut(double cn, double cnmax)
{
    return std::log(1.0 + std::exp(cnmax)) - std::log(1.0 + std::exp(cnmax - cn));
}

/// @brief ∂log_cn_cut/∂cn = 1 / (1 + exp(cn − cnmax)).
double dlog_cn_cut(double cn, double cnmax) { return 1.0 / (1.0 + std::exp(cn - cnmax)); }

/// @brief One CN-derivative neighbour entry (dCN_i/dR via atom k).
struct DCN
{
    int k;                     ///< neighbour atom index
    double dval;               ///< d(contrib)/dr along rik
    std::array<double, 3> rik; ///< R_i − R_k − T [Bohr]
};

/// @brief Apply F += −(dE/dCN_i) ∇_R CN_i from a neighbour list.
void apply_cn_forces(const std::vector<double>& dEdCN, const std::vector<std::vector<DCN>>& dcn,
                     std::vector<std::array<double, 3>>& forces)
{
    const int n = static_cast<int>(dEdCN.size());
    for (int i = 0; i < n; ++i)
    {
        const double de = dEdCN[static_cast<std::size_t>(i)];
        if (std::abs(de) < 1.0e-30)
            continue;
        for (const auto& d : dcn[static_cast<std::size_t>(i)])
        {
            const double drk = std::sqrt(d.rik[0] * d.rik[0] + d.rik[1] * d.rik[1] + d.rik[2] * d.rik[2]);
            if (drk < 1.0e-14)
                continue;
            const double s = de * d.dval / drk;
            const double fx = s * d.rik[0];
            const double fy = s * d.rik[1];
            const double fz = s * d.rik[2];
            // F_i = −∂E/∂R_i; ∂E/∂R_i includes (dE/dCN_i)(dCN_i/dR_i)
            // dCN_i/dR_i = dval · rik/|rik|, dCN_i/dR_k = −same
            forces[static_cast<std::size_t>(i)][0] -= fx;
            forces[static_cast<std::size_t>(i)][1] -= fy;
            forces[static_cast<std::size_t>(i)][2] -= fz;
            forces[static_cast<std::size_t>(d.k)][0] += fx;
            forces[static_cast<std::size_t>(d.k)][1] += fy;
            forces[static_cast<std::size_t>(d.k)][2] += fz;
        }
    }
}

// The EEQ matrix is symmetric, so its row-major buffer is also the
// column-major LAPACK input. Keep the pivoted LU for the charge adjoint.
void solve_eeq(std::vector<double>& matrix, std::vector<double>& rhs, std::vector<int>& pivots)
{
    const int n = static_cast<int>(rhs.size());
    pivots.resize(rhs.size());
    if (cxxlapack::gesv(n, 1, matrix.data(), n, pivots.data(), rhs.data(), n) != 0)
        throw std::runtime_error("D4: singular EEQ matrix");
    for (std::size_t i = 0; i < rhs.size(); ++i)
    {
        if (std::abs(matrix[i * (rhs.size() + 1)]) < 1.0e-18)
            throw std::runtime_error("D4: singular EEQ matrix");
    }
    rhs.pop_back(); // Keep the charges and discard the Lagrange multiplier.
}

/// @brief ∂/∂r [erf(b r)/r] = (2/√π) b exp(−(b r)²)/r − erf(b r)/r².
double derf_over_r(double r, double b)
{
    const double br = b * r;
    return (2.0 / kSqrtPi) * b * std::exp(-br * br) / r - std::erf(br) / (r * r);
}

void require_z(int z)
{
    if (z < 1 || z > kD4MaxElem || kD4NRef[static_cast<std::size_t>(z)] <= 0)
    {
        throw std::runtime_error("D4: element Z=" + std::to_string(z) +
                                 " is not in the in-tree D4 table (no fallback)");
    }
}

int nref_of(int z) { return kD4NRef[static_cast<std::size_t>(z)]; }

using Multiplicity = std::array<int, kD4MaxRef + 1>;

void get_ngw(int z, Multiplicity& ngw)
{
    const int nref = nref_of(z);
    constexpr int max_cn = 19;
    int cnc[max_cn + 1] = {1};
    for (int ir = 1; ir <= nref; ++ir)
    {
        const int icn =
            std::min(static_cast<int>(std::lround(kD4RefCn[static_cast<std::size_t>(d4_idx2(ir, z))])), max_cn);
        cnc[icn] += 1;
    }
    for (int ir = 1; ir <= nref; ++ir)
    {
        const int icn =
            cnc[std::min(static_cast<int>(std::lround(kD4RefCn[static_cast<std::size_t>(d4_idx2(ir, z))])), max_cn)];
        ngw[static_cast<std::size_t>(ir)] = icn * (icn + 1) / 2;
    }
}

using internal::D4Reference;

// Charges and hydrogen counts of the reference systems, in reference order.
// Both are selected together.
struct ReferenceCharge
{
    double atom, hydrogen;
};

ReferenceCharge reference_charge(D4Reference model, int z, int ir)
{
    const auto key = d4_idx2(ir, z);
    if (model == D4Reference::EEQ)
        return {kD4Clsq[key], kD4Clsh[key]};
    switch (z)
    {
    case 1: {
        static constexpr ReferenceCharge states[] = {
            {0.0, 0.0},
            {0.0, 0.0},
        };
        static_assert(std::ssize(states) == kD4NRef[1]);
        return states[ir - 1];
    }
    case 3: {
        static constexpr ReferenceCharge states[] = {
            {0.0, 0.0},
            {0.35924680736483, -0.35924680736483},
            {0.60553105026862, -0.60553105026862},
        };
        static_assert(std::ssize(states) == kD4NRef[3]);
        return states[ir - 1];
    }
    case 5: {
        static constexpr ReferenceCharge states[] = {
            {-1e-14, 0.0},
            {0.15557155274674, -0.15557155274761},
            {0.19433603553394, -0.09716801776697},
            {0.24475443834742, -0.08158481278247},
            {0.14920702115395, -0.04973567371798},
        };
        static_assert(std::ssize(states) == kD4NRef[5]);
        return states[ir - 1];
    }
    case 6: {
        static constexpr ReferenceCharge states[] = {
            {-1e-14, 0.0},
            {-0.12994792301999, 0.12994792301999},
            {-0.0788520089433, 0.0788520089433},
            {-0.07676292658733, 0.03838146329367},
            {-0.09463126916388, 0.03154375638796},
            {-0.02858894127595, 0.02858894127595},
            {0.05061953301341, -0.05061953301341},
        };
        static_assert(std::ssize(states) == kD4NRef[6]);
        return states[ir - 1];
    }
    case 7: {
        static constexpr ReferenceCharge states[] = {
            {-0.0, 0.0},
            {-0.17975369721743, 0.17975369722031},
            {-0.15258555866677, 0.15258555866677},
            {-0.42898107659879, 0.1429936921996},
            {-0.0, 0.0},
        };
        static_assert(std::ssize(states) == kD4NRef[7]);
        return states[ir - 1];
    }
    case 8: {
        static constexpr ReferenceCharge states[] = {
            {1e-14, 0.0},
            {-0.33069420009468, 0.33069420009468},
            {-0.5637671674311, 0.28188358371555},
            {-2e-14, 0.0},
        };
        static_assert(std::ssize(states) == kD4NRef[8]);
        return states[ir - 1];
    }
    case 9: {
        // Reference charges and hydrogen counts for F and HF.
        static constexpr ReferenceCharge states[] = {
            {1e-14, 0.0},
            {-0.39039862127573, 0.39039862127574},
        };
        static_assert(std::ssize(states) == kD4NRef[9]);
        return states[ir - 1];
    }
    case 11: {
        static constexpr ReferenceCharge states[] = {
            {0.0, 0.0},
            {0.44612149004129, -0.44612149004129},
            {0.69570459023927, -0.69570459023927},
        };
        static_assert(std::ssize(states) == kD4NRef[11]);
        return states[ir - 1];
    }
    case 15: {
        static constexpr ReferenceCharge states[] = {
            {-2e-14, 0.0},
            {-0.08781933942405, 0.08781933942403},
            {-0.03728416546523, 0.03728416546523},
            {-0.11027568692625, 0.03675856230875},
        };
        static_assert(std::ssize(states) == kD4NRef[15]);
        return states[ir - 1];
    }
    case 16: {
        static constexpr ReferenceCharge states[] = {
            {0.0, 0.0},
            {-0.17222533230765, 0.17222533230765},
            {-0.34208440200689, 0.17104220100345},
        };
        static_assert(std::ssize(states) == kD4NRef[16]);
        return states[ir - 1];
    }
    case 17: {
        static constexpr ReferenceCharge states[] = {
            {0.0, 0.0},
            {-0.33096614692963, 0.33096614692963},
        };
        static_assert(std::ssize(states) == kD4NRef[17]);
        return states[ir - 1];
    }
    case 35: {
        static constexpr ReferenceCharge states[] = {
            {0.0, 0.0},
            {-0.26466311607527, 0.26466311607527},
        };
        static_assert(std::ssize(states) == kD4NRef[35]);
        return states[ir - 1];
    }
    case 53: {
        static constexpr ReferenceCharge states[] = {
            {1e-14, 0.0},
            {-0.18609272966361, 0.18609272966361},
        };
        static_assert(std::ssize(states) == kD4NRef[53]);
        return states[ir - 1];
    }
    default:
        throw std::runtime_error("GFN2 D4 requires H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I reference systems");
    }
}

void set_refalpha(D4Reference model, int z, double ga, double gc, std::span<std::array<double, kD4NFreq>> alpha)
{
    const int nref = nref_of(z);
    for (int ir = 1; ir <= nref; ++ir)
    {
        const int isys = kD4RefSys[static_cast<std::size_t>(d4_idx2(ir, z))];
        if (isys == 0)
            continue;
        const double iz = kD4Zeff[static_cast<std::size_t>(isys)];
        const double hard = kD4Hardness[static_cast<std::size_t>(isys)];
        const double clh = reference_charge(model, z, ir).hydrogen;
        const double scale_h = kD4Hcount[static_cast<std::size_t>(d4_idx2(ir, z))];
        const double asc = kD4Ascale[static_cast<std::size_t>(d4_idx2(ir, z))];
        const double zf = zeta(ga, hard * gc, iz, clh + iz);
        const double ss = kD4Sscale[static_cast<std::size_t>(isys)];
        for (int k = 0; k < kD4NFreq; ++k)
        {
            const double sec = kD4SecAiw[static_cast<std::size_t>(d4_idx_sec(isys, k))];
            const double aiw = ss * sec * zf;
            const double raw = kD4Alphaiw[static_cast<std::size_t>(d4_idx_aiw(k, ir, z))];
            alpha[static_cast<std::size_t>(ir - 1)][static_cast<std::size_t>(k)] =
                std::max(asc * (raw - scale_h * aiw), 0.0);
        }
    }
}

// Lattice translations within rthr for an orthorhombic cell (include origin).
void lattice_points(const double cell[3], double rthr, bool periodic, std::vector<std::array<double, 3>>& trans)
{
    trans.clear();
    if (!periodic)
    {
        trans.push_back({0.0, 0.0, 0.0});
        return;
    }
    const int rx = static_cast<int>(std::ceil(rthr / cell[0]));
    const int ry = static_cast<int>(std::ceil(rthr / cell[1]));
    const int rz = static_cast<int>(std::ceil(rthr / cell[2]));
    for (int ix = -rx; ix <= rx; ++ix)
    {
        for (int iy = -ry; iy <= ry; ++iy)
        {
            for (int iz = -rz; iz <= rz; ++iz)
                trans.push_back({ix * cell[0], iy * cell[1], iz * cell[2]});
        }
    }
}

// Fixed small real/reciprocal shells for Ewald A-matrix (rep = 2).
void ewald_dir_trans(const double cell[3], std::vector<std::array<double, 3>>& trans)
{
    trans.clear();
    for (int ix = -2; ix <= 2; ++ix)
    {
        for (int iy = -2; iy <= 2; ++iy)
        {
            for (int iz = -2; iz <= 2; ++iz)
                trans.push_back({ix * cell[0], iy * cell[1], iz * cell[2]});
        }
    }
}

void ewald_rec_trans(const double cell[3], std::vector<std::array<double, 3>>& gtrans)
{
    gtrans.clear();
    const double g0 = 2.0 * units::pi / cell[0];
    const double g1 = 2.0 * units::pi / cell[1];
    const double g2 = 2.0 * units::pi / cell[2];
    for (int ix = -2; ix <= 2; ++ix)
    {
        for (int iy = -2; iy <= 2; ++iy)
        {
            for (int iz = -2; iz <= 2; ++iz)
            {
                if (ix == 0 && iy == 0 && iz == 0)
                    continue;
                gtrans.push_back({ix * g0, iy * g1, iz * g2});
            }
        }
    }
}

// Helpers for the optimal Ewald α.
double get_rec_term_3d(double gg, double alpha, double vol)
{
    return 4.0 * units::pi * (std::exp(-0.25 * gg * gg / (alpha * alpha)) / (vol * gg * gg));
}
double get_dir_term(double rr, double alpha) { return std::erfc(alpha * rr) / rr; }
double rec_dir_diff(double alpha, double rlen, double dlen, double vol)
{
    return (get_rec_term_3d(4.0 * rlen, alpha, vol) - get_rec_term_3d(5.0 * rlen, alpha, vol)) -
           (get_dir_term(2.0 * dlen, alpha) - get_dir_term(3.0 * dlen, alpha));
}

// Search for the optimal α (orthorhombic).
double ewald_alpha(const double cell[3])
{
    const double vol = cell[0] * cell[1] * cell[2];
    const double dlen = std::min({cell[0], cell[1], cell[2]});
    // Shortest reciprocal vector length: 2π / longest real edge.
    const double rlen = 2.0 * units::pi / std::max({cell[0], cell[1], cell[2]});
    const double tol = std::sqrt(std::numeric_limits<double>::epsilon());
    double alpha = 1.0e-8;
    double diff = rec_dir_diff(alpha, rlen, dlen, vol);
    while (diff < -tol && alpha < 1.0e300)
    {
        alpha *= 2.0;
        diff = rec_dir_diff(alpha, rlen, dlen, vol);
    }
    if (!(alpha > 1.0e-8) || alpha >= 1.0e300)
        return 0.25;
    double alpl = 0.5 * alpha;
    while (diff < tol && alpha < 1.0e300)
    {
        alpha *= 2.0;
        diff = rec_dir_diff(alpha, rlen, dlen, vol);
    }
    if (alpha >= 1.0e300)
        return 0.25;
    double alpr = alpha;
    alpha = 0.5 * (alpl + alpr);
    for (int it = 0; it < 30; ++it)
    {
        diff = rec_dir_diff(alpha, rlen, dlen, vol);
        if (std::abs(diff) <= tol)
            break;
        if (diff < 0.0)
        {
            alpl = alpha;
        }
        else
        {
            alpr = alpha;
        }
        alpha = 0.5 * (alpl + alpr);
    }
    return alpha;
}

// Each molecular row holds the lower triangle of the registered list.
// The coordinate-only API retains its original index range, including self
// images for lattice sums.
struct PairRows
{
    std::span<const std::vector<int>> lower{};

    auto operator()(int i, int end) const
    {
        const int* row = lower.empty() ? nullptr : lower[i].data();
        const int count = lower.empty() ? end : static_cast<int>(lower[i].size());
        return std::views::iota(0, count) | std::views::transform([row](int j) { return row ? row[j] : j; });
    }
};

void cn_d4(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos, const double cell[3],
           bool periodic, double cn_cut, std::vector<double>& cn, std::vector<std::vector<DCN>>* dcn_out = nullptr,
           PairRows pairs = {})
{
    const int n = static_cast<int>(Z.size());
    cn.assign(static_cast<std::size_t>(n), 0.0);
    if (dcn_out)
    {
        dcn_out->assign(static_cast<std::size_t>(n), {});
    }
    std::vector<std::array<double, 3>> trans;
    lattice_points(cell, cn_cut, periodic, trans);
    const double cut2 = cn_cut * cn_cut;
    for (int i = 0; i < n; ++i)
    {
        for (int j : pairs(i, i + 1))
        {
            const int zi = Z[static_cast<std::size_t>(i)];
            const int zj = Z[static_cast<std::size_t>(j)];
            const double rc = kD4Rcov[static_cast<std::size_t>(zi)] + kD4Rcov[static_cast<std::size_t>(zj)];
            const double den = en_factor(kD4En[static_cast<std::size_t>(zi)], kD4En[static_cast<std::size_t>(zj)]);
            for (const auto& t : trans)
            {
                const double dx = pos[static_cast<std::size_t>(i)][0] - (pos[static_cast<std::size_t>(j)][0] + t[0]);
                const double dy = pos[static_cast<std::size_t>(i)][1] - (pos[static_cast<std::size_t>(j)][1] + t[1]);
                const double dz = pos[static_cast<std::size_t>(i)][2] - (pos[static_cast<std::size_t>(j)][2] + t[2]);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > cut2 || r2 < 1.0e-12)
                    continue;
                const double r = std::sqrt(r2);
                const double c = den * erf_count(r, rc, kKcn);
                cn[static_cast<std::size_t>(i)] += c;
                if (i != j)
                    cn[static_cast<std::size_t>(j)] += c;
                if (dcn_out)
                {
                    const double dc = den * derf_count(r, rc, kKcn);
                    // Self-image |T| is position-independent → dc contributes 0
                    // to atomic forces, but store for completeness on i only.
                    (*dcn_out)[static_cast<std::size_t>(i)].push_back({j, dc, {dx, dy, dz}});
                    if (i != j)
                    {
                        (*dcn_out)[static_cast<std::size_t>(j)].push_back({i, dc, {-dx, -dy, -dz}});
                    }
                }
            }
        }
    }
}

void cn_eeq(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos, const double cell[3],
            bool periodic, double cn_cut, std::vector<double>& cn, std::vector<std::vector<DCN>>* dcn_raw_out = nullptr,
            PairRows pairs = {})
{
    const int n = static_cast<int>(Z.size());
    std::vector<double> cn_raw(static_cast<std::size_t>(n), 0.0);
    if (dcn_raw_out)
        dcn_raw_out->assign(static_cast<std::size_t>(n), {});
    std::vector<std::array<double, 3>> trans;
    lattice_points(cell, cn_cut, periodic, trans);
    const double cut2 = cn_cut * cn_cut;
    for (int i = 0; i < n; ++i)
    {
        for (int j : pairs(i, i + 1))
        {
            const int zi = Z[static_cast<std::size_t>(i)];
            const int zj = Z[static_cast<std::size_t>(j)];
            const double rc = kD4Rcov[static_cast<std::size_t>(zi)] + kD4Rcov[static_cast<std::size_t>(zj)];
            for (const auto& t : trans)
            {
                const double dx = pos[static_cast<std::size_t>(i)][0] - (pos[static_cast<std::size_t>(j)][0] + t[0]);
                const double dy = pos[static_cast<std::size_t>(i)][1] - (pos[static_cast<std::size_t>(j)][1] + t[1]);
                const double dz = pos[static_cast<std::size_t>(i)][2] - (pos[static_cast<std::size_t>(j)][2] + t[2]);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (!periodic && i != j && r2 == 0.0)
                    throw std::runtime_error("D4: coincident atomic positions");
                if (r2 > cut2 || r2 < 1.0e-12)
                    continue;
                const double r = std::sqrt(r2);
                const double c = erf_count(r, rc, kKcn);
                cn_raw[static_cast<std::size_t>(i)] += c;
                if (i != j)
                    cn_raw[static_cast<std::size_t>(j)] += c;
                if (dcn_raw_out)
                {
                    const double dc = derf_count(r, rc, kKcn);
                    (*dcn_raw_out)[static_cast<std::size_t>(i)].push_back({j, dc, {dx, dy, dz}});
                    if (i != j)
                    {
                        (*dcn_raw_out)[static_cast<std::size_t>(j)].push_back({i, dc, {-dx, -dy, -dz}});
                    }
                }
            }
        }
    }
    cn.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        cn[static_cast<std::size_t>(i)] = log_cn_cut(cn_raw[static_cast<std::size_t>(i)], kCnMaxEeq);
    // Fold log_cn_cut' into dval so callers differentiate the cut CN.
    if (dcn_raw_out)
    {
        for (int i = 0; i < n; ++i)
        {
            const double dcut = dlog_cn_cut(cn_raw[static_cast<std::size_t>(i)], kCnMaxEeq);
            for (auto& e : (*dcn_raw_out)[static_cast<std::size_t>(i)])
                e.dval *= dcut;
        }
    }
}

double amat_dir(const double rij[3], double gam, double alp, const std::vector<std::array<double, 3>>& dtrans)
{
    double s = 0.0;
    constexpr double eps = 1.0e-12;
    for (const auto& t : dtrans)
    {
        const double vx = rij[0] + t[0];
        const double vy = rij[1] + t[1];
        const double vz = rij[2] + t[2];
        const double r1 = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (r1 < eps)
            continue;
        s += std::erf(gam * r1) / r1 - std::erf(alp * r1) / r1;
    }
    return s;
}

double amat_rec(const double rij[3], double vol, double alp, const std::vector<std::array<double, 3>>& gtrans)
{
    double s = 0.0;
    const double fac = 4.0 * units::pi / vol;
    constexpr double eps = 1.0e-12;
    for (const auto& g : gtrans)
    {
        const double g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        if (g2 < eps)
            continue;
        const double phase = g[0] * rij[0] + g[1] * rij[1] + g[2] * rij[2];
        s += std::cos(phase) * fac * std::exp(-0.25 * g2 / (alp * alp)) / g2;
    }
    return s;
}

/// @brief Build the (n+1)×(n+1) EEQ system M sol = rhs and the cut CN_eeq.
///
/// On return: `A` is row-major M, `rhs` is the right-hand side, `cn` is the
/// log-cut EEQ coordination number. Optional `dcn_eeq` holds ∂CN_eeq/∂R lists
/// (log' already folded into dval).
void build_eeq_system(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos, const double cell[3],
                      bool periodic, double charge, std::vector<double>& A, std::vector<double>& rhs,
                      std::vector<double>& cn, std::vector<std::vector<DCN>>* dcn_eeq = nullptr, PairRows pairs = {})
{
    const int n = static_cast<int>(Z.size());
    // EEQ CN uses fixed 25 Bohr cutoff.
    constexpr double kEeqCnCut = 25.0;
    cn_eeq(Z, pos, cell, periodic, kEeqCnCut, cn, dcn_eeq, pairs);

    const int ndim = n + 1;
    A.assign(static_cast<std::size_t>(ndim) * ndim, 0.0);
    rhs.assign(static_cast<std::size_t>(ndim), 0.0);
    auto at = [&](int i, int j) -> double& { return A[static_cast<std::size_t>(i) * ndim + j]; };

    if (!periodic)
    {
        for (int i = 0; i < n; ++i)
        {
            const int zi = Z[static_cast<std::size_t>(i)];
            const double tmp =
                kD4EeqKcn[static_cast<std::size_t>(zi)] / std::sqrt(cn[static_cast<std::size_t>(i)] + 1.0e-14);
            rhs[static_cast<std::size_t>(i)] =
                -kD4EeqChi[static_cast<std::size_t>(zi)] + tmp * cn[static_cast<std::size_t>(i)];
            for (int j : pairs(i, i))
            {
                const double dx = pos[static_cast<std::size_t>(j)][0] - pos[static_cast<std::size_t>(i)][0];
                const double dy = pos[static_cast<std::size_t>(j)][1] - pos[static_cast<std::size_t>(i)][1];
                const double dz = pos[static_cast<std::size_t>(j)][2] - pos[static_cast<std::size_t>(i)][2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const int zj = Z[static_cast<std::size_t>(j)];
                const double gam =
                    1.0 / (kD4EeqRad[static_cast<std::size_t>(zi)] * kD4EeqRad[static_cast<std::size_t>(zi)] +
                           kD4EeqRad[static_cast<std::size_t>(zj)] * kD4EeqRad[static_cast<std::size_t>(zj)]);
                const double r = std::sqrt(r2);
                const double tmpv = std::erf(std::sqrt(r2 * gam)) / r;
                at(i, j) = tmpv;
                at(j, i) = tmpv;
            }
            at(i, i) = kD4EeqEta[static_cast<std::size_t>(zi)] + kSqrt2Pi / kD4EeqRad[static_cast<std::size_t>(zi)];
        }
    }
    else
    {
        std::vector<std::array<double, 3>> dtrans;
        std::vector<std::array<double, 3>> gtrans;
        ewald_dir_trans(cell, dtrans);
        ewald_rec_trans(cell, gtrans);
        const double alp = ewald_alpha(cell);
        const double vol = cell[0] * cell[1] * cell[2];

        for (int i = 0; i < n; ++i)
        {
            const int zi = Z[static_cast<std::size_t>(i)];
            const double tmp =
                kD4EeqKcn[static_cast<std::size_t>(zi)] / std::sqrt(cn[static_cast<std::size_t>(i)] + 1.0e-14);
            rhs[static_cast<std::size_t>(i)] =
                -kD4EeqChi[static_cast<std::size_t>(zi)] + tmp * cn[static_cast<std::size_t>(i)];

            for (int j = 0; j < i; ++j)
            {
                const int zj = Z[static_cast<std::size_t>(j)];
                // gam = 1/sqrt(rad_i^2 + rad_j^2)
                const double gam =
                    1.0 / std::sqrt(kD4EeqRad[static_cast<std::size_t>(zi)] * kD4EeqRad[static_cast<std::size_t>(zi)] +
                                    kD4EeqRad[static_cast<std::size_t>(zj)] * kD4EeqRad[static_cast<std::size_t>(zj)]);
                const double rij[3] = {pos[static_cast<std::size_t>(i)][0] - pos[static_cast<std::size_t>(j)][0],
                                       pos[static_cast<std::size_t>(i)][1] - pos[static_cast<std::size_t>(j)][1],
                                       pos[static_cast<std::size_t>(i)][2] - pos[static_cast<std::size_t>(j)][2]};
                const double aij = amat_dir(rij, gam, alp, dtrans) + amat_rec(rij, vol, alp, gtrans);
                at(i, j) = aij;
                at(j, i) = aij;
            }
            // Self term: gam = 1/sqrt(2 rad^2)
            const double gam_ii = 1.0 / std::sqrt(2.0 * kD4EeqRad[static_cast<std::size_t>(zi)] *
                                                  kD4EeqRad[static_cast<std::size_t>(zi)]);
            const double rij0[3] = {0.0, 0.0, 0.0};
            const double a_self = amat_dir(rij0, gam_ii, alp, dtrans) + amat_rec(rij0, vol, alp, gtrans);
            at(i, i) = a_self + kD4EeqEta[static_cast<std::size_t>(zi)] +
                       kSqrt2Pi / kD4EeqRad[static_cast<std::size_t>(zi)] - 2.0 * alp / kSqrtPi;
        }
    }

    for (int i = 0; i < n; ++i)
    {
        at(n, i) = 1.0;
        at(i, n) = 1.0;
    }
    at(n, n) = 0.0;
    rhs[static_cast<std::size_t>(n)] = charge;
}

void eeq_charges(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos, const double cell[3],
                 bool periodic, double charge, std::vector<double>& q)
{
    std::vector<double> A;
    std::vector<double> cn;
    std::vector<int> pivots;
    build_eeq_system(Z, pos, cell, periodic, charge, A, q, cn);
    solve_eeq(A, q, pivots);
}

// One evaluation fixes ga and gc. Pack the one-based reference states of
// each distinct species once, then reuse their symmetric Casimir–Polder
// matrix for charged and neutral interpolation and both weight derivatives.
struct ReferenceStates
{
    std::array<int, kD4MaxElem + 1> offset{};
    std::vector<internal::D4Basis::Reference> references;
    std::vector<double> coefficients;
    int stride = 0;
    int max_refs = 0;

    ReferenceStates(const std::vector<int>& Z, double ga, double gc, D4Reference model = D4Reference::EEQ)
    {
        offset.fill(-1);
        for (int z : Z)
        {
            if (offset[z] >= 0)
                continue;
            Multiplicity ngw{};
            get_ngw(z, ngw);
            const double zeff = kD4Zeff[z];
            const double gamma = kD4Hardness[z] * gc;
            for (int r = 1; r <= nref_of(z); ++r)
            {
                const auto key = d4_idx2(r, z);
                const double q = reference_charge(model, z, r).atom + zeff;
                references.push_back({kD4RefCovCn[key], q, zeta(ga, gamma, q, zeff), ngw[r]});
            }
            offset[z] = stride;
            stride += nref_of(z);
            max_refs = std::max(max_refs, nref_of(z));
        }
        std::vector<std::array<double, kD4NFreq>> states(stride);
        for (int z = 1; z <= kD4MaxElem; ++z)
        {
            if (offset[z] >= 0)
                set_refalpha(model, z, ga, gc, std::span(states).subspan(offset[z], nref_of(z)));
        }
        coefficients.resize(static_cast<std::size_t>(stride) * stride);
        for (int i = 0; i < stride; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                std::array<double, kD4NFreq> pol{};
                for (int k = 0; k < kD4NFreq; ++k)
                    pol[k] = states[i][k] * states[j][k];
                coefficients[i * stride + j] = coefficients[j * stride + i] = kThoPi * trapzd(pol);
            }
        }
    }

    [[nodiscard]] const internal::D4Basis::Reference& reference(int z, int ir) const
    {
        return references[offset[z] + ir - 1];
    }

    [[nodiscard]] double c6(int zi, int zj, int ir, int jr) const
    {
        return coefficients[(offset[zi] + ir - 1) * stride + offset[zj] + jr - 1];
    }
};

void weight_refs(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<double>& cn,
                 const std::vector<double>& q, double ga, double gc, double wf, std::vector<std::vector<double>>& gw,
                 std::vector<std::vector<double>>* gw0)
{
    const int n = static_cast<int>(Z.size());
    int mref = 0;
    for (int zi : Z)
        mref = std::max(mref, nref_of(zi));
    gw.assign(static_cast<std::size_t>(n), std::vector<double>(static_cast<std::size_t>(mref + 1), 0.0));
    if (gw0)
        *gw0 = gw;
    constexpr double eps_norm = 1.0e-150;

    for (int iat = 0; iat < n; ++iat)
    {
        const int zi = Z[static_cast<std::size_t>(iat)];
        const int nref = nref_of(zi);
        const double zi_eff = kD4Zeff[static_cast<std::size_t>(zi)];
        const double gi = kD4Hardness[static_cast<std::size_t>(zi)] * gc;
        const double cni = cn[static_cast<std::size_t>(iat)];
        const double qi = q[static_cast<std::size_t>(iat)];

        double norm = 0.0;
        double maxcn = 0.0;
        for (int ir = 1; ir <= nref; ++ir)
        {
            const auto& ref = refs.reference(zi, ir);
            const double cnr = ref.cn;
            maxcn = std::max(maxcn, cnr);
            for (int igw = 1; igw <= ref.multiplicity; ++igw)
            {
                const double w = weight_cn(static_cast<double>(igw) * wf, cni, cnr);
                gw[iat][ir] += w;
                norm += w;
            }
        }
        if (std::abs(norm) > eps_norm)
        {
            norm = 1.0 / norm;
        }
        else
        {
            norm = 0.0;
        }

        for (int ir = 1; ir <= nref; ++ir)
        {
            const double cnr = refs.reference(zi, ir).cn;
            double gwk = gw[iat][ir] * norm;
            if (!std::isfinite(gwk) || norm == 0.0)
            {
                gwk = (std::abs(maxcn - cnr) < 1.0e-12) ? 1.0 : 0.0;
            }
            gw[iat][ir] = gwk * zeta(ga, gi, refs.reference(zi, ir).charge, qi + zi_eff);
            if (gw0)
                (*gw0)[iat][ir] = gwk * refs.reference(zi, ir).neutral;
        }
    }
}

void atomic_c6(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<std::vector<double>>& gw,
               std::vector<std::vector<double>>& c6, PairRows pairs = {})
{
    const int n = static_cast<int>(Z.size());
    c6.resize(n);
    for (auto& row : c6)
        row.resize(n);
    for (int i = 0; i < n; ++i)
    {
        const int zi = Z[static_cast<std::size_t>(i)];
        const int nrefi = nref_of(zi);
        for (int j : pairs(i, n))
        {
            const int zj = Z[static_cast<std::size_t>(j)];
            const int nrefj = nref_of(zj);
            double s = 0.0;
            for (int ir = 1; ir <= nrefi; ++ir)
            {
                for (int jr = 1; jr <= nrefj; ++jr)
                {
                    s += gw[static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)] *
                         gw[static_cast<std::size_t>(j)][static_cast<std::size_t>(jr)] * refs.c6(zi, zj, ir, jr);
                }
            }
            c6[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = s;
            if (!pairs.lower.empty())
                c6[j][i] = s;
        }
    }
}

// The BJ damping denominators share the same critical radius.
struct DampingPowers
{
    double sixth, eighth;
};

DampingPowers damping_powers(double radius)
{
    const double square = radius * radius;
    const double fourth = square * square;
    return {fourth * square, fourth * fourth};
}

double disp2(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos, const double cell[3],
             bool periodic, const std::vector<std::vector<double>>& c6, double s6, double s8, double a1, double a2,
             double disp2_cut)
{
    const int n = static_cast<int>(Z.size());
    std::vector<std::array<double, 3>> trans;
    lattice_points(cell, disp2_cut, periodic, trans);
    const double cut2 = disp2_cut * disp2_cut;
    double e = 0.0;
    // Rational damping: loop iat, jat<=iat, all T; partition 0.5 to each
    // endpoint so self-image pairs get half weight.
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const int zi = Z[static_cast<std::size_t>(i)];
            const int zj = Z[static_cast<std::size_t>(j)];
            const double rrij = 3.0 * kD4R4r2[static_cast<std::size_t>(zi)] * kD4R4r2[static_cast<std::size_t>(zj)];
            const auto r0 = damping_powers(a1 * std::sqrt(rrij) + a2);
            const double c6ij = c6[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
            for (const auto& t : trans)
            {
                const double dx = pos[static_cast<std::size_t>(i)][0] - (pos[static_cast<std::size_t>(j)][0] + t[0]);
                const double dy = pos[static_cast<std::size_t>(i)][1] - (pos[static_cast<std::size_t>(j)][1] + t[1]);
                const double dz = pos[static_cast<std::size_t>(i)][2] - (pos[static_cast<std::size_t>(j)][2] + t[2]);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > cut2 || r2 < 1.0e-24)
                    continue;
                const double t6 = 1.0 / (r2 * r2 * r2 + r0.sixth);
                const double t8 = 1.0 / (r2 * r2 * r2 * r2 + r0.eighth);
                const double edisp = s6 * t6 + s8 * rrij * t8;
                // Total energy contribution for this (pair, T): i!=j: full
                // -c6*edisp; i==j: half (0.5 partition).
                if (i != j)
                {
                    e += -c6ij * edisp;
                }
                else
                {
                    e += -0.5 * c6ij * edisp;
                }
            }
        }
    }
    return e;
}

// Distribute the triples that contain images of the same atom.
double triple_scale(int ii, int jj, int kk)
{
    if (ii == jj)
    {
        if (ii == kk)
            return 1.0 / 6.0; // ii'i"
        return 0.5;           // ii'j
    }
    if (ii != kk && jj != kk)
        return 1.0; // ijk
    return 0.5;     // ijj' / iji'
}

using internal::dispersion_switch;

struct AtmTerm
{
    double energy, ij, jk, ik;
};

AtmTerm atm_term(double r2ij, double r2jk, double r2ik, double r0, double c9, double triple, double alp,
                 double disp3_cut, double width, bool derivatives)
{
    const double r2 = r2ij * r2ik * r2jk;
    const double r1 = std::sqrt(r2);
    const double r3 = r2 * r1;
    const double r5 = r3 * r2;

    const double u = std::pow(r0 / r1, alp / 3.0);
    const double fdmp = 1.0 / (1.0 + 6.0 * u);
    const double a = r2ij + r2jk - r2ik;
    const double b = r2ij - r2jk + r2ik;
    const double c = -r2ij + r2jk + r2ik;
    const double P = a * b * c;
    const double angular_scale = 0.375 / r5;
    const double inverse_cube = 1. / r3;
    const double ang = angular_scale * P + inverse_cube;
    const double rr = ang * fdmp;
    // Per-atom: energy_i -= dE/3 with dE = rr*c9*triple
    // → total E += -rr*c9*triple
    const auto ij = dispersion_switch(r2ij, disp3_cut, width);
    const auto jk = dispersion_switch(r2jk, disp3_cut, width);
    const auto ik = dispersion_switch(r2ik, disp3_cut, width);
    const double weight = ij.weight * jk.weight * ik.weight;
    const double raw = -rr * c9 * triple;
    const double e_t = raw * weight;
    if (!derivatives)
        return {e_t, 0., 0., 0.};
    // For any squared edge x, the radial derivatives of r^-5, r^-3
    // and the damping share a factor 1/x. Only d(abc)/dx depends on
    // which edge we differentiate. Here r is the product of edge lengths.
    const double scale = -c9 * triple * fdmp * weight;
    const double angular = scale * angular_scale;
    const double radial = e_t * (alp * u * fdmp - 2.5) + scale * inverse_cube;
    const double ab = a * b;
    const double ac = a * c;
    const double bc = b * c;
    const double dij = angular * (bc + ac - ab) + radial / r2ij + raw * ij.dr2 * jk.weight * ik.weight;
    const double djk = angular * (bc - ac + ab) + radial / r2jk + raw * jk.dr2 * ik.weight * ij.weight;
    const double dik = angular * (ac - bc + ab) + radial / r2ik + raw * ik.dr2 * ij.weight * jk.weight;
    return {e_t, dij, djk, dik};
}

/// @brief Axilrod–Teller–Muto three-body.
///
/// C6 matrix must be the **neutral-charge** reweight (q=0). Zero-damping alp=16
/// with BJ critical radii.
///
/// Optional analytic gradient outputs (both accumulated, caller-zeroed):
/// `forces` receives the explicit triple-geometry part of F = −∇E (fixed C6);
/// `dEdc6` receives ∂E/∂C6 per unordered pair on the **lower triangle**
/// (`dEdc6[max][min]`, C9 chain ½·E_triple/C6), for the caller's CN chain.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the atom triple and the images of its second and third atom
double disp3_atm(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos, const double cell[3],
                 bool periodic, const std::vector<std::vector<double>>& c6, double s9, double a1, double a2, double alp,
                 double disp3_cut, std::vector<std::array<double, 3>>* forces = nullptr,
                 std::vector<std::vector<double>>* dEdc6 = nullptr, double width = 0, PairRows pairs = {})
{
    if (std::abs(s9) < 1.0e-30)
        return 0.0;
    const int n = static_cast<int>(Z.size());
    if (n < 1)
        return 0.0;

    std::vector<std::array<double, 3>> trans;
    lattice_points(cell, disp3_cut, periodic, trans);
    const double cutoff2 = disp3_cut * disp3_cut;
    constexpr double eps = 1.0e-24;
    double energy = 0.0;

    for (int iat = 0; iat < n; ++iat)
    {
        const int iz = Z[static_cast<std::size_t>(iat)];
        for (int jat : pairs(iat, iat + 1))
        {
            const int jz = Z[static_cast<std::size_t>(jat)];
            const double c6ij = c6[static_cast<std::size_t>(jat)][static_cast<std::size_t>(iat)];
            const double r0ij =
                a1 * std::sqrt(3.0 * kD4R4r2[static_cast<std::size_t>(jz)] * kD4R4r2[static_cast<std::size_t>(iz)]) +
                a2;
            for (const auto& tj : trans)
            {
                const double vij0 =
                    pos[static_cast<std::size_t>(jat)][0] + tj[0] - pos[static_cast<std::size_t>(iat)][0];
                const double vij1 =
                    pos[static_cast<std::size_t>(jat)][1] + tj[1] - pos[static_cast<std::size_t>(iat)][1];
                const double vij2 =
                    pos[static_cast<std::size_t>(jat)][2] + tj[2] - pos[static_cast<std::size_t>(iat)][2];
                const double r2ij = vij0 * vij0 + vij1 * vij1 + vij2 * vij2;
                if (r2ij > cutoff2 || r2ij < eps)
                    continue;
                for (int kat : pairs(jat, jat + 1))
                {
                    const int kz = Z[static_cast<std::size_t>(kat)];
                    const double c6ik = c6[static_cast<std::size_t>(kat)][static_cast<std::size_t>(iat)];
                    const double c6jk = c6[static_cast<std::size_t>(kat)][static_cast<std::size_t>(jat)];
                    const double c9 = -s9 * std::sqrt(std::abs(c6ij * c6ik * c6jk));
                    const double r0ik = a1 * std::sqrt(3.0 * kD4R4r2[static_cast<std::size_t>(kz)] *
                                                       kD4R4r2[static_cast<std::size_t>(iz)]) +
                                        a2;
                    const double r0jk = a1 * std::sqrt(3.0 * kD4R4r2[static_cast<std::size_t>(kz)] *
                                                       kD4R4r2[static_cast<std::size_t>(jz)]) +
                                        a2;
                    const double r0 = r0ij * r0ik * r0jk;
                    const double triple = triple_scale(iat, jat, kat);
                    for (const auto& tk : trans)
                    {
                        const double vik0 =
                            pos[static_cast<std::size_t>(kat)][0] + tk[0] - pos[static_cast<std::size_t>(iat)][0];
                        const double vik1 =
                            pos[static_cast<std::size_t>(kat)][1] + tk[1] - pos[static_cast<std::size_t>(iat)][1];
                        const double vik2 =
                            pos[static_cast<std::size_t>(kat)][2] + tk[2] - pos[static_cast<std::size_t>(iat)][2];
                        const double r2ik = vik0 * vik0 + vik1 * vik1 + vik2 * vik2;
                        if (r2ik > cutoff2 || r2ik < eps)
                            continue;
                        // vjk = (kat + tk) - (jat + tj)
                        const double vjk0 = pos[static_cast<std::size_t>(kat)][0] + tk[0] -
                                            (pos[static_cast<std::size_t>(jat)][0] + tj[0]);
                        const double vjk1 = pos[static_cast<std::size_t>(kat)][1] + tk[1] -
                                            (pos[static_cast<std::size_t>(jat)][1] + tj[1]);
                        const double vjk2 = pos[static_cast<std::size_t>(kat)][2] + tk[2] -
                                            (pos[static_cast<std::size_t>(jat)][2] + tj[2]);
                        const double r2jk = vjk0 * vjk0 + vjk1 * vjk1 + vjk2 * vjk2;
                        if (r2jk > cutoff2 || r2jk < eps)
                            continue;

                        const auto term =
                            atm_term(r2ij, r2jk, r2ik, r0, c9, triple, alp, disp3_cut, width, forces != nullptr);
                        const double e_t = term.energy;
                        energy += e_t;

                        if (dEdc6)
                        {
                            // C9 chain: ∂E_t/∂C6 = ½ E_t / C6 per pair
                            // (C9 = −s9 √(C6ij C6ik C6jk); C6 > 0).
                            constexpr double c6_tiny = 1.0e-300;
                            if (std::abs(c6ij) > c6_tiny)
                            {
                                (*dEdc6)[static_cast<std::size_t>(iat)][static_cast<std::size_t>(jat)] +=
                                    0.5 * e_t / c6ij;
                            }
                            if (std::abs(c6ik) > c6_tiny)
                            {
                                (*dEdc6)[static_cast<std::size_t>(iat)][static_cast<std::size_t>(kat)] +=
                                    0.5 * e_t / c6ik;
                            }
                            if (std::abs(c6jk) > c6_tiny)
                            {
                                (*dEdc6)[static_cast<std::size_t>(jat)][static_cast<std::size_t>(kat)] +=
                                    0.5 * e_t / c6jk;
                            }
                        }
                        if (forces)
                        {
                            const double dij = term.ij;
                            const double djk = term.jk;
                            const double dik = term.ik;
                            // ∂r²ij/∂R_j = 2v_ij (v_ij = R_j+T_j−R_i), etc.;
                            // F = −∇E. Self-image edges cancel identically.
                            auto& fi = (*forces)[static_cast<std::size_t>(iat)];
                            auto& fj = (*forces)[static_cast<std::size_t>(jat)];
                            auto& fk = (*forces)[static_cast<std::size_t>(kat)];
                            fi[0] += 2.0 * (dij * vij0 + dik * vik0);
                            fi[1] += 2.0 * (dij * vij1 + dik * vik1);
                            fi[2] += 2.0 * (dij * vij2 + dik * vik2);
                            fj[0] += 2.0 * (-dij * vij0 + djk * vjk0);
                            fj[1] += 2.0 * (-dij * vij1 + djk * vjk1);
                            fj[2] += 2.0 * (-dij * vij2 + djk * vjk2);
                            fk[0] += 2.0 * (-dik * vik0 - djk * vjk0);
                            fk[1] += 2.0 * (-dik * vik1 - djk * vjk1);
                            fk[2] += 2.0 * (-dik * vik2 - djk * vjk2);
                        }
                    }
                }
            }
        }
    }
    return energy;
}

} // namespace

internal::D4Basis::D4Basis(const std::vector<int>& numbers, double ga, double gc)
{
    for (int z : numbers)
        require_z(z);
    ReferenceStates refs(numbers, ga, gc);
    coefficients = std::move(refs.coefficients);
    states = std::move(refs.references);
    std::array<int, kD4MaxElem + 1> index{};
    index.fill(-1);
    for (int z : numbers)
    {
        if (index[z] < 0)
        {
            index[z] = static_cast<int>(elements.size());
            const double zeff = kD4Zeff[z];
            const double gamma = kD4Hardness[z] * gc;
            elements.push_back({kD4Rcov[z], kD4En[z], kD4EeqRad[z], kD4EeqEta[z], kD4EeqChi[z], kD4EeqKcn[z],
                                kD4R4r2[z], zeff, gamma, refs.offset[z], nref_of(z)});
        }
        species.push_back(index[z]);
    }
}

double dftd4_energy(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                    const double cell_bohr[3], bool periodic, double s6, double s8, double a1, double a2, double ga,
                    double gc, double wf, double charge, double cn_cut, double disp2_cut, double s9, double disp3_cut)
{
    const int n = static_cast<int>(Z.size());
    if (n <= 0)
        return 0.0;
    if (static_cast<int>(pos_bohr.size()) != n)
        throw std::runtime_error("D4: Z and pos size mismatch");
    for (int z : Z)
        require_z(z);
    if (periodic && (cell_bohr[0] <= 0.0 || cell_bohr[1] <= 0.0 || cell_bohr[2] <= 0.0))
        throw std::runtime_error("D4: periodic cell edges must be positive");

    const double cell[3] = {cell_bohr[0], cell_bohr[1], cell_bohr[2]};

    std::vector<double> cn_d;
    std::vector<double> q;
    cn_d4(Z, pos_bohr, cell, periodic, cn_cut, cn_d);
    eeq_charges(Z, pos_bohr, cell, periodic, charge, q);

    const ReferenceStates refs(Z, ga, gc);
    // Two-body: EEQ-charged C6 (default).
    std::vector<std::vector<double>> gw;
    std::vector<std::vector<double>> gw0;
    const bool atm = std::abs(s9) > 1.0e-30;
    weight_refs(refs, Z, cn_d, q, ga, gc, wf, gw, atm ? &gw0 : nullptr);
    std::vector<std::vector<double>> c6;
    atomic_c6(refs, Z, gw, c6);
    double e = disp2(Z, pos_bohr, cell, periodic, c6, s6, s8, a1, a2, disp2_cut);

    // ATM three-body: reweight C6 at q = 0.
    if (atm)
    {
        std::vector<std::vector<double>> c6_atm;
        atomic_c6(refs, Z, gw0, c6_atm);
        constexpr double kAlpAtm = 16.0;
        e += disp3_atm(Z, pos_bohr, cell, periodic, c6_atm, s9, a1, a2, kAlpAtm, disp3_cut);
    }
    return e;
}

namespace
{

/// Weights gw = gwk ζ of the reference states, one row per atom, and the
/// derivatives of gwk by coordination number and of ζ (`charge_scale`) by charge.
struct ReferenceWeights
{
    ReferenceWeights(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<double>& cn_d,
                     const std::vector<double>& q, double ga, double gc, double wf);

    void update(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<double>& cn_d,
                const std::vector<double>& q, double ga, double gc, double wf);

    std::vector<std::vector<double>> gw, gwk, charge_scale, dgwk_dcn, dscale_dq;
};

ReferenceWeights::ReferenceWeights(const ReferenceStates& refs, const std::vector<int>& Z,
                                   const std::vector<double>& cn_d, const std::vector<double>& q, double ga, double gc,
                                   double wf)
{
    // On reuse an atom can need more reference weights than its initial element.
    for (auto* rows : {&gw, &gwk, &charge_scale, &dgwk_dcn, &dscale_dq})
        rows->assign(Z.size(), std::vector<double>(static_cast<std::size_t>(refs.max_refs) + 1, 0.0));

    update(refs, Z, cn_d, q, ga, gc, wf);
}

void ReferenceWeights::update(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<double>& cn_d,
                              const std::vector<double>& q, double ga, double gc, double wf)
{
    const int n = static_cast<int>(Z.size());
    constexpr double eps_norm = 1.0e-150;
    for (int iat = 0; iat < n; ++iat)
    {
        const int zi = Z[static_cast<std::size_t>(iat)];
        const int nref = nref_of(zi);
        const double zi_eff = kD4Zeff[static_cast<std::size_t>(zi)];
        const double gi = kD4Hardness[static_cast<std::size_t>(zi)] * gc;
        const double cni = cn_d[static_cast<std::size_t>(iat)];
        const double qi = q[static_cast<std::size_t>(iat)];

        std::array<double, kD4MaxRef + 1> expw{};
        std::array<double, kD4MaxRef + 1> dexpw{};
        double norm_sum = 0.0;
        double dnorm_sum = 0.0;
        double maxcn = 0.0;
        for (int ir = 1; ir <= nref; ++ir)
        {
            const auto& ref = refs.reference(zi, ir);
            const double cnr = ref.cn;
            maxcn = std::max(maxcn, cnr);
            for (int igw = 1; igw <= ref.multiplicity; ++igw)
            {
                const double wloc = weight_cn(static_cast<double>(igw) * wf, cni, cnr);
                expw[static_cast<std::size_t>(ir)] += wloc;
                dexpw[static_cast<std::size_t>(ir)] += dweight_cn_dcn(static_cast<double>(igw) * wf, cni, cnr);
            }
            norm_sum += expw[static_cast<std::size_t>(ir)];
            dnorm_sum += dexpw[static_cast<std::size_t>(ir)];
        }
        double inv_norm = 0.0;
        if (std::abs(norm_sum) > eps_norm)
            inv_norm = 1.0 / norm_sum;

        for (int ir = 1; ir <= nref; ++ir)
        {
            const double cnr = refs.reference(zi, ir).cn;
            double gwk_ir = expw[static_cast<std::size_t>(ir)] * inv_norm;
            double dgwk_ir = 0.0;
            if (inv_norm != 0.0)
            {
                // ∂(e/W)/∂cn = (e' W − e W') / W²
                dgwk_ir =
                    (dexpw[static_cast<std::size_t>(ir)] * norm_sum - expw[static_cast<std::size_t>(ir)] * dnorm_sum) *
                    inv_norm * inv_norm;
            }
            else
            {
                gwk_ir = (std::abs(maxcn - cnr) < 1.0e-12) ? 1.0 : 0.0;
                dgwk_ir = 0.0;
            }
            if (!std::isfinite(gwk_ir))
            {
                gwk_ir = (std::abs(maxcn - cnr) < 1.0e-12) ? 1.0 : 0.0;
                dgwk_ir = 0.0;
            }
            const double qreff = refs.reference(zi, ir).charge;
            const double qmod = qi + zi_eff;
            double dz = 0.;
            const double zval = zeta(ga, gi, qreff, qmod, &dz);
            gwk[static_cast<std::size_t>(iat)][static_cast<std::size_t>(ir)] = gwk_ir;
            charge_scale[static_cast<std::size_t>(iat)][static_cast<std::size_t>(ir)] = zval;
            dgwk_dcn[static_cast<std::size_t>(iat)][static_cast<std::size_t>(ir)] = dgwk_ir;
            dscale_dq[static_cast<std::size_t>(iat)][static_cast<std::size_t>(ir)] = dz;
            gw[static_cast<std::size_t>(iat)][static_cast<std::size_t>(ir)] = gwk_ir * zval;
        }
    }
}

/// Adds w ∂C6_ij/∂gw to the reference-weight adjoints of both atoms. For i == j
/// C6 is quadratic in gw, and the two sums give the factor of two.
void add_c6_adjoint(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<std::vector<double>>& gw,
                    std::size_t i, std::size_t j, double w, std::vector<std::vector<double>>& dEdgw)
{
    const int nrefi = nref_of(Z[i]);
    const int nrefj = nref_of(Z[j]);
    for (int ir = 1; ir <= nrefi; ++ir)
    {
        double s = 0.0;
        for (int jr = 1; jr <= nrefj; ++jr)
            s += gw[j][jr] * refs.c6(Z[i], Z[j], ir, jr);
        dEdgw[i][ir] += w * s;
    }
    for (int jr = 1; jr <= nrefj; ++jr)
    {
        double s = 0.0;
        for (int ir = 1; ir <= nrefi; ++ir)
            s += gw[i][ir] * refs.c6(Z[i], Z[j], ir, jr);
        dEdgw[j][jr] += w * s;
    }
}

/// Two-body BJ energy, its explicit forces and the adjoints dE/dgw.
double disp2_grad(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos,
                  const double cell[3], bool periodic, const std::vector<std::vector<double>>& gw,
                  const std::vector<std::vector<double>>* c6, double s6, double s8, double a1, double a2,
                  double disp2_cut, double width, std::vector<std::array<double, 3>>& forces,
                  std::vector<std::vector<double>>& dEdgw, PairRows pairs = {})
{
    const int n = static_cast<int>(Z.size());
    double energy = 0.0;
    std::vector<std::array<double, 3>> trans;
    lattice_points(cell, disp2_cut, periodic, trans);
    const double cut2 = disp2_cut * disp2_cut;

    for (int i = 0; i < n; ++i)
    {
        for (int j : pairs(i, i + 1))
        {
            const int zi = Z[static_cast<std::size_t>(i)];
            const int zj = Z[static_cast<std::size_t>(j)];
            const double rrij = 3.0 * kD4R4r2[static_cast<std::size_t>(zi)] * kD4R4r2[static_cast<std::size_t>(zj)];
            const auto r0 = damping_powers(a1 * std::sqrt(rrij) + a2);
            const double fac = (i == j) ? 0.5 : 1.0;

            double pair_dedc6 = 0.0; // sum_T −fac · edisp
            for (const auto& t : trans)
            {
                const double rx = pos[static_cast<std::size_t>(i)][0] - (pos[static_cast<std::size_t>(j)][0] + t[0]);
                const double ry = pos[static_cast<std::size_t>(i)][1] - (pos[static_cast<std::size_t>(j)][1] + t[1]);
                const double rz = pos[static_cast<std::size_t>(i)][2] - (pos[static_cast<std::size_t>(j)][2] + t[2]);
                const double r2 = rx * rx + ry * ry + rz * rz;
                if (r2 > cut2 || r2 < 1.0e-24)
                    continue;
                const double r6 = r2 * r2 * r2;
                const double r8 = r6 * r2;
                const double den6 = r6 + r0.sixth;
                const double den8 = r8 + r0.eighth;
                const double t6 = 1.0 / den6;
                const double t8 = 1.0 / den8;
                const double edisp = s6 * t6 + s8 * rrij * t8;
                const auto sw = dispersion_switch(r2, disp2_cut, width);
                pair_dedc6 += -fac * edisp * sw.weight;
                if (!c6)
                    continue;
                const double c6ij = (*c6)[j][i];
                energy += -fac * c6ij * edisp * sw.weight;

                // Differentiate by r² so the two radial terms reuse t6 and t8.
                const double radial = r6 * (6 * s6 * t6 * t6 / r2 + 8 * s8 * rrij * t8 * t8);
                const double pref = fac * c6ij * (radial * sw.weight - 2 * edisp * sw.dr2);
                const double fx = pref * rx;
                const double fy = pref * ry;
                const double fz = pref * rz;
                // F = −∇E
                forces[static_cast<std::size_t>(i)][0] -= fx;
                forces[static_cast<std::size_t>(i)][1] -= fy;
                forces[static_cast<std::size_t>(i)][2] -= fz;
                forces[static_cast<std::size_t>(j)][0] += fx;
                forces[static_cast<std::size_t>(j)][1] += fy;
                forces[static_cast<std::size_t>(j)][2] += fz;
            }

            // Skip reference-state contractions for screened pairs.
            if (pair_dedc6 != 0)
                add_c6_adjoint(refs, Z, gw, i, j, pair_dedc6, dEdgw);
        }
    }
    return energy;
}

/// Three-body energy with the neutral C6, its explicit forces and the dE/dCN_d4
/// of the C6 weights.
double atm_grad(const ReferenceStates& refs, const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos,
                const double cell[3], bool periodic, const ReferenceWeights& weights, double s9, double a1, double a2,
                double disp3_cut, double width, std::vector<std::array<double, 3>>& forces, std::vector<double>& dEdCN,
                PairRows pairs = {})
{
    // ζ at q = 0 is a constant per (Z, reference), so gw0 = gwk·ζ0 moves only
    // through CN_d4.
    const std::size_t n = Z.size();
    std::vector<std::vector<double>> gw0(n, std::vector<double>(weights.gw.front().size(), 0.0));
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int ir = 1; ir <= nref_of(Z[i]); ++ir)
            gw0[i][ir] = weights.gwk[i][ir] * refs.reference(Z[i], ir).neutral;
    }
    std::vector<std::vector<double>> c6;
    atomic_c6(refs, Z, gw0, c6, pairs);

    std::vector<std::vector<double>> dEdc6(n, std::vector<double>(n, 0.0));
    constexpr double kAlpAtm = 16.0;
    const double energy =
        disp3_atm(Z, pos, cell, periodic, c6, s9, a1, a2, kAlpAtm, disp3_cut, &forces, &dEdc6, width, pairs);

    // C6 → gw0 → CN_d4 chain.
    std::vector<std::vector<double>> dEdgw0(n, std::vector<double>(weights.gw.front().size(), 0.0));
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int j : pairs(static_cast<int>(i), static_cast<int>(i) + 1))
        {
            if (dEdc6[i][j] != 0.0)
                add_c6_adjoint(refs, Z, gw0, i, j, dEdc6[i][j], dEdgw0);
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int ir = 1; ir <= nref_of(Z[i]); ++ir)
            dEdCN[i] += dEdgw0[i][ir] * refs.reference(Z[i], ir).neutral * weights.dgwk_dcn[i][ir];
    }
    return energy;
}

/// Forces of the EEQ matrix, dE = − Σ_{ij} λ_i q_j dA_ij, for a molecule:
/// A_ij = erf(√gam r)/r.
void molecular_charge_forces(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos,
                             const std::vector<double>& lambda, const std::vector<double>& q,
                             std::vector<std::array<double, 3>>& forces, PairRows pairs = {})
{
    const int n = static_cast<int>(Z.size());
    for (int i = 0; i < n; ++i)
    {
        const int zi = Z[static_cast<std::size_t>(i)];
        for (int j : pairs(i, i))
        {
            const int zj = Z[static_cast<std::size_t>(j)];
            // same gam as energy path (1/(rad_i²+rad_j²) as product form)
            const double gam =
                1.0 / (kD4EeqRad[static_cast<std::size_t>(zi)] * kD4EeqRad[static_cast<std::size_t>(zi)] +
                       kD4EeqRad[static_cast<std::size_t>(zj)] * kD4EeqRad[static_cast<std::size_t>(zj)]);
            // Use r_vec = R_i − R_j for force direction (consistent F_i −=)
            const double rx = pos[static_cast<std::size_t>(i)][0] - pos[static_cast<std::size_t>(j)][0];
            const double ry = pos[static_cast<std::size_t>(i)][1] - pos[static_cast<std::size_t>(j)][1];
            const double rz = pos[static_cast<std::size_t>(i)][2] - pos[static_cast<std::size_t>(j)][2];
            const double r2 = rx * rx + ry * ry + rz * rz;
            if (r2 < 1.0e-24)
                continue;
            const double r = std::sqrt(r2);
            const double b = std::sqrt(gam);
            const double dAdr = derf_over_r(r, b);
            // dE = −(λ_i q_j + λ_j q_i) dA
            // ∇_i A = (dA/dr)(R_i−R_j)/r  (A depends on |R_i−R_j|)
            const double coeff = -(lambda[static_cast<std::size_t>(i)] * q[static_cast<std::size_t>(j)] +
                                   lambda[static_cast<std::size_t>(j)] * q[static_cast<std::size_t>(i)]);
            // dE/dR_i = coeff · ∇_i A
            // F_i = −dE/dR_i = −coeff · (dA/dr) r̂
            const double pref = -coeff * dAdr / r;
            const double fx = pref * rx;
            const double fy = pref * ry;
            const double fz = pref * rz;
            forces[static_cast<std::size_t>(i)][0] += fx;
            forces[static_cast<std::size_t>(i)][1] += fy;
            forces[static_cast<std::size_t>(i)][2] += fz;
            forces[static_cast<std::size_t>(j)][0] -= fx;
            forces[static_cast<std::size_t>(j)][1] -= fy;
            forces[static_cast<std::size_t>(j)][2] -= fz;
        }
    }
}

/// The same for an orthorhombic cell: A_ij is the sum of the direct and the
/// reciprocal Ewald parts.
void periodic_charge_forces(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos,
                            const double cell[3], const std::vector<double>& lambda, const std::vector<double>& q,
                            std::vector<std::array<double, 3>>& forces)
{
    const int n = static_cast<int>(Z.size());
    std::vector<std::array<double, 3>> dtrans;
    std::vector<std::array<double, 3>> gtrans;
    ewald_dir_trans(cell, dtrans);
    ewald_rec_trans(cell, gtrans);
    const double alp = ewald_alpha(cell);
    const double vol = cell[0] * cell[1] * cell[2];
    const double fac_rec = 4.0 * units::pi / vol;

    for (int i = 0; i < n; ++i)
    {
        const int zi = Z[static_cast<std::size_t>(i)];
        for (int j = 0; j < i; ++j)
        {
            const int zj = Z[static_cast<std::size_t>(j)];
            const double gam =
                1.0 / std::sqrt(kD4EeqRad[static_cast<std::size_t>(zi)] * kD4EeqRad[static_cast<std::size_t>(zi)] +
                                kD4EeqRad[static_cast<std::size_t>(zj)] * kD4EeqRad[static_cast<std::size_t>(zj)]);
            // Base displacement R_i − R_j (matches amat build)
            const double r0x = pos[static_cast<std::size_t>(i)][0] - pos[static_cast<std::size_t>(j)][0];
            const double r0y = pos[static_cast<std::size_t>(i)][1] - pos[static_cast<std::size_t>(j)][1];
            const double r0z = pos[static_cast<std::size_t>(i)][2] - pos[static_cast<std::size_t>(j)][2];

            // ∇_i A from real-space images of erf(gam r)/r − erf(alp r)/r
            double gAx = 0.0;
            double gAy = 0.0;
            double gAz = 0.0;
            constexpr double eps = 1.0e-12;
            for (const auto& t : dtrans)
            {
                const double vx = r0x + t[0];
                const double vy = r0y + t[1];
                const double vz = r0z + t[2];
                const double r1 = std::sqrt(vx * vx + vy * vy + vz * vz);
                if (r1 < eps)
                    continue;
                const double dAdr = derf_over_r(r1, gam) - derf_over_r(r1, alp);
                gAx += dAdr * vx / r1;
                gAy += dAdr * vy / r1;
                gAz += dAdr * vz / r1;
            }
            // Reciprocal: A += cos(G·r) · fac · exp(−g²/4α²)/g²
            // ∇_i A += −sin(G·r) G · …
            for (const auto& gvec : gtrans)
            {
                const double g2 = gvec[0] * gvec[0] + gvec[1] * gvec[1] + gvec[2] * gvec[2];
                if (g2 < eps)
                    continue;
                const double phase = gvec[0] * r0x + gvec[1] * r0y + gvec[2] * r0z;
                const double pref = -std::sin(phase) * fac_rec * std::exp(-0.25 * g2 / (alp * alp)) / g2;
                gAx += pref * gvec[0];
                gAy += pref * gvec[1];
                gAz += pref * gvec[2];
            }

            const double coeff = -(lambda[static_cast<std::size_t>(i)] * q[static_cast<std::size_t>(j)] +
                                   lambda[static_cast<std::size_t>(j)] * q[static_cast<std::size_t>(i)]);
            // F_i = −coeff · ∇_i A
            const double fx = -coeff * gAx;
            const double fy = -coeff * gAy;
            const double fz = -coeff * gAz;
            forces[static_cast<std::size_t>(i)][0] += fx;
            forces[static_cast<std::size_t>(i)][1] += fy;
            forces[static_cast<std::size_t>(i)][2] += fz;
            forces[static_cast<std::size_t>(j)][0] -= fx;
            forces[static_cast<std::size_t>(j)][1] -= fy;
            forces[static_cast<std::size_t>(j)][2] -= fz;
        }
    }
}

/// @brief Analytic D4 energy + forces: two-body (BJ + CN_d4 chain + EEQ
///        charge adjoint) plus optional ATM (`s9 ≠ 0`: explicit triple
///        geometry + neutral-C6 CN chain; q = 0 ⇒ no EEQ adjoint on that leg).
///        With `q_fixed` the atomic charges are taken as given (no EEQ, no
///        adjoint): forces are then −∂E/∂R at fixed q and `dEdq_out`
///        receives ∂E/∂q_A.
void dftd4_grad(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos, const double cell[3],
                bool periodic, double s6, double s8, double a1, double a2, double ga, double gc, double wf,
                double charge, double cn_cut, double disp2_cut, double s9, double disp3_cut, double& energy,
                std::vector<std::array<double, 3>>& forces, const std::vector<double>* q_fixed = nullptr,
                std::vector<double>* dEdq_out = nullptr, D4Reference model = D4Reference::EEQ, double width = 0,
                PairRows pairs = {}, bool potential_only = false)
{
    const int n = static_cast<int>(Z.size());
    if (!potential_only)
        forces.assign(static_cast<std::size_t>(n), {0.0, 0.0, 0.0});
    energy = 0.0;
    if (n <= 0)
        return;

    // ---- CN_d4 + neighbour derivatives ----
    std::vector<double> cn_d;
    std::vector<std::vector<DCN>> dcn_d4;
    cn_d4(Z, pos, cell, periodic, cn_cut, cn_d, potential_only ? nullptr : &dcn_d4, pairs);

    // ---- EEQ charges + matrix for adjoint (or the caller's charges) ----
    std::vector<double> A;
    std::vector<double> cn_eeq_v;
    std::vector<std::vector<DCN>> dcn_eeq;
    std::vector<int> pivots;
    std::vector<double> q;
    if (q_fixed)
    {
        if (static_cast<int>(q_fixed->size()) != n)
            throw std::runtime_error("D4: fixed charges size mismatch");
        q = *q_fixed;
    }
    else
    {
        build_eeq_system(Z, pos, cell, periodic, charge, A, q, cn_eeq_v, &dcn_eeq, pairs);
        solve_eeq(A, q, pivots);
    }

    const ReferenceStates refs(Z, ga, gc, model);

    const ReferenceWeights weights(refs, Z, cn_d, q, ga, gc, wf);
    const auto rows = weights.gw.front().size();

    std::vector<std::vector<double>> c6;
    // The charge potential uses the adjoint of the reference weights.
    // At fixed geometry dE/dC6 depends on damping alone, so it needs
    // neither the current C6 matrix nor Cartesian derivatives.
    if (!potential_only)
        atomic_c6(refs, Z, weights.gw, c6, pairs);

    std::vector<std::vector<double>> dEdgw(n, std::vector<double>(rows, 0.0));
    energy = disp2_grad(refs, Z, pos, cell, periodic, weights.gw, potential_only ? nullptr : &c6, s6, s8, a1, a2,
                        disp2_cut, width, forces, dEdgw, pairs);

    // ---- dE/dCN_d4 and dE/dq from the weight chain gw = gwk * charge_scale ----
    std::vector<double> dEdq(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i)
    {
        for (int ir = 1; ir <= nref_of(Z[i]); ++ir)
        {
            dEdq[i] = std::fma(dEdgw[i][ir] * weights.gwk[i][ir], weights.dscale_dq[i][ir], dEdq[i]);
        }
    }

    if (!potential_only)
    {
        std::vector<double> dEdCN_d4(static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; ++i)
        {
            for (int ir = 1; ir <= nref_of(Z[i]); ++ir)
                dEdCN_d4[i] += dEdgw[i][ir] * weights.charge_scale[i][ir] * weights.dgwk_dcn[i][ir];
        }
        if (std::abs(s9) > 1.0e-30)
        {
            energy +=
                atm_grad(refs, Z, pos, cell, periodic, weights, s9, a1, a2, disp3_cut, width, forces, dEdCN_d4, pairs);
        }
        // CN_d4 forces (two-body chain + ATM neutral-C6 chain)
        apply_cn_forces(dEdCN_d4, dcn_d4, forces);
    }
    if (q_fixed)
    {
        if (dEdq_out)
            *dEdq_out = std::move(dEdq);
        return;
    }

    // ---- EEQ adjoint: M λ = (∂E/∂q, 0); force from λᵀ (∂rhs − ∂M sol) ----
    const int ndim = n + 1;
    auto lambda = std::move(dEdq);
    lambda.push_back(0.0);
    if (cxxlapack::getrs('T', ndim, 1, A.data(), ndim, pivots.data(), lambda.data(), ndim) != 0)
        throw std::runtime_error("D4: EEQ adjoint solve failed");

    // (a) rhs depends on CN_eeq: x_i = −χ + kcn · cn / √(cn+ε)
    // dx/dcn = kcn · (½ cn + ε) / (cn+ε)^{3/2}
    std::vector<double> dEdCN_eeq(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i)
    {
        const int zi = Z[static_cast<std::size_t>(i)];
        const double cni = cn_eeq_v[static_cast<std::size_t>(i)];
        const double eps = 1.0e-14;
        const double s = std::sqrt(cni + eps);
        const double dx_dcn = kD4EeqKcn[static_cast<std::size_t>(zi)] * (0.5 * cni + eps) / (s * s * s);
        // dE_charge/dR via x: λ_i · dx_i  →  dE/dCN_eeq += λ_i · dx/dcn
        dEdCN_eeq[static_cast<std::size_t>(i)] += lambda[static_cast<std::size_t>(i)] * dx_dcn;
    }
    apply_cn_forces(dEdCN_eeq, dcn_eeq, forces);

    if (periodic)
    {
        periodic_charge_forces(Z, pos, cell, lambda, q, forces);
    }
    else
    {
        molecular_charge_forces(Z, pos, lambda, q, forces, pairs);
    }
}

} // namespace

D4Result dftd4(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr, const double cell_bohr[3],
               bool periodic, double s6, double s8, double a1, double a2, double ga, double gc, double wf,
               double charge, double cn_cut, double disp2_cut, double s9, double disp3_cut)
{
    const int n = static_cast<int>(Z.size());
    D4Result res;
    res.forces.assign(static_cast<std::size_t>(n), {0.0, 0.0, 0.0});
    if (n <= 0)
        return res;
    if (static_cast<int>(pos_bohr.size()) != n)
        throw std::runtime_error("D4: Z and pos size mismatch");
    for (int z : Z)
        require_z(z);
    if (periodic && (cell_bohr[0] <= 0.0 || cell_bohr[1] <= 0.0 || cell_bohr[2] <= 0.0))
        throw std::runtime_error("D4: periodic cell edges must be positive");

    const double cell[3] = {cell_bohr[0], cell_bohr[1], cell_bohr[2]};
    dftd4_grad(Z, pos_bohr, cell, periodic, s6, s8, a1, a2, ga, gc, wf, charge, cn_cut, disp2_cut, s9, disp3_cut,
               res.energy, res.forces);
    return res;
}

D4Result internal::molecular_d4(const std::vector<int>& numbers, const std::vector<std::array<double, 3>>& positions,
                                const PairList& list, const D4Parameters& parameters)
{
    const auto n = numbers.size();
    if (positions.size() != n || list.inum != static_cast<int>(n) || list.numneigh.size() < n ||
        list.firstneigh.size() < n)
        throw std::invalid_argument("D4 requires full NeighborList rows for every atom");
    std::vector<std::vector<int>> lower(n);
    std::vector<int> seen(n, -1);
    for (int i = 0; i < list.inum; ++i)
    {
        require_z(numbers[i]);
        lower[i].reserve(i);
        int count = 0;
        for (int k = 0; k < list.numneigh[i]; ++k)
        {
            const int j = list.neighbors[list.firstneigh[i] + k];
            // Exclude ghosts of the enclosing box. Only owned atoms
            // contribute to a molecule in open space.
            if (static_cast<std::size_t>(j) >= n || j == i || seen[j] == i)
                continue;
            seen[j] = i;
            ++count;
            if (j < i)
                lower[i].push_back(j);
        }
        if (count != list.inum - 1)
            throw std::runtime_error("D4 EEQ requires a full NeighborList spanning the entire molecule");
    }
    const double cell[3]{};
    D4Result result;
    dftd4_grad(numbers, positions, cell, false, parameters.s6(), parameters.s8(), parameters.a1(), parameters.a2(),
               parameters.ga(), parameters.gc(), parameters.wf(), parameters.charge(), 30., 60., parameters.s9(), 40.,
               result.energy, result.forces, nullptr, nullptr, D4Reference::EEQ, 0., PairRows{lower});
    return result;
}

D4Result internal::fixed_charge_dispersion(D4Reference model, const std::vector<int>& Z,
                                           const std::vector<std::array<double, 3>>& pos_bohr,
                                           const std::vector<double>& q, double s6, double s8, double a1, double a2,
                                           double s9, std::vector<double>& dEdq, bool potential_only,
                                           std::span<const std::vector<int>> lower)
{
    constexpr double kGa = 3.0;
    constexpr double kGc = 2.0;
    constexpr double kWf = 6.0;
    if ((potential_only || !lower.empty()) && lower.size() != Z.size())
        throw std::invalid_argument("D4 requires the molecular NeighborList rows for every atom");
    const bool gfn2 = model == D4Reference::GFN2;
    const int n = static_cast<int>(Z.size());
    D4Result res;
    dEdq.assign(static_cast<std::size_t>(n), 0.0);
    if (n <= 0)
        return res;
    if (static_cast<int>(pos_bohr.size()) != n)
        throw std::runtime_error("D4: Z and pos size mismatch");
    for (int z : Z)
        require_z(z);
    const double cell[3] = {0.0, 0.0, 0.0};
    dftd4_grad(Z, pos_bohr, cell, /*periodic=*/false, s6, s8, a1, a2, kGa, kGc, kWf, 0.0, 30.0, gfn2 ? 50.0 : 60.0, s9,
               gfn2 ? 25.0 : 40.0, res.energy, res.forces, &q, &dEdq, model, gfn2 ? 0.05 : 0.0, PairRows{lower},
               potential_only);
    return res;
}

namespace internal
{
namespace
{
using Vector3 = std::array<double, 3>;
using Tensor6 = std::array<double, 6>;
using Rows = std::vector<std::vector<double>>;

// Geometry derivatives of the pair energy per C6 and of the D4 coordination number.
struct PairResponse
{
    double energy = 0, atm_adj = 0;
    Vector3 gradient{}, cn_gradient{};
    Tensor6 strain{}, cn_strain{};
};
} // namespace

struct LatticeDispersion::Data
{
    D4Parameters damping;
    std::vector<int> z;
    ReferenceStates refs;
    std::vector<double> cn, adj;
    std::vector<Vector3> gradients;
    Tensor6 strain{};
    double atm = 0;
    std::vector<PairResponse> pairs;
    ReferenceWeights weights;
    Rows c6, dgw;

    Data(const std::vector<int>& numbers, const D4Parameters& parameters, const std::vector<int>& species)
        : damping(parameters), z(numbers), refs(species, 3, 2, D4Reference::GFN2), cn(z.size()), adj(z.size()),
          gradients(z.size()), pairs(z.size() * z.size()), weights(refs, z, cn, adj, 3, 2, 6),
          c6(z.size(), std::vector<double>(z.size())), dgw(weights.gw)
    {
    }

    [[nodiscard]] double radius(int i, int j) const
    {
        return damping.a1() * std::sqrt(3 * kD4R4r2[z[i]] * kD4R4r2[z[j]]) + damping.a2();
    }

    void edge(int i, int j, const Vector3& r, double factor)
    {
        add_dyad(strain, r, r, factor);
        for (int d = 0; d < 3; ++d)
        {
            gradients[i][d] += factor * r[d];
            gradients[j][d] -= factor * r[d];
        }
    }
};

LatticeDispersion::LatticeDispersion(const std::vector<int>& numbers, const D4Parameters& damping,
                                     std::vector<int> substitutions)
{
    if (!substitutions.empty())
    {
        for (int z : substitutions)
            require_z(z);
        substitutions.insert(substitutions.end(), numbers.begin(), numbers.end());
    }
    data_ = std::make_unique<Data>(numbers, damping, substitutions.empty() ? numbers : substitutions);
}
LatticeDispersion::~LatticeDispersion() = default;

void LatticeDispersion::reset(std::span<const int> species)
{
    auto& w = *data_;
    if (species.size() != w.z.size())
        throw std::logic_error("D4: atom count changed, rebuild the method");
    for (int z : species)
    {
        if (z < 1 || z > kD4MaxElem || w.refs.offset[z] < 0)
        {
            throw std::logic_error("D4: species changed, rebuild the method");
        }
    }
    std::ranges::copy(species, w.z.begin());
    std::ranges::fill(w.cn, 0.);
    std::ranges::fill(w.adj, 0.);
    std::ranges::fill(w.gradients, Vector3{});
    std::ranges::fill(w.pairs, PairResponse{});
    w.strain = {};
    w.atm = 0.;
}

void LatticeDispersion::count(int i, const DispersionImage& image)
{
    auto& w = *data_;
    const int j = image.atom;
    const int a = w.z[i];
    const int b = w.z[j];
    const double r2 = image.squared;
    const double r = std::sqrt(r2);
    const double scale = i == j ? 0.5 : 1.;
    auto& pair = w.pairs[i * w.z.size() + j];
    if (r2 <= 900.)
    {
        const double rc = kD4Rcov[a] + kD4Rcov[b];
        const double den = scale * en_factor(kD4En[a], kD4En[b]);
        const double c = den * erf_count(r, rc, kKcn);
        w.cn[i] += c;
        w.cn[j] += c;
        const double dc = den * derf_count(r, rc, kKcn) / r;
        for (int d = 0; d < 3; ++d)
            pair.cn_gradient[d] += dc * image.r[d];
        add_dyad(pair.cn_strain, image.r, image.r, dc);
    }
    const double rr = 3 * kD4R4r2[a] * kD4R4r2[b];
    const auto r0 = damping_powers(w.radius(i, j));
    const double r6 = r2 * r2 * r2;
    const double t6 = 1 / (r6 + r0.sixth);
    const double t8 = 1 / (r6 * r2 + r0.eighth);
    const auto sw = dispersion_switch(r2, 50., 0.05);
    const double e = -scale * (w.damping.s6() * t6 + w.damping.s8() * rr * t8);
    pair.energy += e * sw.weight;
    const double de = scale * r6 * (6 * w.damping.s6() * t6 * t6 / r2 + 8 * w.damping.s8() * rr * t8 * t8) * sw.weight +
                      2 * e * sw.dr2;
    add_dyad(pair.strain, image.r, image.r, de);
    for (int d = 0; d < 3; ++d)
        pair.gradient[d] += de * image.r[d];
}

void LatticeDispersion::prepare()
{
    auto& w = *data_;
    w.weights.update(w.refs, w.z, w.cn, w.adj, 3., 2., 6.);
    atomic_c6(w.refs, w.z, w.weights.gw, w.c6);
    for (auto& row : w.dgw)
        std::ranges::fill(row, 0.);
}

void LatticeDispersion::accumulate(int i, std::span<const DispersionImage> row)
{
    auto& w = *data_;
    for (const auto& ij : row)
    {
        const int j = ij.atom;
        const double rij = w.radius(i, j);
        for (const auto& ik : row)
        {
            const int k = ik.atom;
            if (k > j)
                continue;
            Vector3 jk{};
            double r2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                jk[d] = ik.r[d] - ij.r[d];
                r2 += jk[d] * jk[d];
            }
            if (r2 > 625. || r2 < 1.e-24)
                continue;
            const double c9 = -w.damping.s9() * std::sqrt(w.c6[i][j] * w.c6[i][k] * w.c6[j][k]);
            const auto term = atm_term(ij.squared, r2, ik.squared, rij * w.radius(i, k) * w.radius(j, k), c9,
                                       triple_scale(i, j, k), 16., 25., 0.05, true);
            w.atm += term.energy;
            w.edge(i, j, ij.r, 2 * term.ij);
            w.edge(i, k, ik.r, 2 * term.ik);
            w.edge(j, k, jk, 2 * term.jk);
            w.pairs[i * w.z.size() + j].atm_adj += 0.5 * term.energy / w.c6[i][j];
            w.pairs[i * w.z.size() + k].atm_adj += 0.5 * term.energy / w.c6[i][k];
            w.pairs[j * w.z.size() + k].atm_adj += 0.5 * term.energy / w.c6[j][k];
        }
    }
}

double LatticeDispersion::contract(const std::vector<double>& charges, std::vector<double>& potential, bool final)
{
    auto& w = *data_;
    auto& v = w.weights;
    const auto n = w.z.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        const int z = w.z[i];
        const double q = charges[i] + kD4Zeff[z];
        for (int a = 1; a <= nref_of(z); ++a)
        {
            const auto& ref = w.refs.reference(z, a);
            const double g = 2 * kD4Hardness[z];
            v.charge_scale[i][a] = zeta(3., g, ref.charge, q, &v.dscale_dq[i][a]);
            v.gw[i][a] = v.gwk[i][a] * v.charge_scale[i][a];
            w.dgw[i][a] = 0.;
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            if (const auto e = w.pairs[i * n + j].energy; e != 0.)
            {
                add_c6_adjoint(w.refs, w.z, v.gw, i, j, e, w.dgw);
            }
        }
    }
    double energy = w.atm;
    for (std::size_t i = 0; i < n; ++i)
    {
        potential[i] = 0;
        for (int a = 1; a <= nref_of(w.z[i]); ++a)
        {
            potential[i] += w.dgw[i][a] * v.gwk[i][a] * v.dscale_dq[i][a];
            if (final)
            {
                energy += 0.5 * w.dgw[i][a] * v.gw[i][a];
                w.adj[i] += w.dgw[i][a] * v.charge_scale[i][a] * v.dgwk_dcn[i][a];
            }
        }
    }
    return energy;
}

void LatticeDispersion::gradient(std::vector<Vector3>& g, Tensor6& strain)
{
    auto& w = *data_;
    auto& v = w.weights;
    const auto n = w.z.size();
    atomic_c6(w.refs, w.z, v.gw, w.c6);
    for (std::size_t i = 0; i < n; ++i)
    {
        std::ranges::fill(w.dgw[i], 0.);
        for (int a = 1; a <= nref_of(w.z[i]); ++a)
        {
            v.gw[i][a] = v.gwk[i][a] * w.refs.reference(w.z[i], a).neutral;
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            if (const auto e = w.pairs[i * n + j].atm_adj; e != 0.)
            {
                add_c6_adjoint(w.refs, w.z, v.gw, i, j, e, w.dgw);
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int a = 1; a <= nref_of(w.z[i]); ++a)
        {
            w.adj[i] += w.dgw[i][a] * w.refs.reference(w.z[i], a).neutral * v.dgwk_dcn[i][a];
        }
        for (int d = 0; d < 3; ++d)
        {
            g[i][d] += w.gradients[i][d];
        }
    }
    for (int d = 0; d < 6; ++d)
    {
        strain[d] += w.strain[d];
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            const auto& p = w.pairs[i * n + j];
            const double dc = w.adj[i] + w.adj[j];
            for (int d = 0; d < 3; ++d)
            {
                const double value = w.c6[i][j] * p.gradient[d] + dc * p.cn_gradient[d];
                g[i][d] += value;
                g[j][d] -= value;
            }
            for (int d = 0; d < 6; ++d)
            {
                strain[d] += w.c6[i][j] * p.strain[d] + dc * p.cn_strain[d];
            }
        }
    }
}
} // namespace internal

namespace
{

/// @brief The isolated molecular D4 evaluation shared by energy() and forces().
///
/// ONE parameter list for both entry points: the energy a caller reports and
/// the force it reports must be two readings of the same functional, or a mean
/// field that folds E_disp into its total energy stops being conservative.
/// @param frame        System geometry (Å, Z).
/// @param m            The method that holds the D4 parameters.
/// @param want_forces  Also fill `forces` (analytic, ATM included).
/// @return Energy [Hartree]; forces [Hartree/Bohr] iff `want_forces`.
D4Result evaluate_d4(const Frame& frame, const D4& m, bool want_forces)
{
    constexpr double kCnCut = 30.0;    // Bohr (default)
    constexpr double kDisp2Cut = 60.0; // Bohr (default)
    const int n = frame.nlocal();
    D4Result res;
    if (n <= 0)
        return res;

    Frame whole(frame);
    const cpu::internal::OpenPositions open(whole);
    const auto type = whole.span(kAtom_atomic_number);
    const auto x = whole.span(kAtom_x);
    const auto y = whole.span(kAtom_y);
    const auto z = whole.span(kAtom_z);

    std::vector<int> Z(static_cast<std::size_t>(n));
    std::vector<std::array<double, 3>> pos(static_cast<std::size_t>(n));
    const double a2b = units::kAngstromInBohr;
    for (int i = 0; i < n; ++i)
    {
        const int zi = static_cast<int>(type[i]);
        require_z(zi);
        Z[static_cast<std::size_t>(i)] = zi;
        pos[static_cast<std::size_t>(i)] = {x[i] * a2b, y[i] * a2b, z[i] * a2b};
    }
    const double cell[3] = {0.0, 0.0, 0.0};
    if (!want_forces)
    {
        res.energy = dftd4_energy(Z, pos, cell, /*periodic=*/false, m.s6(), m.s8(), m.a1(), m.a2(), m.ga(), m.gc(),
                                  m.wf(), m.charge(), kCnCut, kDisp2Cut, m.s9());
        return res;
    }
    return dftd4(Z, pos, cell, /*periodic=*/false, m.s6(), m.s8(), m.a1(), m.a2(), m.ga(), m.gc(), m.wf(), m.charge(),
                 kCnCut, kDisp2Cut, m.s9());
}

} // namespace

double D4::calc_energy(const Frame& frame) const { return evaluate_d4(frame, *this, /*want_forces=*/false).energy; }

std::vector<std::array<double, 3>> D4::calc_forces(const Frame& frame) const
{
    return evaluate_d4(frame, *this, /*want_forces=*/true).forces;
}

} // namespace ATV::cpu::scf
