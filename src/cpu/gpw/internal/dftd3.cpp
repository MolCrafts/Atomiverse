/// @file cpu/gpw/internal/dftd3.cpp
/// @brief PBE DFT-D3 (zero damping) energy + analytic forces (see header).
///
/// A direct transcription of CP2K's qs_dispersion_d3 / qs_dispersion_cnum for a
/// single (Γ-point, orthorhombic) cell: coordination numbers and the two-body
/// C6/C8 dispersion are summed over lattice images out to `rcut`, and the
/// analytic forces include both the explicit R-dependence of the damped
/// 1/R^n terms and the implicit dependence through the coordination numbers
/// (the dC6/dCN chain). Energies are in Hartree, forces in Hartree/Bohr.

#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/core/dispersion/internal/d3_switch.h"

#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/cpu/gpw/basis_data/dftd3_reference.h"
#include "atomiverse/cpu/gpw/internal/periodic.h"

namespace ATV {
namespace cpu {
namespace gpw {

namespace {

// --- PBE zero-damping parameters (CP2K qs_dispersion_utils.F / pairpot.F) ---
constexpr double kS6 = 1.0;
constexpr double kS8 = 0.722;
constexpr double kSr6 = 1.217;
constexpr double kSr8 = 1.0;
constexpr double kAlp6 = 14.0;
constexpr double kAlp8 = 16.0; // alp6 + 2
constexpr double kK1 = 16.0;
constexpr double kK3 = -4.0;
constexpr double kEpsCn = 1.0e-6;

/// @brief One stored CN-derivative contribution dCN_i/dR towards neighbour k.
/// Mirrors CP2K's dcnum_type entries: `dval` = dCN/dR along the unit vector to
/// neighbour `k`, `rik` = R_i - R_k (the displacement used for the direction).
struct DCN {
    int k;                     ///< neighbour atom index.
    double dval;               ///< dCN/dr_ik (CP2K dcnab).
    std::array<double, 3> rik; ///< R_i - R_k [Bohr].
};

/// @brief D3 coordination-number counting function and its radial derivative.
///
/// CP2K cnparam_d3: rr = rcovab/rab, ee = exp(-k1(rr-1)),
/// fz = ½(1 - tanh(rab - 2 rcovab)) (a second cutoff for long-range smoothness),
/// cn = ff·fz with ff = 1/(1+ee). dcn is d(cn)/d(rab).
/// @param rab Pair distance [Bohr].
/// @param rcovab Combined (k2-folded) covalent radius rcov_A + rcov_B [Bohr].
/// @param cnab Out: contribution to the coordination number.
/// @param dcnab Out: d(cnab)/d(rab).
void cnparam_d3(double rab, double rcovab, double& cnab, double& dcnab) {
    const double rr = rcovab / rab;
    const double ee = std::exp(-kK1 * (rr - 1.0));
    const double th = std::tanh(rab - 2.0 * rcovab);
    const double fz = 0.5 * (1.0 - th);
    const double dfz = 0.5 * (th * th - 1.0);
    const double ff = 1.0 / (1.0 + ee);
    cnab = ff * fz;
    dcnab = -fz * ff * ff * kK1 * rr / rab * ee + ff * dfz;
}

/// @brief Zero-damping factor f_{d,n}(rab) and its derivative (CP2K damping_d3).
///
/// f = fab·fcc, fab = 1/(1+6(rab/(srn·rcutab))^{-alpn}); fcc is a fifth-order
/// smoothstep that takes f from 1 to 0 over [rcut-1, rcut].
/// @param rab Pair distance [Bohr].
/// @param rcutab Damping radius R0_AB [Bohr].
/// @param srn Range scaling s_{r,n}.
/// @param alpn Damping exponent α_n.
/// @param rcut Hard cutoff [Bohr].
/// @param fdab Out: damping factor.
/// @param dfdab Out: d(fdab)/d(rab).
void damping_d3(double rab, double rcutab, double srn, double alpn, double rcut,
                double& fdab, double& dfdab) {
    const double rl = rcut - 1.0;
    const double ru = rcut;
    double fcc, dfcc;
    if (rab >= ru) {
        fcc = 0.0;
        dfcc = 0.0;
    } else if (rab <= rl) {
        fcc = 1.0;
        dfcc = 0.0;
    } else {
        const double z = rab * rab - rl * rl;
        const double dz = 2.0 * rab;
        const double zz = z * z * z;
        const double d = ru * ru - rl * rl;
        const double dd = d * d * d;
        const double a = -10.0 / dd;
        const double b = 15.0 / (dd * d);
        const double c = -6.0 / (dd * d * d);
        fcc = 1.0 + zz * (a + b * z + c * z * z);
        dfcc = zz * dz / z * (3.0 * a + 4.0 * b * z + 5.0 * c * z * z);
    }
    const double rr = 6.0 * std::pow(rab / (srn * rcutab), -alpn);
    const double fab = 1.0 / (1.0 + rr);
    const double dfab = fab * fab * rr * alpn / rab;
    fdab = fab * fcc;
    dfdab = dfab * fcc + fab * dfcc;
}

/// @brief CN-interpolated C6^AB and its CN-derivatives (CP2K getc6).
///
/// Gaussian-weighted average over reference states:
/// C6 = Σ_ij C6ref_ij W_ij / Σ_ij W_ij, W_ij = exp(k3((cnref_i-cnA)²+(cnref_j-cnB)²)).
/// @param refs Reference states for the ordered pair (A,B).
/// @param nci Coordination number of A.
/// @param ncj Coordination number of B.
/// @param c6 Out: interpolated C6 [a.u.].
/// @param dc6a Out: dC6/dCN_A.
/// @param dc6b Out: dC6/dCN_B.
void getc6(const std::vector<dispersion::D3C6Ref>& refs, double nci, double ncj,
           double& c6, double& dc6a, double& dc6b) {
    double rsave = 1.0e99, c6mem = -1.0e99;
    double rsum = 0.0, csum = 0.0, dza = 0.0, dwa = 0.0, dzb = 0.0, dwb = 0.0;
    double last_c6 = 0.0;
    for (const auto& rf : refs) {
        const double cr6 = rf.c6;
        if (cr6 <= 0.0)
            continue;
        last_c6 = cr6;
        const double cn1 = rf.cn_a;
        const double cn2 = rf.cn_b;
        const double r = (cn1 - nci) * (cn1 - nci) + (cn2 - ncj) * (cn2 - ncj);
        if (r < rsave) {
            rsave = r;
            c6mem = cr6;
        }
        const double tmp1 = std::exp(kK3 * r);
        const double dtmpa = -2.0 * kK3 * (cn1 - nci) * tmp1;
        const double dtmpb = -2.0 * kK3 * (cn2 - ncj) * tmp1;
        rsum += tmp1;
        csum += tmp1 * cr6;
        dza += dtmpa * cr6;
        dwa += dtmpa;
        dzb += dtmpb * cr6;
        dwb += dtmpb;
    }
    if (last_c6 == 0.0)
        c6mem = 0.0;
    if (rsum > 1.0e-66) {
        c6 = csum / rsum;
        dc6a = (dza - c6 * dwa) / rsum;
        dc6b = (dzb - c6 * dwb) / rsum;
    } else {
        c6 = c6mem;
        dc6a = 0.0;
        dc6b = 0.0;
    }
}

/// @brief Axilrod–Teller–Muto three-body C9 (CP2K qs_dispersion_d3 doabc).
///
/// Adds −e9 to `energy` (e9 defined as in CP2K), explicit-R forces, and
/// CN-chain contributions into `dEdCN`. s9 = s6 for D3. Pair distances for
/// each leg must be < rcut; geometric mean rabc damps with α=16, sr=4/3.
void accumulate_atm_c9(const std::vector<int>& Z,
                       const std::vector<std::array<double, 3>>& pos_raw,
                       const double cell_bohr[3], bool periodic,
                       const dispersion::D3Params& params,
                       const std::vector<double>& cn, double rcut, double s9,
                       double& energy,
                       std::vector<std::array<double, 3>>& forces,
                       std::vector<double>& dEdCN) {
    const int n = static_cast<int>(Z.size());
    if (n < 3 && !periodic)
        return;
    const double rcut2 = rcut * rcut;
    int m[3] = {0, 0, 0};
    image_counts(cell_bohr, periodic, rcut, m);

    // CP2K evaluates doabc on pbc()-wrapped coordinates (ra = pbc(r), Fortran
    // ANINT = round-half-away-from-zero). The triple legs are gated by HARD
    // r2 < rcut2 cutoffs over a finite +-m image window, so the included
    // boundary set — and with it the per-atom force distribution — depends on
    // where each atom sits inside the cell. Raw (unwrapped) coordinates keep
    // the energy (invariant to 1e-19 here) but redistribute ~1e-7 Ha/Bohr of
    // boundary-triple force between translation-equivalent atoms: on the
    // periodic 6 A water-dimer twin the two molecules' ATM forces came out
    // exactly swapped relative to CP2K. Wrap first; forces stay attributed by
    // atom index.
    std::vector<std::array<double, 3>> pos_bohr(pos_raw.begin(), pos_raw.end());
    if (periodic)
        for (auto& p : pos_bohr)
            for (int d = 0; d < 3; ++d)
                if (cell_bohr[d] > 0.0)
                    p[d] -= cell_bohr[d] * std::round(p[d] / cell_bohr[d]);

    // CP2K-style enumeration over AB then C in cell_c: the AB pairs replicate
    // the half neighbor list sab_vdw exactly as the two-body loop does —
    // iatom <= jatom with ONE orientation per image for i < j, and both +T/-T
    // images for the self-pair i == j (compensated by fac = 0.5 below, CP2K
    // qs_dispersion_d3.F). Enumerating off-home i != j pairs in both
    // orientations instead counts every CASE 3 triple class twice (6 anchored
    // representatives x fac0 = 1/3): on the periodic 6 A water-dimer twin
    // that inflated the ATM energy from +7.85e-7 to +6.25e-6 Ha — caught by
    // the regressions/gpw/d3 CP2K pin.
    for (int iatom = 0; iatom < n; ++iatom) {
        const int za = Z[iatom];
        for (int jatom = iatom; jatom < n; ++jatom) {
            const int zb = Z[jatom];
            const auto& refs_ab = params.c6ab[za][zb];
            if (refs_ab.empty())
                continue;
            for (int tbx = -m[0]; tbx <= m[0]; ++tbx)
                for (int tby = -m[1]; tby <= m[1]; ++tby)
                    for (int tbz = -m[2]; tbz <= m[2]; ++tbz) {
                        if (jatom == iatom && tbx == 0 && tby == 0 && tbz == 0)
                            continue;
                        const double rax = pos_bohr[iatom][0];
                        const double ray = pos_bohr[iatom][1];
                        const double raz = pos_bohr[iatom][2];
                        const double rbx =
                            pos_bohr[jatom][0] + tbx * cell_bohr[0];
                        const double rby =
                            pos_bohr[jatom][1] + tby * cell_bohr[1];
                        const double rbz =
                            pos_bohr[jatom][2] + tbz * cell_bohr[2];
                        const double dxab = rax - rbx;
                        const double dyab = ray - rby;
                        const double dzab = raz - rbz;
                        const double r2ab =
                            dxab * dxab + dyab * dyab + dzab * dzab;
                        if (r2ab >= rcut2 || r2ab <= 1.0e-12)
                            continue;
                        const bool is000 = (tbx == 0 && tby == 0 && tbz == 0);

                        for (int tcx = -m[0]; tcx <= m[0]; ++tcx)
                            for (int tcy = -m[1]; tcy <= m[1]; ++tcy)
                                for (int tcz = -m[2]; tcz <= m[2]; ++tcz) {
                                    const bool c000 =
                                        (tcx == 0 && tcy == 0 && tcz == 0);
                                    int kstart = 0;
                                    double fac0 = 1.0;
                                    if (is000 && c000) {
                                        // CASE 1: ordered triples in (000)
                                        kstart = std::max(jatom, iatom) + 1;
                                        fac0 = 1.0;
                                    } else if (is000) {
                                        // CASE 2: AB in (000), C elsewhere
                                        kstart = 0;
                                        fac0 = 1.0;
                                    } else {
                                        // CASE 3: A in (000), B and C off-home
                                        if (tcx == tbx && tcy == tby
                                            && tcz == tbz)
                                            continue; // BC same cell → case 2
                                        if (c000)
                                            continue;
                                        kstart = 0;
                                        fac0 = 1.0 / 3.0;
                                    }
                                    for (int katom = kstart; katom < n;
                                         ++katom) {
                                        const int zc = Z[katom];
                                        const auto& refs_bc =
                                            params.c6ab[zb][zc];
                                        const auto& refs_ca =
                                            params.c6ab[zc][za];
                                        if (refs_bc.empty() || refs_ca.empty())
                                            continue;
                                        const double rcx = pos_bohr[katom][0]
                                                           + tcx * cell_bohr[0];
                                        const double rcy = pos_bohr[katom][1]
                                                           + tcy * cell_bohr[1];
                                        const double rcz = pos_bohr[katom][2]
                                                           + tcz * cell_bohr[2];
                                        const double dxbc = rbx - rcx;
                                        const double dybc = rby - rcy;
                                        const double dzbc = rbz - rcz;
                                        const double r2bc = dxbc * dxbc
                                                            + dybc * dybc
                                                            + dzbc * dzbc;
                                        if (r2bc >= rcut2)
                                            continue;
                                        const double dxca = rcx - rax;
                                        const double dyca = rcy - ray;
                                        const double dzca = rcz - raz;
                                        const double r2ca = dxca * dxca
                                                            + dyca * dyca
                                                            + dzca * dzca;
                                        if (r2ca >= rcut2)
                                            continue;
                                        const double r2abc = r2ab * r2bc * r2ca;
                                        if (r2abc <= 0.001)
                                            continue;
                                        // Empirical scaling gate (CP2K)
                                        if (r2abc
                                            > 0.01 * rcut2 * rcut2 * rcut2)
                                            continue;

                                        double fac = 1.0;
                                        if (iatom == jatom || iatom == katom
                                            || jatom == katom)
                                            fac = 0.5;
                                        if (iatom == jatom && iatom == katom)
                                            fac = 1.0 / 3.0;
                                        fac *= fac0;

                                        double cc6ab, dcc6aba, dcc6abb;
                                        double cc6bc, dcc6bcb, dcc6bcc;
                                        double cc6ca, dcc6cac, dcc6caa;
                                        getc6(refs_ab, cn[iatom], cn[jatom],
                                              cc6ab, dcc6aba, dcc6abb);
                                        getc6(refs_bc, cn[jatom], cn[katom],
                                              cc6bc, dcc6bcb, dcc6bcc);
                                        getc6(refs_ca, cn[katom], cn[iatom],
                                              cc6ca, dcc6cac, dcc6caa);
                                        if (cc6ab <= 0.0 || cc6bc <= 0.0
                                            || cc6ca <= 0.0)
                                            continue;
                                        const double c9 =
                                            -std::sqrt(cc6ab * cc6bc * cc6ca);
                                        const double rabc =
                                            std::pow(r2abc, 1.0 / 6.0);
                                        const double r0 =
                                            std::cbrt(params.r0ab[za][zb]
                                                      * params.r0ab[zb][zc]
                                                      * params.r0ab[zc][za]);
                                        double fdabc, dfdabc;
                                        // α=16 (paper; CP2K post-2017 fix)
                                        damping_d3(rabc, r0, 4.0 / 3.0, 16.0,
                                                   rcut, fdabc, dfdabc);
                                        const double s1 = r2ab + r2bc - r2ca;
                                        const double s2 = r2ab + r2ca - r2bc;
                                        const double s3 = r2ca + r2bc - r2ab;
                                        const double ang =
                                            0.375 * s1 * s2 * s3 / r2abc + 1.0;
                                        const double r2abc15 =
                                            std::pow(r2abc, 1.5);
                                        const double e9 = s9 * fac * fdabc * c9
                                                          * ang / r2abc15;
                                        energy -= e9;

                                        // Explicit geometry forces (CP2K).
                                        // rab = rb−ra, rbc = rc−rb, rca = ra−rc
                                        const double rab[3] = {
                                            rbx - rax, rby - ray, rbz - raz};
                                        const double rbc[3] = {
                                            rcx - rbx, rcy - rby, rcz - rbz};
                                        const double rca[3] = {
                                            rax - rcx, ray - rcy, raz - rcz};
                                        double de91 = s9 * fac * dfdabc * c9
                                                      * ang / r2abc15;
                                        de91 = -de91 / 3.0 * rabc + 3.0 * e9;
                                        const double dea =
                                            s9 * fac * fdabc * c9
                                            / std::pow(r2abc, 2.5) * 0.75;
                                        const double s123 = s1 * s2 * s3;
                                        // CP2K uses rab=rb−ra with force_a−=fdij
                                        // on energy E=−e9. Our two-body path uses
                                        // r=ra−rb; for ATM we keep CP2K's rleg
                                        // orientation but apply the opposite
                                        // force_a/force_b assignment so F=−∇E
                                        // matches finite differences of E.
                                        auto add_leg = [&](const double rleg[3],
                                                           double r2leg,
                                                           double sm, int ia,
                                                           int ib) {
                                            for (int d = 0; d < 3; ++d) {
                                                const double fdij =
                                                    de91 * rleg[d] / r2leg
                                                    + dea * s123 * rleg[d]
                                                          / r2leg
                                                    - dea * sm * rleg[d];
                                                forces[ia][d] += fdij;
                                                forces[ib][d] -= fdij;
                                            }
                                        };
                                        // AB: sm = s2*s3 + s1*s3 − s1*s2
                                        add_leg(rab, r2ab,
                                                s2 * s3 + s1 * s3 - s1 * s2,
                                                iatom, jatom);
                                        // BC: sm = s2*s3 − s1*s3 + s1*s2
                                        add_leg(rbc, r2bc,
                                                s2 * s3 - s1 * s3 + s1 * s2,
                                                jatom, katom);
                                        // CA: sm = −s2*s3 + s1*s3 + s1*s2
                                        add_leg(rca, r2ca,
                                                -s2 * s3 + s1 * s3 + s1 * s2,
                                                katom, iatom);

                                        // CN-chain: dEdCN += ∂E/∂CN with E=−e9
                                        // ∂E/∂cc6ab = −0.5 e9 / cc6ab
                                        dEdCN[iatom] +=
                                            (-0.5 * e9 / cc6ab) * dcc6aba
                                            + (-0.5 * e9 / cc6ca) * dcc6caa;
                                        dEdCN[jatom] +=
                                            (-0.5 * e9 / cc6ab) * dcc6abb
                                            + (-0.5 * e9 / cc6bc) * dcc6bcb;
                                        dEdCN[katom] +=
                                            (-0.5 * e9 / cc6bc) * dcc6bcc
                                            + (-0.5 * e9 / cc6ca) * dcc6cac;
                                    }
                                }
                    }
        }
    }
}

} // namespace

D3Result dftd3_pbe(const std::vector<int>& Z,
                   const std::vector<std::array<double, 3>>& pos_bohr,
                   const double cell_bohr[3], bool periodic,
                   const dispersion::D3Params& params, double rcut_bohr,
                   bool calculate_c9) {
    const int n = static_cast<int>(Z.size());
    D3Result res;
    res.forces.assign(n, {0.0, 0.0, 0.0});
    if (n == 0)
        return res;

    const double rcut = rcut_bohr;
    const double rcut2 = rcut * rcut;

    // Lattice-image half-counts covering rcut (orthorhombic Γ-point).
    // Zero-damping CP2K pin uses image_counts (not pair_image_counts).
    int m[3] = {0, 0, 0};
    image_counts(cell_bohr, periodic, rcut, m);

    // ---- Coordination numbers (and dCN neighbour lists for forces) ----
    std::vector<double> cn(n, 0.0);
    std::vector<std::vector<DCN>> dcn(n);
    for (int i = 0; i < n; ++i) {
        const int zi = Z[i];
        for (int j = 0; j < n; ++j) {
            const int zj = Z[j];
            const double rcovab = params.rcov[zi] + params.rcov[zj];
            for (int tx = -m[0]; tx <= m[0]; ++tx)
                for (int ty = -m[1]; ty <= m[1]; ++ty)
                    for (int tz = -m[2]; tz <= m[2]; ++tz) {
                        if (j == i && tx == 0 && ty == 0 && tz == 0)
                            continue;
                        const double dx =
                            pos_bohr[i][0] - pos_bohr[j][0] - tx * cell_bohr[0];
                        const double dy =
                            pos_bohr[i][1] - pos_bohr[j][1] - ty * cell_bohr[1];
                        const double dz =
                            pos_bohr[i][2] - pos_bohr[j][2] - tz * cell_bohr[2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > rcut2 || r2 < 1.0e-12)
                            continue;
                        const double rab = std::sqrt(r2);
                        double cnab, dcnab;
                        cnparam_d3(rab, rcovab, cnab, dcnab);
                        if (cnab <= kEpsCn)
                            continue;
                        cn[i] += cnab;
                        dcn[i].push_back({j, dcnab, {dx, dy, dz}});
                    }
        }
    }

    // ---- Two-body C6 / C8 dispersion (energy + forces) ----
    // Accumulate dE/dCN_i; the CN-chain force is applied afterwards so the
    // total CN-gradient per atom multiplies its dCN neighbour list once.
    std::vector<double> dEdCN(n, 0.0);
    double energy = 0.0;

    for (int i = 0; i < n; ++i) {
        const int za = Z[i];
        for (int j = i; j < n; ++j) {
            const int zb = Z[j];
            const auto& refs = params.c6ab[za][zb];
            if (refs.empty())
                continue;
            double c6, dc6a, dc6b;
            getc6(refs, cn[i], cn[j], c6, dc6a, dc6b);
            const double r2r4ab = params.r2r4[za] * params.r2r4[zb];
            const double c8 = 3.0 * c6 * r2r4ab;
            const double dc8a = 3.0 * dc6a * r2r4ab;
            const double dc8b = 3.0 * dc6b * r2r4ab;
            const double r0ab = params.r0ab[za][zb];

            for (int tx = -m[0]; tx <= m[0]; ++tx)
                for (int ty = -m[1]; ty <= m[1]; ++ty)
                    for (int tz = -m[2]; tz <= m[2]; ++tz) {
                        if (j == i && tx == 0 && ty == 0 && tz == 0)
                            continue;
                        // ordered self-pair images counted once (fac=0.5).
                        const double fac = (i == j) ? 0.5 : 1.0;
                        // rij points from j(+T) to i  (CP2K r = r_i - r_j).
                        const double rx =
                            pos_bohr[i][0] - pos_bohr[j][0] - tx * cell_bohr[0];
                        const double ry =
                            pos_bohr[i][1] - pos_bohr[j][1] - ty * cell_bohr[1];
                        const double rz =
                            pos_bohr[i][2] - pos_bohr[j][2] - tz * cell_bohr[2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > rcut2 || r2 <= 1.0e-6)
                            continue;
                        const double dr = std::sqrt(r2);
                        const double r6 = r2 * r2 * r2;
                        const double r8 = r6 * r2;

                        double fdab6, dfdab6, fdab8, dfdab8;
                        damping_d3(dr, r0ab, kSr6, kAlp6, rcut, fdab6, dfdab6);
                        damping_d3(dr, r0ab, kSr8, kAlp8, rcut, fdab8, dfdab8);
                        const double e6 = kS6 * fac * c6 * fdab6 / r6;
                        const double e8 = kS8 * fac * c8 * fdab8 / r8;
                        energy -= e6 + e8;

                        // explicit-R force (CP2K de6/de8); F on i from this pair.
                        const double de6 =
                            -kS6 * c6 / r6 * (dfdab6 - 6.0 * fdab6 / dr);
                        const double de8 =
                            -kS8 * c8 / r8 * (dfdab8 - 8.0 * fdab8 / dr);
                        const double pref = (de6 + de8) * fac / dr;
                        const double fx = pref * rx;
                        const double fy = pref * ry;
                        const double fz = pref * rz;
                        res.forces[i][0] -= fx;
                        res.forces[i][1] -= fy;
                        res.forces[i][2] -= fz;
                        res.forces[j][0] += fx;
                        res.forces[j][1] += fy;
                        res.forces[j][2] += fz;
                        res.virial[0] -= pref * rx * rx;
                        res.virial[1] -= pref * ry * ry;
                        res.virial[2] -= pref * rz * rz;
                        res.virial[3] -= 2.0 * pref * rx * ry;
                        res.virial[4] -= 2.0 * pref * rx * rz;
                        res.virial[5] -= 2.0 * pref * ry * rz;

                        // CN-chain: dE/dCN_i and dE/dCN_j for this pair's C6/C8.
                        dEdCN[i] += -kS6 * fac * dc6a * fdab6 / r6
                                    - kS8 * fac * dc8a * fdab8 / r8;
                        dEdCN[j] += -kS6 * fac * dc6b * fdab6 / r6
                                    - kS8 * fac * dc8b * fdab8 / r8;
                    }
        }
    }

    // ---- Three-body ATM / C9 (optional; s9 = s6 for D3) ----
    if (calculate_c9) {
        accumulate_atm_c9(Z, pos_bohr, cell_bohr, periodic, params, cn, rcut,
                          /*s9=*/kS6, energy, res.forces, dEdCN);
    }

    // ---- Forces from the r-dependence of the coordination numbers ----
    // For each atom i, dE/dR via CN flows through every dCN_i/dR neighbour k:
    //   F_i -= dEdCN[i] · dCN_i/dr · r_ik/|r_ik|,  F_k += same.
    for (int i = 0; i < n; ++i) {
        for (const auto& d : dcn[i]) {
            const double drk =
                std::sqrt(d.rik[0] * d.rik[0] + d.rik[1] * d.rik[1]
                          + d.rik[2] * d.rik[2]);
            const double s = dEdCN[i] * d.dval / drk;
            const double fx = s * d.rik[0];
            const double fy = s * d.rik[1];
            const double fz = s * d.rik[2];
            res.forces[i][0] -= fx;
            res.forces[i][1] -= fy;
            res.forces[i][2] -= fz;
            res.forces[d.k][0] += fx;
            res.forces[d.k][1] += fy;
            res.forces[d.k][2] += fz;
            res.virial[0] -= s * d.rik[0] * d.rik[0];
            res.virial[1] -= s * d.rik[1] * d.rik[1];
            res.virial[2] -= s * d.rik[2] * d.rik[2];
            res.virial[3] -= 2.0 * s * d.rik[0] * d.rik[1];
            res.virial[4] -= 2.0 * s * d.rik[0] * d.rik[2];
            res.virial[5] -= 2.0 * s * d.rik[1] * d.rik[2];
        }
    }

    res.energy = energy;
    return res;
}

// ---------------------------------------------------------------------------
// Becke–Johnson (rational) damping — molecular / PySCF path
// ---------------------------------------------------------------------------

namespace {

/// @brief Original Grimme D3 coordination-number increment (no CP2K tanh).
///
/// cn = 1/(1+exp(-k1*((rcovA+rcovB)/r - 1))), k1 = 16.
/// @param rab Pair distance [Bohr].
/// @param rcovab Combined covalent radius (k2-folded) [Bohr].
/// @param cnab Out: CN contribution.
/// @param dcnab Out: d(cnab)/d(rab).
void cnparam_grimme(double rab, double rcovab, double& cnab, double& dcnab) {
    const double rr = rcovab / rab;
    const double ee = std::exp(-kK1 * (rr - 1.0));
    const double ff = 1.0 / (1.0 + ee);
    cnab = ff;
    dcnab = -ff * ff * kK1 * rr / rab * ee;
}

std::size_t pair_slot(int i, int j) {
    return static_cast<std::size_t>(j) * (j + 1) / 2 + i; // i <= j
}

// simple-dftd3 1.7.0 damping/atm.f90, get_atm_dispersion_derivs.
// The BJ traversal already visits each forward image within the common cutoff.
template <bool Derivatives>
void accumulate_grimme_atm(AtmWorkspace& work, double cutoff2, double& energy,
                           D3Result& result, std::vector<double>& adjoint) {
    const auto& images = work.images;
    const auto& pairs = work.pairs;
    const int n = static_cast<int>(images.size());
#ifdef _OPENMP
#pragma omp parallel if (n > 8) num_threads(work.partials.size())
#endif
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        auto& local = work.partials[thread].result;
        auto& cn = work.partials[thread].cn;
        local.energy = 0;
        std::fill_n(local.virial, 6, 0.);
        std::fill(local.forces.begin(), local.forces.end(),
                  std::array<double, 3>{});
        std::fill(cn.begin(), cn.end(), 0.);
        auto edge = [&](int i, int j, const AtmWorkspace::AtmPair& pair,
                        const std::array<double, 3>& d, double slope,
                        double e) {
            cn[i] += e * pair.left;
            cn[j] += e * pair.right;
            for (int a = 0; a < 3; ++a) {
                const double f = slope * d[a];
                local.forces[i][a] += f;
                local.forces[j][a] -= f;
                local.virial[a] -= f * d[a];
            }
            // Both off-diagonal strain entries vary together in DFTB2.
            local.virial[3] -= 2 * slope * d[0] * d[1];
            local.virial[4] -= 2 * slope * d[0] * d[2];
            local.virial[5] -= 2 * slope * d[1] * d[2];
        };
#ifdef _OPENMP
#pragma omp for schedule(dynamic) nowait
#endif
        for (int i = 0; i < n; ++i) {
            const auto& list = images[i];
            // Keep both image orders for equal atom indices (triple_scale).
            std::size_t first = 0;
            for (const auto& ij : list) {
                const int j = ij.atom;
                while (list[first].atom < j)
                    ++first;
                const auto& ab = pairs[pair_slot(i, j)];
                for (auto it = list.begin() + first; it != list.end(); ++it) {
                    const int k = it->atom;
                    std::array<double, 3> d;
                    double z = 0;
                    for (int a = 0; a < 3; ++a) {
                        d[a] = it->displacement[a] - ij.displacement[a];
                        z += d[a] * d[a];
                    }
                    if (z > cutoff2 || z <= 1e-6)
                        continue;
                    const auto& ac = pairs[pair_slot(i, k)];
                    const auto& bc = pairs[pair_slot(j, k)];
                    const double weight =
                        i == k ? 1. / 6 : (i == j || j == k ? 0.5 : 1.);
                    const double c9 = weight * ab.root * ac.root * bc.root;
                    const auto term = ATV::pw::internal::d3::triangle(
                        ij.squared, it->squared, z,
                        ab.radius * ac.radius * bc.radius);
                    const double e = c9 * term.energy;
                    local.energy += e;
                    if constexpr (!Derivatives)
                        continue;
                    edge(i, j, ab, ij.displacement, 2 * c9 * term.derivative[0],
                         e);
                    edge(i, k, ac, it->displacement,
                         2 * c9 * term.derivative[1], e);
                    edge(j, k, bc, d, 2 * c9 * term.derivative[2], e);
                }
            }
        }
#ifdef _OPENMP
#pragma omp critical(atv_d3_atm_reduce)
#endif
        {
            energy += local.energy;
            for (int i = 0; i < n; ++i) {
                adjoint[i] += cn[i];
                for (int a = 0; a < 3; ++a)
                    result.forces[i][a] += local.forces[i][a];
            }
            for (int v = 0; v < 6; ++v)
                result.virial[v] += local.virial[v];
        }
    }
}
} // namespace

void AtmWorkspace::resize(int n, const double* cell) {
    pairs.resize(pair_slot(0, n));
    images.resize(n);
    // Each axis spans an interval of at most 80 Bohr, independent of origin.
    std::size_t copies = 1;
    if (cell)
        for (int a = 0; a < 3; ++a) {
            if (!(cell[a] > 0))
                throw std::invalid_argument(
                    "ATM requires positive cell lengths");
            copies *= 1 + static_cast<std::size_t>(80 / cell[a]);
        }
    for (int i = 0; i < n; ++i)
        images[i].reserve((n - i) * copies);
    int threads = 1;
#ifdef _OPENMP
    if (n > 8)
        threads = std::min(n, omp_get_max_threads());
#endif
    partials.resize(threads);
    for (auto& part : partials) {
        part.result.forces.resize(n);
        part.cn.resize(n);
    }
}

D3Result dftd3_pbe_bj(const std::vector<int>& Z,
                      const std::vector<std::array<double, 3>>& pos_bohr,
                      const double cell_bohr[3], bool periodic,
                      const dispersion::D3Params& params, double rcut_bohr,
                      double s6, double s8, double a1, double a2, bool cp2k_cn,
                      bool calculate_c9, AtmWorkspace* workspace,
                      bool energy_only) {
    const int n = static_cast<int>(Z.size());
    D3Result res;
    res.forces.assign(n, {0.0, 0.0, 0.0});
    if (n == 0)
        return res;

    const double rcut = rcut_bohr;
    const double rcut2 = rcut * rcut;
    // simple-dftd3 limits coordination and ATM edges to 40 Bohr.
    const double cn2 = cp2k_cn ? rcut2 : std::min(rcut2, 1600.0);

    // Pair lattice sum: extra image shell so |R_i−R_j−T| ≤ rcut is complete.
    int m[3] = {0, 0, 0};
    pair_image_counts(cell_bohr, periodic, rcut, m);

    // Coordination numbers: Grimme (molecular/PySCF) or CP2K tanh (GPW).
    std::vector<double> cn(n, 0.0);
    std::vector<std::vector<DCN>> dcn(n);
    for (int i = 0; i < n; ++i) {
        const int zi = Z[i];
        for (int j = 0; j < n; ++j) {
            const int zj = Z[j];
            const double rcovab = params.rcov[zi] + params.rcov[zj];
            for (int tx = -m[0]; tx <= m[0]; ++tx)
                for (int ty = -m[1]; ty <= m[1]; ++ty)
                    for (int tz = -m[2]; tz <= m[2]; ++tz) {
                        if (j == i && tx == 0 && ty == 0 && tz == 0)
                            continue;
                        const double dx =
                            pos_bohr[i][0] - pos_bohr[j][0] - tx * cell_bohr[0];
                        const double dy =
                            pos_bohr[i][1] - pos_bohr[j][1] - ty * cell_bohr[1];
                        const double dz =
                            pos_bohr[i][2] - pos_bohr[j][2] - tz * cell_bohr[2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > cn2 || r2 < 1.0e-12)
                            continue;
                        const double rab = std::sqrt(r2);
                        double cnab, dcnab;
                        if (cp2k_cn)
                            cnparam_d3(rab, rcovab, cnab, dcnab);
                        else
                            cnparam_grimme(rab, rcovab, cnab, dcnab);
                        if (cp2k_cn && cnab <= kEpsCn)
                            continue;
                        cn[i] += cnab;
                        dcn[i].push_back({j, dcnab, {dx, dy, dz}});
                    }
        }
    }

    std::vector<double> dEdCN(n, 0.0);
    double energy = 0.0;
    const bool grimme_atm = calculate_c9 && !cp2k_cn;
    AtmWorkspace standalone;
    if (grimme_atm) {
        if (!workspace) {
            standalone.resize(n, periodic ? cell_bohr : nullptr);
            workspace = &standalone;
        }
        if (workspace->images.size() != Z.size())
            throw std::runtime_error("ATM atom count changed, rebuild DFTB2");
        for (auto& list : workspace->images)
            list.clear();
    }

    for (int i = 0; i < n; ++i) {
        const int za = Z[i];
        for (int j = i; j < n; ++j) {
            const int zb = Z[j];
            const auto& refs = params.c6ab[za][zb];
            if (refs.empty())
                continue;
            double c6, dc6a, dc6b;
            getc6(refs, cn[i], cn[j], c6, dc6a, dc6b);
            if (c6 <= 0.0)
                continue;
            if (grimme_atm)
                workspace->pairs[pair_slot(i, j)] = {
                    std::sqrt(c6), params.r0ab[za][zb], dc6a / (2 * c6),
                    dc6b / (2 * c6)};
            const double r2r4ab = params.r2r4[za] * params.r2r4[zb];
            const double c8 = 3.0 * c6 * r2r4ab;
            const double dc8a = 3.0 * dc6a * r2r4ab;
            const double dc8b = 3.0 * dc6b * r2r4ab;
            // BJ damping radius f = a1 √(C8/C6) + a2  (geometry-independent
            // for fixed CN; CN-derivatives of f enter via dC6/dCN, dC8/dCN).
            const double r0 = a1 * std::sqrt(c8 / c6) + a2;
            const double r0_2 = r0 * r0;
            const double r0_6 = r0_2 * r0_2 * r0_2;
            const double r0_8 = r0_6 * r0_2;

            for (int tx = -m[0]; tx <= m[0]; ++tx)
                for (int ty = -m[1]; ty <= m[1]; ++ty)
                    for (int tz = -m[2]; tz <= m[2]; ++tz) {
                        if (j == i && tx == 0 && ty == 0 && tz == 0)
                            continue;
                        const double fac = (i == j) ? 0.5 : 1.0;
                        const double rx =
                            pos_bohr[i][0] - pos_bohr[j][0] - tx * cell_bohr[0];
                        const double ry =
                            pos_bohr[i][1] - pos_bohr[j][1] - ty * cell_bohr[1];
                        const double rz =
                            pos_bohr[i][2] - pos_bohr[j][2] - tz * cell_bohr[2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > rcut2 || r2 <= 1.0e-6)
                            continue;
                        if (grimme_atm && r2 <= cn2) {
                            auto& list = workspace->images[i];
                            if (list.size() == list.capacity())
                                throw std::runtime_error(
                                    "ATM cell contracted beyond image "
                                    "capacity, rebuild DFTB2");
                            list.push_back({j, r2, {-rx, -ry, -rz}});
                        }
                        const double dr = std::sqrt(r2);
                        const double r6 = r2 * r2 * r2;
                        const double r8 = r6 * r2;

                        const double den6 = r6 + r0_6;
                        const double den8 = r8 + r0_8;
                        const double e6 = s6 * fac * c6 / den6;
                        const double e8 = s8 * fac * c8 / den8;
                        energy -= e6 + e8;

                        // E = −s6 fac C6/den6 − s8 fac C8/den8
                        // ∂E/∂R = s6 fac C6 · 6 R^5 / den6² + s8 fac C8 · 8 R^7 / den8²
                        //       = s6 fac C6 · (6 r6/R) / den6² + …
                        // F_i = −∇_i E = −(∂E/∂R) r̂ with r̂ = (R_i−R_j)/R
                        // Store as F_i -= pref * r_vec with pref = (∂E/∂R)/R.
                        const double dE_dR =
                            s6 * fac * c6 * (6.0 * r6 / dr) / (den6 * den6)
                            + s8 * fac * c8 * (8.0 * r8 / dr) / (den8 * den8);
                        const double pref = dE_dR / dr;
                        const double fx = pref * rx;
                        const double fy = pref * ry;
                        const double fz = pref * rz;
                        res.forces[i][0] -= fx;
                        res.forces[i][1] -= fy;
                        res.forces[i][2] -= fz;
                        res.forces[j][0] += fx;
                        res.forces[j][1] += fy;
                        res.forces[j][2] += fz;
                        // Pair virial with image vector r (F_i = −pref r):
                        // matches Σ_a r_a ⊗ F_a for molecular pairs and the
                        // image form for PBC. Off-diag doubled like DFTB2.
                        res.virial[0] -= pref * rx * rx;
                        res.virial[1] -= pref * ry * ry;
                        res.virial[2] -= pref * rz * rz;
                        res.virial[3] -= 2.0 * pref * rx * ry;
                        res.virial[4] -= 2.0 * pref * rx * rz;
                        res.virial[5] -= 2.0 * pref * ry * rz;

                        // CN-chain: ∂E/∂CN through C6/C8 (f also depends on
                        // √(C8/C6); include d f / d C for forces accuracy).
                        // E_pair = −s6 C6/den6 − s8 C8/den8
                        // ∂E/∂C6 = −s6/den6 + s6 C6/den6² · ∂(r0^6)/∂C6
                        //        − s8 C8/den8² · ∂(r0^8)/∂C6  (and C8=3 C6 r2r4)
                        // With r0 = a1 √(C8/C6)+a2 = a1√(3 r2r4)+a2 independent
                        // of C6 scale (C8/C6 = 3 r2r4 constant w.r.t C6), so
                        // r0 is CN-dependent only through the interpolated ratio
                        // when dc6/dcn differ — use finite product rule on e.
                        // For energy-only consumers this is unused; for forces:
                        dEdCN[i] +=
                            -s6 * fac * dc6a / den6 - s8 * fac * dc8a / den8;
                        dEdCN[j] +=
                            -s6 * fac * dc6b / den6 - s8 * fac * dc8b / den8;
                    }
        }
    }

    if (grimme_atm) {
        if (energy_only)
            accumulate_grimme_atm<false>(*workspace, cn2, energy, res, dEdCN);
        else
            accumulate_grimme_atm<true>(*workspace, cn2, energy, res, dEdCN);
    } else if (calculate_c9) {
        // D3 ATM uses s9 = s6 (CP2K qs_dispersion_d3), independent of BJ s8.
        accumulate_atm_c9(Z, pos_bohr, cell_bohr, periodic, params, cn, rcut,
                          /*s9=*/s6, energy, res.forces, dEdCN);
    }

    for (int i = 0; i < n; ++i) {
        for (const auto& d : dcn[i]) {
            const double drk =
                std::sqrt(d.rik[0] * d.rik[0] + d.rik[1] * d.rik[1]
                          + d.rik[2] * d.rik[2]);
            const double s = dEdCN[i] * d.dval / drk;
            const double fx = s * d.rik[0];
            const double fy = s * d.rik[1];
            const double fz = s * d.rik[2];
            res.forces[i][0] -= fx;
            res.forces[i][1] -= fy;
            res.forces[i][2] -= fz;
            res.forces[d.k][0] += fx;
            res.forces[d.k][1] += fy;
            res.forces[d.k][2] += fz;
            // CN-chain forces also carry a pair virial on rik.
            res.virial[0] -= s * d.rik[0] * d.rik[0];
            res.virial[1] -= s * d.rik[1] * d.rik[1];
            res.virial[2] -= s * d.rik[2] * d.rik[2];
            res.virial[3] -= 2.0 * s * d.rik[0] * d.rik[1];
            res.virial[4] -= 2.0 * s * d.rik[0] * d.rik[2];
            res.virial[5] -= 2.0 * s * d.rik[1] * d.rik[2];
        }
    }

    res.energy = energy;
    return res;
}

// Molecular algorithm: direct transplant of simple-dftd3 v1.7.0 commit
// 84cb7cddd8d6669c4ecd59b06d53e0d373656239, src/dftd3/model.f90
// (weight_references/get_atomic_c6), ncoord.f90, damping/rational.f90 and zero.f90
// (get_dispersion_derivs), disp.f90; LGPL-3.0-or-later. Reference data from
// src/dftd3/reference.f90 and data/r4r2.f90; covrad from mctc-lib v0.7.0,
// src/mctc/data/covrad.f90 (Apache-2.0).
// mctc-lib v0.7.0 CODATA 2018 Bohr radius [Angstrom].
constexpr double molecular_bohr = 0.5291772109044924;

D3ZeroDamping::D3ZeroDamping(double rs6, double rs8)
    : pairs(kD3MolecularMaxElem + 1) {
    const auto& ref = d3_molecular_reference();
    for (int hi = 1; hi <= kD3MolecularMaxElem; ++hi)
        for (int lo = 1; lo <= hi; ++lo) {
            const int pair = lo - 1 + hi * (hi - 1) / 2;
            const double r0 = basis_data::kD3ReferenceR0[pair] / molecular_bohr;
            const double r6 = rs6 * r0, r8 = rs8 * r0;
            pairs[hi][lo] = pairs[lo][hi] = {3 * ref.r2r4[hi] * ref.r2r4[lo],
                                             r6 * r6, r8 * r8};
        }
}

D3MolecularReference::D3MolecularReference() : c6(kD3MolecularMaxElem + 1) {
    using namespace basis_data;
    for (int a = 1; a <= kD3MolecularMaxElem; ++a) {
        reference_count[a] = kD3ReferenceCount[a - 1];
        for (int i = 0; i < 7; ++i)
            reference_cn[a][i] = kD3ReferenceCN[a - 1][i];
        rcov[a] = (4.0 / 3.0) * kD3MolecularCovrad[a - 1] / molecular_bohr;
        r2r4[a] =
            std::sqrt(0.5 * kD3MolecularR4R2[a - 1] * std::sqrt(double(a)));
    }
    for (int a = 1; a <= kD3MolecularMaxElem; ++a)
        for (int b = 1; b <= kD3MolecularMaxElem; ++b) {
            auto& refs = c6[a][b];
            refs.fill(0.0);
            const int hi = std::max(a, b), lo = std::min(a, b);
            const int pair = lo - 1 + hi * (hi - 1) / 2;
            for (int i = 0; i < reference_count[a]; ++i)
                for (int j = 0; j < reference_count[b]; ++j) {
                    const double value =
                        kD3ReferenceC6[pair][a > b ? i + 7 * j : j + 7 * i];
                    if (!std::isfinite(value) || value < 0)
                        throw std::runtime_error(
                            "D3: invalid reference coefficient");
                    refs[7 * i + j] = value;
                }
        }
}

const D3MolecularReference& d3_molecular_reference() {
    static const D3MolecularReference reference;
    return reference;
}

void D3MolecularWorkspace::resize(std::size_t n) {
    z.resize(n);
    pos.resize(n);
    cn.resize(n);
    dedcn.resize(n);
    weight.resize(n);
    derivative.resize(n);
}

void D3MolecularWorkspace::evaluate(const D3MolecularReference& ref, double s6,
                                    double s8, double a1, double a2,
                                    double cn_cutoff, double pair_cutoff,
                                    double& energy,
                                    std::vector<std::array<double, 3>>& forces,
                                    const D3ZeroDamping* zero, double width) {
    const auto n = z.size();
    energy = 0;
    std::fill(forces.begin(), forces.end(), std::array<double, 3>{});
    std::fill(cn.begin(), cn.end(), 0.0);
    std::fill(dedcn.begin(), dedcn.end(), 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        if (z[i] < 1 || z[i] > kD3MolecularMaxElem)
            throw std::invalid_argument(
                "Molecular D3: elemental Z must be in [1,103]");
        for (double v : pos[i])
            if (!std::isfinite(v))
                throw std::invalid_argument(
                    "Molecular D3: positions must be finite");
    }
    const double cn2 = cn_cutoff * cn_cutoff, pair2 = pair_cutoff * pair_cutoff;
    // ncoord.f90: every contribution within the independent CN cutoff survives.
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j) {
            double r2 = 0;
            for (int d = 0; d < 3; ++d) {
                const double v = pos[i][d] - pos[j][d];
                r2 += v * v;
            }
            if (r2 < 1e-12)
                throw std::invalid_argument(
                    "Molecular D3: coincident atomic positions");
            if (r2 > cn2)
                continue;
            const double rc = ref.rcov[z[i]] + ref.rcov[z[j]];
            const double count =
                1.0 / (1.0 + std::exp(-16.0 * (rc / std::sqrt(r2) - 1.0)));
            cn[i] += count;
            cn[j] += count;
        }
    // model.f90 weight_references: log-sum-exp normalization and its derivative.
    for (std::size_t i = 0; i < n; ++i) {
        const int nr = ref.reference_count[z[i]];
        const auto& rcn = ref.reference_cn[z[i]];
        auto& w = weight[i];
        auto& dw = derivative[i];
        w.fill(0);
        dw.fill(0);
        double dmin = std::numeric_limits<double>::max();
        for (int r = 0; r < nr; ++r) {
            const double dc = rcn[r] - cn[i];
            dmin = std::min(dmin, dc * dc);
        }
        double norm = 0, mean = 0;
        for (int r = 0; r < nr; ++r) {
            const double dc = rcn[r] - cn[i];
            w[r] = std::exp(-4.0 * (dc * dc - dmin));
            norm += w[r];
        }
        for (int r = 0; r < nr; ++r) {
            w[r] /= norm;
            mean += w[r] * 8.0 * (rcn[r] - cn[i]);
        }
        for (int r = 0; r < nr; ++r)
            dw[r] = w[r] * (8.0 * (rcn[r] - cn[i]) - mean);
    }
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j) {
            std::array<double, 3> v{};
            double r2 = 0;
            for (int d = 0; d < 3; ++d) {
                v[d] = pos[i][d] - pos[j][d];
                r2 += v[d] * v[d];
            }
            if (r2 > pair2)
                continue;
            // model.f90 get_atomic_c6: reference-pair interpolation, both
            // derivatives.
            const auto& refs = ref.c6[z[i]][z[j]];
            const int ni = ref.reference_count[z[i]];
            const int nj = ref.reference_count[z[j]];
            double c6 = 0, di = 0, dj = 0;
            for (int a = 0; a < ni; ++a)
                for (int b = 0; b < nj; ++b) {
                    const double value = refs[7 * a + b];
                    c6 += weight[i][a] * weight[j][b] * value;
                    di += derivative[i][a] * weight[j][b] * value;
                    dj += weight[i][a] * derivative[j][b] * value;
                }
            double edisp, gdisp;
            if (zero) {
                const auto term = zero->pairs[z[i]][z[j]].radial(r2, s6, s8);
                edisp = term.value;
                gdisp = term.slope;
            } else {
                const double rr = 3 * ref.r2r4[z[i]] * ref.r2r4[z[j]];
                const double r0 = a1 * std::sqrt(rr) + a2, r02 = r0 * r0;
                const double r06 = r02 * r02 * r02, r08 = r06 * r02,
                             r4 = r2 * r2;
                const double t6 = 1.0 / (r4 * r2 + r06),
                             t8 = 1.0 / (r4 * r4 + r08);
                edisp = s6 * t6 + s8 * rr * t8;
                gdisp =
                    -6 * s6 * r4 * t6 * t6 - 8 * s8 * rr * r4 * r2 * t8 * t8;
            }
            ATV::dispersion::internal::switch_d3_pair(r2, pair_cutoff, width,
                                                      edisp, gdisp);
            energy -= c6 * edisp;
            dedcn[i] -= di * edisp;
            dedcn[j] -= dj * edisp;
            for (int d = 0; d < 3; ++d) {
                const double force = c6 * gdisp * v[d];
                forces[i][d] += force;
                forces[j][d] -= force;
            }
        }
    // ncoord.f90 add_coordination_number_derivs: contract the entire CN chain.
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j) {
            std::array<double, 3> v{};
            double r2 = 0;
            for (int d = 0; d < 3; ++d) {
                v[d] = pos[i][d] - pos[j][d];
                r2 += v[d] * v[d];
            }
            if (r2 > cn2)
                continue;
            const double r = std::sqrt(r2);
            const double rc = ref.rcov[z[i]] + ref.rcov[z[j]];
            const double count = 1.0 / (1.0 + std::exp(-16.0 * (rc / r - 1.0)));
            const double dcdr = -count * (1.0 - count) * 16.0 * rc / r2;
            for (int d = 0; d < 3; ++d) {
                const double force = -(dedcn[i] + dedcn[j]) * dcdr * v[d] / r;
                forces[i][d] += force;
                forces[j][d] -= force;
            }
        }
}

} // namespace gpw
} // namespace cpu
} // namespace ATV
