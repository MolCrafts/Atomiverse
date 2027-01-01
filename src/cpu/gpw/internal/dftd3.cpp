/// @file cpu/gpw/internal/dftd3.cpp
/// @brief PBE DFT-D3 (zero damping) energy + analytic forces (see header).
///
/// D3 for a single (Γ-point, orthorhombic) cell: coordination numbers and the
/// two-body C6/C8 dispersion are summed over lattice images out to `rcut`, and
/// the analytic forces include both the explicit R-dependence of the damped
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
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/dispersion/internal/dftd3_reference.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/gpw/internal/dispersion_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu::gpw
{

namespace
{

// --- PBE zero-damping parameters ---
constexpr double kS6 = 1.0;
constexpr double kS8 = 0.722;
constexpr double kSr6 = 1.217;
constexpr double kSr8 = 1.0;
constexpr double kAlp6 = 14.0;
constexpr double kAlp8 = 16.0; // alp6 + 2
constexpr double kK1 = 16.0;
constexpr double kK3 = -4.0;
constexpr double kEpsCn = 1.0e-6;

using Vec3 = std::array<double, 3>;

/// A function of a distance and its derivative.
struct Radial
{
    double value = 0.0;
    double slope = 0.0;
};

/// Interpolated C6 of a pair [a.u.] and its derivatives with respect to the
/// coordination numbers of both atoms.
struct PairC6
{
    double value = 0.0;
    double da = 0.0;
    double db = 0.0;
};

/// @brief One stored CN-derivative contribution dCN_i/dR towards neighbour k.
/// `dval` = dCN/dR along the unit vector to neighbour `k`, `rik` = R_i - R_k
/// (the displacement used for the direction).
struct DCN
{
    int k;       ///< neighbour atom index.
    double dval; ///< dCN/dr_ik.
    Vec3 rik;    ///< R_i - R_k [Bohr].
};

/// @brief D3 coordination-number counting function and its radial derivative.
///
/// rr = rcovab/rab, ee = exp(-k1(rr-1)), fz = ½(1 - tanh(rab - 2 rcovab)) (a
/// second cutoff for long-range smoothness), cn = ff·fz with ff = 1/(1+ee). dcn
/// is d(cn)/d(rab).
/// @param rab Pair distance [Bohr].
/// @param rcovab Combined (k2-folded) covalent radius rcov_A + rcov_B [Bohr].
/// @return The contribution to the coordination number and its derivative.
Radial cnparam_d3(double rab, double rcovab)
{
    const double rr = rcovab / rab;
    const double ee = std::exp(-kK1 * (rr - 1.0));
    const double th = std::tanh(rab - 2.0 * rcovab);
    const double fz = 0.5 * (1.0 - th);
    const double dfz = 0.5 * (th * th - 1.0);
    const double ff = 1.0 / (1.0 + ee);
    return {ff * fz, -fz * ff * ff * kK1 * rr / rab * ee + ff * dfz};
}

/// @brief Original Grimme D3 coordination-number increment.
///
/// cn = 1/(1+exp(-k1*((rcovA+rcovB)/r - 1))), k1 = 16.
/// @param rab Pair distance [Bohr].
/// @param rcovab Combined covalent radius (k2-folded) [Bohr].
/// @return The contribution to the coordination number and its derivative.
Radial cnparam_grimme(double rab, double rcovab)
{
    const double rr = rcovab / rab;
    const double ee = std::exp(-kK1 * (rr - 1.0));
    const double ff = 1.0 / (1.0 + ee);
    return {ff, -ff * ff * kK1 * rr / rab * ee};
}

/// @brief Zero-damping factor f_{d,n}(rab) and its derivative.
///
/// f = fab·fcc, fab = 1/(1+6(rab/(srn·rcutab))^{-alpn}); fcc is a fifth-order
/// smoothstep that takes f from 1 to 0 over [rcut-1, rcut].
/// @param rab Pair distance [Bohr].
/// @param rcutab Damping radius R0_AB [Bohr].
/// @param srn Range scaling s_{r,n}.
/// @param alpn Damping exponent α_n.
/// @param rcut Hard cutoff [Bohr].
/// @return The damping factor and its derivative.
Radial damping_d3(double rab, double rcutab, double srn, double alpn, double rcut)
{
    const double rl = rcut - 1.0;
    const double ru = rcut;
    double fcc = 0.0;
    double dfcc = 0.0;
    if (rab >= ru)
        return {0.0, 0.0};
    if (rab <= rl)
    {
        fcc = 1.0;
    }
    else
    {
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
    return {fab * fcc, dfab * fcc + fab * dfcc};
}

/// @brief CN-interpolated C6^AB and its CN-derivatives.
///
/// Gaussian-weighted average over reference states:
/// C6 = Σ_ij C6ref_ij W_ij / Σ_ij W_ij, W_ij = exp(k3((cnref_i-cnA)²+(cnref_j-cnB)²)).
/// @param refs Reference states for the ordered pair (A,B).
/// @param nci Coordination number of A.
/// @param ncj Coordination number of B.
PairC6 getc6(const std::vector<dispersion::D3C6Ref>& refs, double nci, double ncj)
{
    double rsave = 1.0e99;
    double c6mem = -1.0e99;
    double rsum = 0.0;
    double csum = 0.0;
    double dza = 0.0;
    double dwa = 0.0;
    double dzb = 0.0;
    double dwb = 0.0;
    double last_c6 = 0.0;
    for (const auto& rf : refs)
    {
        const double cr6 = rf.c6;
        if (cr6 <= 0.0)
            continue;
        last_c6 = cr6;
        const double cn1 = rf.cn_a;
        const double cn2 = rf.cn_b;
        const double r = (cn1 - nci) * (cn1 - nci) + (cn2 - ncj) * (cn2 - ncj);
        if (r < rsave)
        {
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
    if (!(rsum > 1.0e-66))
        return {c6mem, 0.0, 0.0};
    const double c6 = csum / rsum;
    return {c6, (dza - c6 * dwa) / rsum, (dzb - c6 * dwb) / rsum};
}

/// Add the force and the virial of a pair term.
/// @param slope Derivative of the energy along the distance, divided by it.
/// @param r R_i - R_j [Bohr].
void add_pair(D3Result& res, int i, int j, double slope, const Vec3& r)
{
    for (int d = 0; d < 3; ++d)
    {
        res.forces[i][d] -= slope * r[d];
        res.forces[j][d] += slope * r[d];
        res.virial[d] -= slope * r[d] * r[d];
    }
    // Both off-diagonal strain entries vary together.
    res.virial[3] -= 2.0 * slope * r[0] * r[1];
    res.virial[4] -= 2.0 * slope * r[0] * r[2];
    res.virial[5] -= 2.0 * slope * r[1] * r[2];
}

/// Coordination numbers and their derivatives.
struct Coordination
{
    std::vector<double> cn;
    std::vector<std::vector<DCN>> neighbors;

    /// @param tanh_cn Counting function with the long-range tanh factor.
    Coordination(const std::vector<int>& Z, const std::vector<Vec3>& pos, const double cell[3], const int m[3],
                 const dispersion::D3Params& params, double cutoff2, bool tanh_cn)
        : cn(Z.size(), 0.0), neighbors(Z.size())
    {
        const int n = static_cast<int>(Z.size());
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                const double rcovab = params.rcov[Z[i]] + params.rcov[Z[j]];
                internal::for_each_image(pos[i], pos[j], i == j, cell, m, cutoff2, [&](const Vec3& r, double r2) {
                    if (r2 < 1.0e-12)
                        return;
                    const double rab = std::sqrt(r2);
                    const Radial count = tanh_cn ? cnparam_d3(rab, rcovab) : cnparam_grimme(rab, rcovab);
                    if (tanh_cn && count.value <= kEpsCn)
                        return;
                    cn[i] += count.value;
                    neighbors[i].push_back({j, count.slope, r});
                });
            }
        }
    }

    /// Add the forces that act through the coordination numbers.
    /// @param dEdCN Derivative of the energy by each coordination number.
    void add_forces(const std::vector<double>& dEdCN, D3Result& res) const
    {
        for (std::size_t i = 0; i < cn.size(); ++i)
        {
            for (const DCN& d : neighbors[i])
            {
                const double drk = std::sqrt(d.rik[0] * d.rik[0] + d.rik[1] * d.rik[1] + d.rik[2] * d.rik[2]);
                add_pair(res, static_cast<int>(i), d.k, dEdCN[i] * d.dval / drk, d.rik);
            }
        }
    }
};

/// Axilrod-Teller-Muto energy and derivatives of single triangles.
struct TriangleSum
{
    const std::vector<int>& Z;
    const dispersion::D3Params& params;
    const std::vector<double>& cn;
    double rcut;
    double s9;
    D3Result& res;
    std::vector<double>& dEdCN;

    /// @param weight Share of this triangle in the energy per cell.
    void add(int i, int j, int k, const Vec3& a, const Vec3& b, const Vec3& c, double r2ab, double weight) const
    {
        const auto& refs_ab = params.c6ab[Z[i]][Z[j]];
        const auto& refs_bc = params.c6ab[Z[j]][Z[k]];
        const auto& refs_ca = params.c6ab[Z[k]][Z[i]];
        if (refs_bc.empty() || refs_ca.empty())
            return;
        const double rcut2 = rcut * rcut;
        const Vec3 bc{b[0] - c[0], b[1] - c[1], b[2] - c[2]};
        const double r2bc = bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2];
        if (r2bc >= rcut2)
            return;
        const Vec3 ca{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double r2ca = ca[0] * ca[0] + ca[1] * ca[1] + ca[2] * ca[2];
        if (r2ca >= rcut2)
            return;
        const double r2abc = r2ab * r2bc * r2ca;
        // The upper bound is an empirical screen.
        if (r2abc <= 0.001 || r2abc > 0.01 * rcut2 * rcut2 * rcut2)
            return;

        const PairC6 c6ab = getc6(refs_ab, cn[i], cn[j]);
        const PairC6 c6bc = getc6(refs_bc, cn[j], cn[k]);
        const PairC6 c6ca = getc6(refs_ca, cn[k], cn[i]);
        if (c6ab.value <= 0.0 || c6bc.value <= 0.0 || c6ca.value <= 0.0)
            return;
        const double c9 = -std::sqrt(c6ab.value * c6bc.value * c6ca.value);
        const double rabc = std::pow(r2abc, 1.0 / 6.0);
        const double r0 = std::cbrt(params.r0ab[Z[i]][Z[j]] * params.r0ab[Z[j]][Z[k]] * params.r0ab[Z[k]][Z[i]]);
        const Radial damping = damping_d3(rabc, r0, 4.0 / 3.0, 16.0, rcut);
        const double s1 = r2ab + r2bc - r2ca;
        const double s2 = r2ab + r2ca - r2bc;
        const double s3 = r2ca + r2bc - r2ab;
        const double ang = 0.375 * s1 * s2 * s3 / r2abc + 1.0;
        const double r2abc15 = std::pow(r2abc, 1.5);
        const double e9 = s9 * weight * damping.value * c9 * ang / r2abc15;
        res.energy -= e9;

        double de91 = s9 * weight * damping.slope * c9 * ang / r2abc15;
        de91 = -de91 / 3.0 * rabc + 3.0 * e9;
        const double dea = s9 * weight * damping.value * c9 / std::pow(r2abc, 2.5) * 0.75;
        const double s123 = s1 * s2 * s3;
        const auto slope = [&](double r2, double mixed) { return de91 / r2 + dea * s123 / r2 - dea * mixed; };
        add_pair(res, i, j, slope(r2ab, s2 * s3 + s1 * s3 - s1 * s2), {a[0] - b[0], a[1] - b[1], a[2] - b[2]});
        add_pair(res, j, k, slope(r2bc, s2 * s3 - s1 * s3 + s1 * s2), bc);
        add_pair(res, k, i, slope(r2ca, -s2 * s3 + s1 * s3 + s1 * s2), ca);

        // The energy -e9 depends on each C6 through its square root.
        dEdCN[i] += (-0.5 * e9 / c6ab.value) * c6ab.da + (-0.5 * e9 / c6ca.value) * c6ca.db;
        dEdCN[j] += (-0.5 * e9 / c6ab.value) * c6ab.db + (-0.5 * e9 / c6bc.value) * c6bc.da;
        dEdCN[k] += (-0.5 * e9 / c6bc.value) * c6bc.db + (-0.5 * e9 / c6ca.value) * c6ca.da;
    }
};

/// Weight of a triangle whose atoms repeat, as ordered pairs count its images
/// more than once.
double repeated_atom_weight(int i, int j, int k)
{
    if (i == j && i == k)
        return 1.0 / 3.0;
    return i == j || i == k || j == k ? 0.5 : 1.0;
}

/// @brief Axilrod–Teller–Muto three-body C9.
///
/// Every leg is shorter than the cutoff. The geometric mean of the legs damps
/// with α=16 and sr=4/3.
void accumulate_atm_c9(const std::vector<Vec3>& pos_raw, const double cell[3], bool periodic,
                       const TriangleSum& triangles)
{
    const std::vector<int>& Z = triangles.Z;
    const int n = static_cast<int>(Z.size());
    if (n < 3 && !periodic)
        return;
    const double rcut2 = triangles.rcut * triangles.rcut;
    int m[3] = {0, 0, 0};
    image_counts(cell, periodic, triangles.rcut, m);

    // The images form a finite window with hard cutoffs, so the triangles at
    // the boundary depend on where an atom sits in the cell. Wrapped
    // coordinates give translated copies of a molecule equal forces.
    std::vector<Vec3> pos = pos_raw;
    for (Vec3& p : pos)
    {
        for (int d = 0; d < 3 && periodic; ++d)
        {
            if (cell[d] > 0.0)
                p[d] -= cell[d] * std::round(p[d] / cell[d]);
        }
    }
    const std::vector<LatticeImage> images = lattice_images(m, cell);
    constexpr std::array<int, 3> kHome{0, 0, 0};
    const auto moved = [&](int atom, const LatticeImage& image) {
        return Vec3{pos[atom][0] + image.shift[0], pos[atom][1] + image.shift[1], pos[atom][2] + image.shift[2]};
    };

    // Atom a is at home. The pairs ab are a half list: one orientation per
    // image for two atoms, both for an atom with its own images. The classes
    // of the third atom are: all at home; ab at home; and b and c in two other
    // cells, which finds every triangle three times.
    const auto add_third_atoms = [&](int i, int j, const Vec3& b, const std::array<int, 3>& tb, double r2ab) {
        const bool pair_at_home = tb == kHome;
        for (const LatticeImage& third : images)
        {
            const bool third_at_home = third.cell == kHome;
            if (!pair_at_home && (third.cell == tb || third_at_home))
                continue;
            const int first = pair_at_home && third_at_home ? std::max(i, j) + 1 : 0;
            const double share = pair_at_home ? 1.0 : 1.0 / 3.0;
            for (int k = first; k < n; ++k)
                triangles.add(i, j, k, pos[i], b, moved(k, third), r2ab, repeated_atom_weight(i, j, k) * share);
        }
    };
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            if (triangles.params.c6ab[Z[i]][Z[j]].empty())
                continue;
            for (const LatticeImage& second : images)
            {
                const Vec3 b = moved(j, second);
                const Vec3 ab{pos[i][0] - b[0], pos[i][1] - b[1], pos[i][2] - b[2]};
                const double r2ab = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                if (r2ab < rcut2 && r2ab > 1.0e-12)
                    add_third_atoms(i, j, b, second.cell, r2ab);
            }
        }
    }
}

} // namespace

D3Result dftd3_pbe(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                   const double cell_bohr[3], bool periodic, const dispersion::D3Params& params, double rcut_bohr,
                   bool calculate_c9)
{
    const int n = static_cast<int>(Z.size());
    D3Result res;
    res.forces.assign(n, {0.0, 0.0, 0.0});
    if (n == 0)
        return res;

    const double rcut = rcut_bohr;
    const double rcut2 = rcut * rcut;
    int m[3] = {0, 0, 0};
    image_counts(cell_bohr, periodic, rcut, m);
    const Coordination coordination(Z, pos_bohr, cell_bohr, m, params, rcut2, /*tanh_cn=*/true);
    const std::vector<double>& cn = coordination.cn;

    std::vector<double> dEdCN(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            const auto& refs = params.c6ab[Z[i]][Z[j]];
            if (refs.empty())
                continue;
            const PairC6 c6 = getc6(refs, cn[i], cn[j]);
            const double r2r4ab = params.r2r4[Z[i]] * params.r2r4[Z[j]];
            const double c8 = 3.0 * c6.value * r2r4ab;
            const double dc8a = 3.0 * c6.da * r2r4ab;
            const double dc8b = 3.0 * c6.db * r2r4ab;
            const double r0ab = params.r0ab[Z[i]][Z[j]];
            const double fac = i == j ? 0.5 : 1.0;
            internal::for_each_image(
                pos_bohr[i], pos_bohr[j], i == j, cell_bohr, m, rcut2, [&](const Vec3& r, double r2) {
                    if (r2 <= 1.0e-6)
                        return;
                    const double dr = std::sqrt(r2);
                    const double r6 = r2 * r2 * r2;
                    const double r8 = r6 * r2;
                    const Radial f6 = damping_d3(dr, r0ab, kSr6, kAlp6, rcut);
                    const Radial f8 = damping_d3(dr, r0ab, kSr8, kAlp8, rcut);
                    res.energy -= kS6 * fac * c6.value * f6.value / r6 + kS8 * fac * c8 * f8.value / r8;

                    const double de6 = -kS6 * c6.value / r6 * (f6.slope - 6.0 * f6.value / dr);
                    const double de8 = -kS8 * c8 / r8 * (f8.slope - 8.0 * f8.value / dr);
                    add_pair(res, i, j, (de6 + de8) * fac / dr, r);
                    dEdCN[i] += -kS6 * fac * c6.da * f6.value / r6 - kS8 * fac * dc8a * f8.value / r8;
                    dEdCN[j] += -kS6 * fac * c6.db * f6.value / r6 - kS8 * fac * dc8b * f8.value / r8;
                });
        }
    }
    if (calculate_c9)
        accumulate_atm_c9(pos_bohr, cell_bohr, periodic, {Z, params, cn, rcut, /*s9=*/kS6, res, dEdCN});
    coordination.add_forces(dEdCN, res);
    return res;
}

namespace
{

// Pack the upper triangle by row, including the diagonal for repeated images.
// As k increases, the inner loop streams through rows i and j together.
std::size_t pair_slot(std::size_t i, std::size_t j, std::size_t n)
{
    return i * (2 * n + 1 - i) / 2 + (j - i); // i <= j
}

template <bool Molecular>
void add_atm_edge(AtmWorkspace::Partial& partial, int i, int j, const AtmWorkspace::AtmPair& pair, const Vec3& d,
                  double slope, double e)
{
    auto& local = partial.result;
    auto& cn = partial.cn;
    cn[i] += e * pair.left;
    cn[j] += e * pair.right;
    for (int a = 0; a < 3; ++a)
    {
        const double f = slope * d[a];
        local.forces[i][a] += f;
        local.forces[j][a] -= f;
        if constexpr (!Molecular)
            local.virial[a] -= f * d[a];
    }
    if constexpr (!Molecular)
    {
        // Both off-diagonal strain entries vary together in DFTB2.
        local.virial[3] -= 2 * slope * d[0] * d[1];
        local.virial[4] -= 2 * slope * d[0] * d[2];
        local.virial[5] -= 2 * slope * d[1] * d[2];
    }
}

// Sorted lattice images of repeated sites contribute all permutations
// of those images. Divide by the factorial of the repeated count.
double image_multiplicity(int i, int j, int k)
{
    if (i == k)
        return 1. / 6;
    return i == j || j == k ? 0.5 : 1.;
}

void append_atm_image(AtmWorkspace& work, int i, int j, double r2, const Vec3& r)
{
    auto& list = work.images[i];
    if (list.size() == list.capacity())
        throw std::runtime_error("ATM cell contracted beyond image capacity, rebuild DFTB2");
    list.push_back({j, r2, {-r[0], -r[1], -r[2]}});
}

// A self-image edge is a lattice vector. Subtracting translated coordinates
// can put one of the two opposite images just outside the inclusive cutoff.
void restore_self_image_bohr(const Box* box, int i, int j, Vec3& d)
{
    if (!box || i != j)
        return;
    const auto s = box->to_fractional(
        {d[0] * units::kBohrInAngstrom, d[1] * units::kBohrInAngstrom, d[2] * units::kBohrInAngstrom});
    const auto r = box->to_cartesian({std::round(s[0]), std::round(s[1]), std::round(s[2])});
    d = {r[0] * units::kAngstromInBohr, r[1] * units::kAngstromInBohr, r[2] * units::kAngstromInBohr};
}

// Three-body term and its derivatives. The BJ traversal already visits each
// forward image within the common cutoff.
template <bool Derivatives, bool Molecular = false>
void accumulate_grimme_atm(AtmWorkspace& work, double cutoff2, D3Result& result, std::vector<double>& adjoint,
                           double scale = 1, const Vec3* positions = nullptr, const Box* box = nullptr)
{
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
        std::ranges::fill(local.forces, std::array<double, 3>{});
        std::ranges::fill(cn, 0.);
#ifdef _OPENMP
#pragma omp for schedule(dynamic) nowait
#endif
        for (int i = 0; i < n; ++i)
        {
            const auto& list = images[i];
            // Keep both image orders for equal atom indices (image_multiplicity).
            std::size_t first = 0;
            for (const auto& ij : list)
            {
                const int j = ij.atom;
                if constexpr (Molecular)
                {
                    ++first; // Sorted forward rows give exactly i < j < k.
                }
                else
                {
                    while (list[first].atom < j)
                        ++first;
                }
                const auto& ab = pairs[pair_slot(i, j, n)];
                for (std::size_t next = first; next < list.size(); ++next)
                {
                    const auto& ik = list[next];
                    const int k = ik.atom;
                    std::array<double, 3> d{};
                    for (int a = 0; a < 3; ++a)
                    {
                        // Match the cutoff decision made when storing the molecular jk edge.
                        if constexpr (Molecular)
                        {
                            d[a] = positions[k][a] - positions[j][a];
                        }
                        else
                        {
                            d[a] = ik.displacement[a] - ij.displacement[a];
                        }
                    }
                    restore_self_image_bohr(box, j, k, d);
                    const double z = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if (z > cutoff2 || (!Molecular && z <= 1e-6))
                        continue;
                    const auto& ac = pairs[pair_slot(i, k, n)];
                    const auto& bc = pairs[pair_slot(j, k, n)];
                    const double weight = Molecular ? scale : image_multiplicity(i, j, k);
                    const double c9 = weight * ab.root * ac.root * bc.root;
                    namespace d3 = ATV::pw::internal::d3;
                    const double damping = ab.damping * ac.damping * bc.damping;
                    const auto term = Molecular ? d3::triangle_with_power(ij.squared, ik.squared, z, damping)
                                                : d3::triangle(ij.squared, ik.squared, z, damping);
                    const double e = c9 * term.energy;
                    local.energy += e;
                    if constexpr (!Derivatives)
                        continue;
                    add_atm_edge<Molecular>(work.partials[thread], i, j, ab, ij.displacement,
                                            2 * c9 * term.derivative[0], e);
                    add_atm_edge<Molecular>(work.partials[thread], i, k, ac, ik.displacement,
                                            2 * c9 * term.derivative[1], e);
                    add_atm_edge<Molecular>(work.partials[thread], j, k, bc, d, 2 * c9 * term.derivative[2], e);
                }
            }
        }
#ifdef _OPENMP
#pragma omp critical(atv_d3_atm_reduce)
#endif
        {
            result.energy += local.energy;
            for (int i = 0; i < n; ++i)
            {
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

void AtmWorkspace::accumulate(double cutoff2, D3Result& result, std::vector<double>& adjoint, bool gradients,
                              const Box* box)
{
    if (gradients)
    {
        accumulate_grimme_atm<true>(*this, cutoff2, result, adjoint, 1., nullptr, box);
    }
    else
    {
        accumulate_grimme_atm<false>(*this, cutoff2, result, adjoint, 1., nullptr, box);
    }
}

void AtmWorkspace::resize(int n, const double* cell, double cutoff)
{
    pairs.resize(pair_slot(n, n, n)); // Start of the first empty row.
    images.resize(n);
    // The fractional interval on axis d has width 2 cutoff / face_height[d].
    std::size_t copies = 1;
    if (cell)
    {
        for (int a = 0; a < 3; ++a)
        {
            if (!(cell[a] > 0) || !std::isfinite(cell[a]))
                throw std::invalid_argument("ATM requires finite positive face heights");
            const double width = 2 * cutoff / cell[a];
            const auto room = std::vector<AtmImage>{}.max_size() / std::max(1, n) / copies;
            if (!(width >= 0 && width < static_cast<double>(room)))
                throw std::length_error("ATM image capacity exceeds addressable storage");
            copies *= 1 + static_cast<std::size_t>(width);
        }
    }
    for (int i = 0; i < n; ++i)
        images[i].reserve((n - i) * copies);
    int threads = 1;
#ifdef _OPENMP
    if (n > 8)
        threads = std::min(n, omp_get_max_threads());
#endif
    partials.resize(threads);
    for (auto& part : partials)
    {
        part.result.forces.resize(n);
        part.cn.resize(n);
    }
}

D3Result dftd3_pbe_bj(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                      const double cell_bohr[3], bool periodic, const dispersion::D3Params& params, double rcut_bohr,
                      double s6, double s8, double a1, double a2, bool tanh_cn, bool calculate_c9,
                      AtmWorkspace* workspace, bool energy_only)
{
    const int n = static_cast<int>(Z.size());
    D3Result res;
    res.forces.assign(n, {0.0, 0.0, 0.0});
    if (n == 0)
        return res;

    const double rcut2 = rcut_bohr * rcut_bohr;
    // Coordination and ATM edges are limited to 40 Bohr.
    const double cn2 = tanh_cn ? rcut2 : std::min(rcut2, 1600.0);
    int m[3] = {0, 0, 0};
    pair_image_counts(cell_bohr, periodic, rcut_bohr, m);
    const Coordination coordination(Z, pos_bohr, cell_bohr, m, params, cn2, tanh_cn);
    const std::vector<double>& cn = coordination.cn;

    std::vector<double> dEdCN(n, 0.0);
    const bool grimme_atm = calculate_c9 && !tanh_cn;
    AtmWorkspace standalone;
    if (grimme_atm)
    {
        if (!workspace)
        {
            standalone.resize(n, periodic ? cell_bohr : nullptr);
            workspace = &standalone;
        }
        if (workspace->images.size() != Z.size())
            throw std::runtime_error("ATM atom count changed, rebuild DFTB2");
        for (auto& list : workspace->images)
            list.clear();
    }

    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            const auto& refs = params.c6ab[Z[i]][Z[j]];
            if (refs.empty())
                continue;
            const PairC6 c6 = getc6(refs, cn[i], cn[j]);
            if (c6.value <= 0.0)
                continue;
            if (grimme_atm)
            {
                workspace->pairs[pair_slot(i, j, n)] = {std::sqrt(c6.value), params.r0ab[Z[i]][Z[j]],
                                                        c6.da / (2 * c6.value), c6.db / (2 * c6.value)};
            }
            const D3BJPair damping(3 * params.r2r4[Z[i]] * params.r2r4[Z[j]], a1, a2);
            const double fac = i == j ? 0.5 : 1.0;
            internal::for_each_image(pos_bohr[i], pos_bohr[j], i == j, cell_bohr, m, rcut2,
                                     [&](const Vec3& r, double r2) {
                                         if (r2 <= 1.0e-6)
                                             return;
                                         if (grimme_atm && r2 <= cn2)
                                         {
                                             append_atm_image(*workspace, i, j, r2, r);
                                         }
                                         const auto term = damping.radial(r2, s6, s8);
                                         res.energy -= fac * c6.value * term.value;
                                         add_pair(res, i, j, -fac * c6.value * term.slope, r);
                                         dEdCN[i] -= fac * c6.da * term.value;
                                         dEdCN[j] -= fac * c6.db * term.value;
                                     });
        }
    }

    if (grimme_atm)
    {
        workspace->accumulate(cn2, res, dEdCN, !energy_only);
    }
    else if (calculate_c9)
    {
        // The three-body term has the scale of the C6 term.
        accumulate_atm_c9(pos_bohr, cell_bohr, periodic, {Z, params, cn, rcut_bohr, /*s9=*/s6, res, dEdCN});
    }
    coordination.add_forces(dEdCN, res);
    return res;
}

// Molecular algorithm with the complete reference set.
namespace
{
constexpr double kAtmCutoff = 40; // Bohr per edge, independent of the two-body cutoff

double molecular_radius(int a, int b)
{
    const auto [lo, hi] = std::minmax(a, b);
    const int pair = lo - 1 + hi * (hi - 1) / 2;
    return dispersion::internal::kD3ReferenceR0[pair] * units::kAngstromInBohr;
}
} // namespace
D3ZeroDamping::D3ZeroDamping(double rs6, double rs8) : pairs(kD3MolecularMaxElem + 1)
{
    const auto& ref = d3_molecular_reference();
    for (int hi = 1; hi <= kD3MolecularMaxElem; ++hi)
    {
        for (int lo = 1; lo <= hi; ++lo)
        {
            const double r0 = molecular_radius(lo, hi);
            const double r6 = rs6 * r0;
            const double r8 = rs8 * r0;
            pairs[hi][lo] = pairs[lo][hi] = {3 * ref.r2r4[hi] * ref.r2r4[lo], r6 * r6, r8 * r8};
        }
    }
}

D3MolecularReference::D3MolecularReference() : c6(kD3MolecularMaxElem + 1)
{
    using namespace dispersion::internal;
    for (int a = 1; a <= kD3MolecularMaxElem; ++a)
    {
        reference_count[a] = kD3ReferenceCount[a - 1];
        for (int i = 0; i < 7; ++i)
            reference_cn[a][i] = kD3ReferenceCN[a - 1][i];
        rcov[a] = (4.0 / 3.0) * kD3MolecularCovrad[a - 1] * units::kAngstromInBohr;
        r2r4[a] = std::sqrt(0.5 * kD3MolecularR4R2[a - 1] * std::sqrt(static_cast<double>(a)));
    }
    for (int a = 1; a <= kD3MolecularMaxElem; ++a)
    {
        for (int b = 1; b <= kD3MolecularMaxElem; ++b)
        {
            auto& refs = c6[a][b];
            refs.fill(0.0);
            const int hi = std::max(a, b);
            const int lo = std::min(a, b);
            const int pair = lo - 1 + hi * (hi - 1) / 2;
            for (int i = 0; i < reference_count[a]; ++i)
            {
                for (int j = 0; j < reference_count[b]; ++j)
                {
                    const double value = kD3ReferenceC6[pair][a > b ? i + 7 * j : j + 7 * i];
                    if (!std::isfinite(value) || value < 0)
                        throw std::runtime_error("D3: invalid reference coefficient");
                    refs[7 * i + j] = value;
                }
            }
        }
    }
}

const D3MolecularReference& d3_molecular_reference()
{
    static const D3MolecularReference reference;
    return reference;
}

/// Half list of the atoms at their positions in Bohr, without a cell.
struct D3MolecularWorkspace::Neighbors
{
    PairList list;
    D3Result triple;

    // Without a provider, share the sorted atom indices among all forward
    // rows. A separation above reach on any axis excludes the pair. Sorting
    // costs O(n log n), then a sliding window builds the rows in O(n) space
    // without growing a pair arena as atoms move.
    void refresh(const std::vector<Vec3>& points, double reach)
    {
        const int n = static_cast<int>(points.size());
        auto& order = list.neighbors;
        std::iota(order.begin(), order.end(), 0);
        Vec3 extent{};
        for (int d = 0; d < 3; ++d)
        {
            const auto [lo, hi] = std::ranges::minmax_element(points, {}, [d](const Vec3& p) { return p[d]; });
            extent[d] = (*hi)[d] - (*lo)[d];
        }
        const auto axis = std::ranges::max_element(extent) - extent.begin();
        const auto coordinate = [&](int i) { return points[i][axis]; };
        std::ranges::sort(order, {}, coordinate);
        int end = 0;
        for (int row = 0; row < n; ++row)
        {
            const int i = order[row];
            while (end < n && coordinate(order[end]) - coordinate(i) <= reach)
                ++end;
            list.ilist[row] = i;
            list.firstneigh[i] = row + 1;
            list.numneigh[i] = end - row - 1;
        }
    }

    /// Use one image to identify each pair, then measure its open-space distance.
    template <class Visit>
    void for_each(const std::optional<NearestPairs>& mounted, const std::vector<Vec3>& points, double cutoff,
                  Visit&& visit) const
    {
        const auto pair = [&](int i, int j) {
            std::array<double, 3> v{};
            double r2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                v[d] = points[i][d] - points[j][d];
                r2 += v[d] * v[d];
            }
            if (r2 <= cutoff * cutoff)
                visit(i, j, v, r2);
        };
        if (!mounted)
        {
            list.for_each_pair(pair);
            return;
        }
        for (int i = 0; i < mounted->list().inum; ++i)
            mounted->for_each(i, [&](int j, double, double, double, double) { pair(i, j); });
    }
};

D3MolecularWorkspace::D3MolecularWorkspace() : neighbors_(std::make_unique<Neighbors>()) {}
D3MolecularWorkspace::~D3MolecularWorkspace() = default;
D3MolecularWorkspace::D3MolecularWorkspace(D3MolecularWorkspace&&) noexcept = default;
D3MolecularWorkspace::D3MolecularWorkspace(const D3MolecularWorkspace& other)
    : z(other.z), pos(other.pos), cn(other.cn), dedcn(other.dedcn), weight(other.weight), derivative(other.derivative),
      neighbors_(std::make_unique<Neighbors>())
{
    resize(z.size(), other.s9_);
}

void D3MolecularWorkspace::resize(std::size_t n, double s9)
{
    auto& list = neighbors_->list;
    list.inum = static_cast<int>(n);
    list.neighbors.resize(n);
    list.ilist.resize(n);
    list.firstneigh.resize(n);
    list.numneigh.resize(n);
    s9_ = s9;
    if (s9_ > 0)
    {
        atm_.resize(static_cast<int>(n), nullptr);
        neighbors_->triple.forces.resize(n);
    }
    z.resize(n);
    pos.resize(n);
    cn.resize(n);
    dedcn.resize(n);
    weight.resize(n);
    derivative.resize(n);
}

void D3MolecularWorkspace::read_frame(const Frame& frame, double to_bohr, bool unwrap)
{
    const int n = frame.nlocal();
    if (z.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("Molecular D3: population changed, rebuild the mounted Potential");
    if (!n)
        return;
    const auto numbers = frame.span(kAtom_atomic_number);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto zz = frame.span(kAtom_z);
    const ImageInt* image = nullptr;
    if (unwrap && frame.has("atoms", "image") && !frame.block("atoms").unset("image"))
        image = frame.span(kAtom_image).data();
    for (int i = 0; i < n; ++i)
    {
        const auto shift = image ? cpu::internal::image_offset(frame.box, image, i) : ATV::Vec3::zeros();
        z[i] = numbers[i];
        pos[i] = {(x[i] + shift[0]) * to_bohr, (y[i] + shift[1]) * to_bohr, (zz[i] + shift[2]) * to_bohr};
    }
}

namespace
{
/// Normalized Gaussian weights of the reference states and their derivatives
/// by the coordination number.
void reference_weights(const D3MolecularReference& ref, int element, double cn, std::array<double, 7>& w,
                       std::array<double, 7>& dw)
{
    const int nr = ref.reference_count[element];
    const auto& rcn = ref.reference_cn[element];
    w.fill(0);
    dw.fill(0);
    double dmin = std::numeric_limits<double>::max();
    for (int r = 0; r < nr; ++r)
    {
        const double dc = rcn[r] - cn;
        dmin = std::min(dmin, dc * dc);
    }
    double norm = 0;
    double mean = 0;
    for (int r = 0; r < nr; ++r)
    {
        const double dc = rcn[r] - cn;
        w[r] = std::exp(-4.0 * (dc * dc - dmin));
        norm += w[r];
    }
    for (int r = 0; r < nr; ++r)
    {
        w[r] /= norm;
        mean += w[r] * 8.0 * (rcn[r] - cn);
    }
    for (int r = 0; r < nr; ++r)
        dw[r] = w[r] * (8.0 * (rcn[r] - cn) - mean);
}

/// C6 of one atom with every reference state of a partner element, contracted
/// over the states of the atom.
class AtomC6
{
  public:
    [[nodiscard]] PairC6 pair(const D3MolecularReference& ref, std::span<const int> species,
                              std::span<const std::array<double, 7>> weights,
                              std::span<const std::array<double, 7>> derivatives, std::size_t i, int j)
    {
        // Each row belongs to one partner element. Only the central atom changes.
        const int zj = species[j];
        if (atom != i)
        {
            atom = i;
            contract(ref, species[i], zj, weights[i], derivatives[i]);
        }
        PairC6 c6;
        for (int b = 0; b < ref.reference_count[zj]; ++b)
        {
            c6.value += value[b] * weights[j][b];
            c6.da += derivative[b] * weights[j][b];
            c6.db += value[b] * derivatives[j][b];
        }
        return c6;
    }

  private:
    std::size_t atom = std::numeric_limits<std::size_t>::max();
    std::array<double, 7> value{}, derivative{};

    void contract(const D3MolecularReference& ref, int zi, int zj, const std::array<double, 7>& w,
                  const std::array<double, 7>& dw)
    {
        const auto& refs = ref.c6[zi][zj];
        value.fill(0);
        derivative.fill(0);
        for (int a = 0; a < ref.reference_count[zi]; ++a)
        {
            for (int b = 0; b < ref.reference_count[zj]; ++b)
            {
                value[b] += w[a] * refs[7 * a + b];
                derivative[b] += dw[a] * refs[7 * a + b];
            }
        }
    }
};

void store_atm_edge(AtmWorkspace& atm, int i, int j, double r2, const Vec3& v, const PairC6& c6, double radius)
{
    // A half list can reverse an edge across cell bins. Store it
    // from the lower index to the higher, including both CN slopes.
    const int a = std::min(i, j);
    const int b = std::max(i, j);
    auto& pair = atm.pairs[pair_slot(a, b, atm.images.size())];
    pair = {};
    if (c6.value > 0)
    {
        const double half_inv = 0.5 / c6.value;
        // The geometric mean gives one (s_r,3 R0/r)^(α/3) factor per edge.
        // Compute the fractional power once per pair instead of once per triangle.
        using P = ATV::pw::internal::d3::AtmDamping;
        const double scaled = P::radius_scale * radius;
        const double factor = std::pow(scaled * scaled / r2, P::alpha / 6);
        pair = {std::sqrt(c6.value), factor, half_inv * c6.da, half_inv * c6.db};
        if (a == j)
            std::swap(pair.left, pair.right);
        atm.images[a].push_back({b, r2, a == j ? v : Vec3{-v[0], -v[1], -v[2]}});
    }
}

template <bool Derivatives>
void molecular_atm(AtmWorkspace& atm, const std::vector<Vec3>& pos, double scale, D3Result& triple,
                   std::vector<double>& adjoint)
{
    for (auto& images : atm.images)
        std::ranges::sort(images, {}, &AtmWorkspace::AtmImage::atom);
    triple.energy = 0;
    std::ranges::fill(triple.forces, Vec3{});
    accumulate_grimme_atm<Derivatives, true>(atm, kAtmCutoff * kAtmCutoff, triple, adjoint, scale, pos.data());
}
} // namespace

void D3PeriodicWorkspace::resize(int n)
{
    weight.resize(n);
    derivative.resize(n);
    dedcn.resize(n);
    result.forces.resize(n);
}

const D3Result& D3PeriodicWorkspace::evaluate(const LaunchContext& ctx, std::span<const int> species,
                                              const dispersion::D3Params& params, double cutoff, double s6, double s8,
                                              double a1, double a2, AtmWorkspace* atm, bool gradients)
{
    const auto& frame = ctx.frame;
    const int n = frame.nlocal();
    const auto* list = ctx.runtime.md.full_pair_list;
    const auto* owner = ctx.runtime.md.image_owner;
    const Box* box = frame.nghost() ? &frame.box : nullptr;
    if (!list || list->inum != n || list->n_rows < n)
        throw std::runtime_error("Periodic D3 requires a full NeighborList for all owned atoms");
    if (frame.nghost() && (!owner || ctx.runtime.md.image_owner_rows != frame.n_total()))
        throw std::runtime_error("Periodic D3 needs image owners on one process");
    if (weight.size() != species.size() || std::cmp_not_equal(n, species.size()) ||
        (atm && atm->images.size() != species.size()))
        throw std::runtime_error("Periodic D3 atom count changed, rebuild DFTB2");

    if (std::ranges::any_of(species, [](int z) { return z < 1 || z > dispersion::kMaxElem; }))
        throw std::invalid_argument("Periodic D3: missing element data");
    result.energy = 0;
    std::fill_n(result.virial, 6, 0.);
    std::ranges::fill(result.forces, Vec3{});
    std::ranges::fill(dedcn, 0.);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto& ref = d3_molecular_reference();
    const double pair2 = cutoff * cutoff;
    const double cn2 = std::min(pair2, 1600.);
    // Each ghost is an actual translated Cartesian point. Only its species,
    // C6 weights and force row belong to the central-cell owner.
    const auto visit = [&](int i, double limit, auto&& apply) {
        const int start = list->firstneigh[i];
        for (int k = 0; k < list->numneigh[i]; ++k)
        {
            const int row = list->neighbors[start + k];
            const int j = row < n ? row : owner[row];
            Vec3 d{(x[i] - x[row]) * units::kAngstromInBohr, (y[i] - y[row]) * units::kAngstromInBohr,
                   (z[i] - z[row]) * units::kAngstromInBohr};
            restore_self_image_bohr(box, i, j, d);
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (r2 > limit || r2 <= 1e-6)
                continue;
            if (j < 0 || j >= n)
                throw std::runtime_error("Periodic D3 needs a local owner for every image");
            apply(j, d, r2);
        }
    };
    for (int i = 0; i < n; ++i)
    {
        double cn = 0;
        visit(i, cn2, [&](int j, const Vec3&, double r2) {
            cn += cnparam_grimme(std::sqrt(r2), ref.rcov[species[i]] + ref.rcov[species[j]]).value;
        });
        reference_weights(ref, species[i], cn, weight[i], derivative[i]);
    }
    std::array<AtomC6, dispersion::kMaxElem + 1> contracted{};
    for (int i = 0; i < n; ++i)
    {
        std::array<std::optional<D3BJPair>, dispersion::kMaxElem + 1> damping;
        if (atm)
            atm->images[i].clear();
        visit(i, pair2, [&](int j, const Vec3& d, double r2) {
            if (j < i)
                return;
            const int zi = species[i];
            const int zj = species[j];
            if (!damping[zj])
                damping[zj].emplace(3 * ref.r2r4[zi] * ref.r2r4[zj], a1, a2);
            const auto c6 = contracted[zj].pair(ref, species, weight, derivative, i, j);
            if (atm && r2 <= cn2)
            {
                append_atm_image(*atm, i, j, r2, d);
                atm->pairs[pair_slot(i, j, n)] = {std::sqrt(c6.value), params.r0ab[zi][zj], c6.da / (2 * c6.value),
                                                  c6.db / (2 * c6.value)};
            }
            const auto term = damping[zj]->radial(r2, s6, s8);
            const double scale = i == j ? 0.5 : 1.;
            result.energy -= scale * c6.value * term.value;
            if (gradients)
            {
                add_pair(result, i, j, -scale * c6.value * term.slope, d);
                dedcn[i] -= scale * c6.da * term.value;
                dedcn[j] -= scale * c6.db * term.value;
            }
        });
        if (atm)
            std::ranges::sort(atm->images[i], {}, &AtmWorkspace::AtmImage::atom);
    }
    if (atm)
        atm->accumulate(cn2, result, dedcn, gradients, box);
    // Each directed edge contributes to just its centre's CN. This also
    // counts a self-image once for strain, while its endpoint forces cancel.
    if (gradients)
    {
        for (int i = 0; i < n; ++i)
        {
            visit(i, cn2, [&](int j, const Vec3& d, double r2) {
                const double r = std::sqrt(r2);
                const auto g = cnparam_grimme(r, ref.rcov[species[i]] + ref.rcov[species[j]]);
                add_pair(result, i, j, dedcn[i] * g.slope / r, d);
            });
        }
    }
    return result;
}

D3BJPair::D3BJPair(double q, double a1, double a2) : q_(q)
{
    const double r0 = a1 * std::sqrt(q) + a2;
    const double r02 = r0 * r0;
    sixth_ = r02 * r02 * r02;
    eighth_ = sixth_ * r02;
}

dispersion::internal::D3ZeroPair::Radial D3BJPair::radial(double r2, double s6, double s8) const
{
    const double r4 = r2 * r2;
    const double t6 = 1.0 / (r4 * r2 + sixth_);
    const double t8 = 1.0 / (r4 * r4 + eighth_);
    const double edisp = s6 * t6 + s8 * q_ * t8;
    const double gdisp = -6 * s6 * r4 * t6 * t6 - 8 * s8 * q_ * r4 * r2 * t8 * t8;
    return {edisp, gdisp};
}

double D3MolecularWorkspace::bj_energy(const NearestPairs& pairs, std::span<const D3BJPair> damping, double s6,
                                       double s8, double to_bohr)
{
    const auto& ref = d3_molecular_reference();
    std::array<AtomC6, kD3MolecularMaxElem + 1> rows;
    for (std::size_t i = 0; i < z.size(); ++i)
    {
        if (z[i] < 1 || z[i] > kD3MolecularMaxElem || static_cast<std::size_t>(z[i] * (z[i] + 1) / 2) > damping.size())
            throw std::invalid_argument("D3(BJ): missing element-pair damping data");
        reference_weights(ref, z[i], cn[i], weight[i], derivative[i]);
    }
    double energy = 0;
    for (int i = 0; i < static_cast<int>(z.size()); ++i)
    {
        pairs.for_each(i, [&](int j, double, double, double, double distance_sq) {
            const double r2 = distance_sq * to_bohr * to_bohr;
            const double c6 = rows[z[j]].pair(ref, z, weight, derivative, i, j).value;
            const auto [lo, hi] = std::minmax(z[i], z[j]);
            energy -= c6 * damping[hi * (hi - 1) / 2 + lo - 1].radial(r2, s6, s8).value;
        });
    }
    return energy;
}

void D3MolecularWorkspace::evaluate(const D3MolecularReference& ref, double s6, double s8, double a1, double a2,
                                    double cn_cutoff, double pair_cutoff, double& energy,
                                    std::vector<std::array<double, 3>>& forces, const D3ZeroDamping* zero, double width,
                                    const LaunchContext* mounted, double to_bohr)
{
    const auto n = z.size();
    energy = 0;
    std::ranges::fill(forces, std::array<double, 3>{});
    std::ranges::fill(cn, 0.0);
    std::ranges::fill(dedcn, 0.0);
    for (std::size_t i = 0; i < n; ++i)
    {
        if (z[i] < 1 || z[i] > kD3MolecularMaxElem)
            throw std::invalid_argument("Molecular D3: elemental Z must be in [1,103]");
        for (double v : pos[i])
        {
            if (!std::isfinite(v))
                throw std::invalid_argument("Molecular D3: positions must be finite");
        }
    }
    if (n == 0)
        return;
    const bool triples = s9_ > 0;
    const double edge_cutoff = triples ? std::max(pair_cutoff, kAtmCutoff) : pair_cutoff;
    const double reach = std::max(cn_cutoff, edge_cutoff);
    std::optional<NearestPairs> candidates;
    const double cutoff = reach / to_bohr;
    const auto* list = mounted ? mounted->runtime.md.pair_list : nullptr;
    if (list && list->cutoff >= cutoff && list->cutoff + mounted->runtime.md.neighbor_skin > cutoff)
    {
        candidates.emplace(*mounted, NeighborListMode::Half, cutoff, "Molecular D3");
    }
    else if (mounted && triples)
    {
        throw std::runtime_error("Molecular D3 ATM needs a NeighborList covering all cutoffs with positive skin "
                                 "or a larger neighbor cutoff");
    }
    else
    {
        neighbors_->refresh(pos, reach);
    }
    // Every contribution within the independent CN cutoff survives.
    neighbors_->for_each(candidates, pos, cn_cutoff,
                         [&](std::size_t i, int j, const std::array<double, 3>&, double r2) {
                             if (r2 < 1e-12)
                                 throw std::invalid_argument("Molecular D3: coincident atomic positions");
                             const double rc = ref.rcov[z[i]] + ref.rcov[z[j]];
                             const double count = 1.0 / (1.0 + std::exp(-16.0 * (rc / std::sqrt(r2) - 1.0)));
                             cn[i] += count;
                             cn[j] += count;
                         });
    for (std::size_t i = 0; i < n; ++i)
        reference_weights(ref, z[i], cn[i], weight[i], derivative[i]);
    std::array<AtomC6, kD3MolecularMaxElem + 1> rows;
    if (triples)
    {
        for (auto& images : atm_.images)
            images.clear();
    }
    neighbors_->for_each(
        candidates, pos, edge_cutoff, [&](std::size_t i, int j, const std::array<double, 3>& v, double r2) {
            const PairC6 c6 = rows[z[j]].pair(ref, z, weight, derivative, i, j);
            if (triples && r2 <= kAtmCutoff * kAtmCutoff)
            {
                store_atm_edge(atm_, static_cast<int>(i), j, r2, v, c6, molecular_radius(z[i], z[j]));
            }
            if (r2 > pair_cutoff * pair_cutoff)
                return;
            auto [edisp, gdisp] = zero ? zero->pairs[z[i]][z[j]].radial(r2, s6, s8)
                                       : D3BJPair(3 * ref.r2r4[z[i]] * ref.r2r4[z[j]], a1, a2).radial(r2, s6, s8);
            ATV::dispersion::internal::switch_d3_pair(r2, pair_cutoff, width, edisp, gdisp);
            energy -= c6.value * edisp;
            dedcn[i] -= c6.da * edisp;
            dedcn[j] -= c6.db * edisp;
            for (int d = 0; d < 3; ++d)
            {
                const double force = c6.value * gdisp * v[d];
                forces[i][d] += force;
                forces[j][d] -= force;
            }
        });
    if (triples)
    {
        const bool gradients =
            mounted == nullptr || (mounted->forces_requested && mounted->runtime.exec.forces_requested);
        auto& triple = neighbors_->triple;
        if (gradients)
        {
            molecular_atm<true>(atm_, pos, s9_, triple, dedcn);
            for (std::size_t i = 0; i < n; ++i)
            {
                for (int d = 0; d < 3; ++d)
                    forces[i][d] += triple.forces[i][d];
            }
        }
        else
        {
            molecular_atm<false>(atm_, pos, s9_, triple, dedcn);
        }
        energy += triple.energy;
    }
    // Contract the entire CN chain.
    neighbors_->for_each(candidates, pos, cn_cutoff,
                         [&](std::size_t i, int j, const std::array<double, 3>& v, double r2) {
                             const double r = std::sqrt(r2);
                             const double rc = ref.rcov[z[i]] + ref.rcov[z[j]];
                             const double count = 1.0 / (1.0 + std::exp(-16.0 * (rc / r - 1.0)));
                             const double dcdr = -count * (1.0 - count) * 16.0 * rc / r2;
                             for (int d = 0; d < 3; ++d)
                             {
                                 const double force = -(dedcn[i] + dedcn[j]) * dcdr * v[d] / r;
                                 forces[i][d] += force;
                                 forces[j][d] -= force;
                             }
                         });
}

} // namespace ATV::cpu::gpw
