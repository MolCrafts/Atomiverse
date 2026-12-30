/// @file src/cpu/semiempirical/xtb_basis.h
/// @brief Minimal basis shared by the extended tight-binding methods: Stewart
///        expansions, contracted s/p/d shells and covalent radii.
#pragma once
#include "atomiverse/core/dispersion/dftd3_tables.h"
#include "atomiverse/core/unit_constants.h"
#include <cmath>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu::semiempirical::internal::basis
{
inline constexpr double kPi = std::numbers::pi;
inline constexpr double kA2Bohr = units::kAngstromInBohr;

/// One least-squares Gaussian expansion of a Slater orbital at zeta = 1.
struct StewartRow
{
    int ng, n, l;
    double alpha[6], coeff[6];
};

// Stewart, J. Chem. Phys. 52, 431 (1970).
inline constexpr StewartRow kStewart[] = {
    {3, 1, 0, {2.227660584, 4.057711562e-1, 1.098175104e-1}, {1.543289673e-1, 5.353281423e-1, 4.446345422e-1}},
    {4,
     1,
     0,
     {5.216844534, 9.546182760e-1, 2.652034102e-1, 8.801862774e-2},
     {5.675242080e-2, 2.601413550e-1, 5.328461143e-1, 2.916254405e-1}},
    {2, 2, 0, {1.292278611e-1, 4.908584205e-2}, {7.470867124e-1, 2.855980556e-1}},
    {3, 2, 0, {2.581578398, 1.567622104e-1, 6.018332272e-2}, {-5.994474934e-2, 5.960385398e-1, 4.581786291e-1}},
    {4,
     2,
     0,
     {1.161525551e+1, 2.000243111, 1.607280687e-1, 6.125744532e-2},
     {-1.198411747e-2, -5.472052539e-2, 5.805587176e-1, 4.770079976e-1}},
    {6,
     2,
     0,
     {2.768496241e+1, 5.077140627, 1.426786050, 2.040335729e-1, 9.260298399e-2, 4.416183978e-2},
     {-4.151277819e-3, -2.067024148e-2, -5.150303337e-2, 3.346271174e-1, 5.621061301e-1, 1.712994697e-1}},
    {3, 2, 1, {9.192379002e-1, 2.359194503e-1, 8.009805746e-2}, {1.623948553e-1, 5.661708862e-1, 4.223071752e-1}},
    {4,
     2,
     1,
     {1.798260992, 4.662622228e-1, 1.643718620e-1, 6.543927065e-2},
     {5.713170255e-2, 2.857455515e-1, 5.517873105e-1, 2.632314924e-1}},
    {6,
     2,
     1,
     {5.868285913, 1.530329631, 5.475665231e-1, 2.288932733e-1, 1.046655969e-1, 4.948220127e-2},
     {7.924233646e-3, 5.144104825e-2, 1.898400060e-1, 4.049863191e-1, 4.012362861e-1, 1.051855189e-1}},
    {3, 3, 0, {5.641487709e-1, 6.924421391e-2, 3.269529097e-2}, {-1.782577972e-1, 8.612761663e-1, 2.261841969e-1}},
    {4,
     3,
     0,
     {1.513265591, 0.4262497508, 0.07643320863, 0.03760545063},
     {-0.03295496352, -0.1724516959, 0.7518511194, 0.3589627317}},
    {6,
     3,
     0,
     {3.273031938, 0.9200611311, 0.3593349765, 0.08636686991, 0.04797373812, 0.02724741144},
     {-0.006775596947, -0.05639325779, -0.1587856086, 0.5534527651, 0.501535102, 0.07223633674}},
    {3, 3, 1, {2.692880368, 0.1489359592, 0.0573958504}, {-0.01061945788, 0.5218564264, 0.5450015143}},
    {4,
     3,
     1,
     {1.853180239, 0.1915075719, 0.08655487938, 0.04184253862},
     {-0.01434249391, 0.2755177589, 0.5846750879, 0.2144986514}},
    {6,
     3,
     1,
     {5.077973607, 1.340786940, 0.2248434849, 0.1131741848, 0.06076408893, 0.03315424265},
     {-0.003329929840, -0.01419488340, 0.1639395770, 0.4485358256, 0.3908813050, 0.07411456232}},
    {3, 3, 2, {0.5229112225, 0.1639595876, 0.06386630021}, {0.1686596060, 0.5847984817, 0.4056779523}},
    {4,
     3,
     2,
     {0.9185846715, 0.2920461109, 0.1187568890, 0.05286755896},
     {0.05799057705, 0.3045581349, 0.5601358038, 0.2432423313}},
};

/// @brief Expand a Slater s, p or d orbital in `ng` normalized Gaussians.
/// @param ng Number of primitives.
/// @param n Principal quantum number.
/// @param l Angular momentum, 0, 1 or 2.
/// @param zeta Slater exponent [1/Bohr].
/// @param alpha Output, `ng` exponents [1/Bohr^2].
/// @param coeff Output, `ng` coefficients including the primitive norms.
/// @throws std::runtime_error for an expansion that is not tabulated.
inline void sto_ng(int ng, int n, int l, double zeta, double* alpha, double* coeff)
{
    for (const auto& row : kStewart)
    {
        if (row.ng != ng || row.n != n || row.l != l)
            continue;
        for (int i = 0; i < ng; ++i)
        {
            const double a = alpha[i] = row.alpha[i] * (zeta * zeta);
            // Cartesian norm (2a/pi)^(3/4) (4a)^(l/2), divided by sqrt((2l-1)!!).
            const double norm =
                std::pow(2.0 * a / kPi, 0.75) * (l == 2 ? 4 * a / std::numbers::sqrt3 : (l ? std::sqrt(4.0 * a) : 1.0));
            coeff[i] = row.coeff[i] * norm;
        }
        return;
    }
    throw std::runtime_error("xTB basis: no Stewart STO-" + std::to_string(ng) + "G for n=" + std::to_string(n) +
                             " l=" + std::to_string(l) + "; add a row to src/cpu/semiempirical/xtb_basis.h");
}

/// @brief Covalent radius [Bohr] of the exponential coordination number:
///        4/3 of the Pyykkö–Atsumi single-bond radius.
inline double d3_rcov_bohr(int z)
{
    using dispersion::tables::kRcovPyykko;
    if (z < 1 || z > std::ssize(kRcovPyykko))
        throw std::runtime_error("xTB basis: no covalent radius for Z=" + std::to_string(z));
    return (4.0 / 3.0) * kRcovPyykko[z - 1] * kA2Bohr;
}

struct Prim
{
    double a = 0;
    double c = 0;
};

struct Shell
{
    int atom = 0;
    int l = 0;
    int ao0 = 0;
    int nao = 1;
    bool valence = true;
    double h = 0;        ///< CN-shifted onsite [Hartree].
    double kcn = 0;      ///< dh/dCN = −kcn [Hartree].
    double shpoly = 0;   ///< k_poly.
    double hardness = 0; ///< η_l [Hartree].
    double n0 = 0;
    double gam3 = 0; ///< Atomic Γ (same on every shell of the atom).
    double rad = 0;
    std::vector<Prim> prim;
};

/// Overlap of two concentric contracted s shells.
inline double ss_overlap(const std::vector<Prim>& a, const std::vector<Prim>& b)
{
    double s = 0;
    for (const auto& p : a)
    {
        for (const auto& q : b)
        {
            const double axis = std::sqrt(kPi / (p.a + q.a));
            s += p.c * q.c * (axis * axis * axis);
        }
    }
    return s;
}

/// @brief Fill the primitives of shell `ish` of a tabulated element.
/// @param sh Shell to fill.
/// @param el Element row with `nprim`, `pqn`, `ang` and `zeta`.
/// @param ish Shell index in the row.
/// @param ortho_against Valence s shell of the same atom that a second s
///        shell is made orthogonal to and renormalized; null for none.
template <class Element>
void fill_shell_prims(Shell& sh, const Element& el, int ish, const Shell* ortho_against)
{
    const int ng = el.nprim[ish];
    double alpha[6];
    double coeff[6];
    sto_ng(ng, el.pqn[ish], el.ang[ish], el.zeta[ish], alpha, coeff);
    sh.prim.resize(static_cast<std::size_t>(ng));
    for (int i = 0; i < ng; ++i)
        sh.prim[static_cast<std::size_t>(i)] = {alpha[i], coeff[i]};
    // Contractions of normalized primitives stay as they are.
    if (!ortho_against)
        return;
    const double s = ss_overlap(ortho_against->prim, sh.prim);
    for (const auto& p : ortho_against->prim)
        sh.prim.push_back({p.a, -s * p.c});
    const double self = ss_overlap(sh.prim, sh.prim);
    if (!(self > 0))
        throw std::runtime_error("xTB basis: non-positive shell self-overlap");
    const double norm = 1.0 / std::sqrt(self);
    for (auto& p : sh.prim)
        p.c *= norm;
}

} // namespace ATV::cpu::semiempirical::internal::basis
