/// @file src/cpu/semiempirical/xtb_shell.h
/// @brief Contracted shells and orthogonalization of concentric s shells.
#pragma once
#include "xtb_sto_ng.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::semiempirical::internal::basis
{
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
