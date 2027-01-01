/// @file src/cpu/semiempirical/dftb2_forces_common.h
/// @brief Shared force and strain contributions for DFTB2 on the mio set.
#pragma once

#include "dftb2_hamiltonian.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{

inline double pair_repulsive_dE_dr(int za, int zb, double r_A)
{
    return internal::MioSkTable{za, zb}.d_repulsive_dr(r_A);
}

/// The force on a from the bond a→b is ∂E/∂R; b feels the opposite.
inline void add_pair_force(const double (&dE_dR)[3], int a, int b, AccReal* fx, AccReal* fy, AccReal* fz)
{
    fx[a] += static_cast<AccReal>(dE_dR[0]);
    fy[a] += static_cast<AccReal>(dE_dR[1]);
    fz[a] += static_cast<AccReal>(dE_dR[2]);
    fx[b] -= static_cast<AccReal>(dE_dR[0]);
    fy[b] -= static_cast<AccReal>(dE_dR[1]);
    fz[b] -= static_cast<AccReal>(dE_dR[2]);
}

/// Add the bond R [Å] to ∂E/∂ε in the order xx, yy, zz, xy, xz, yz.
inline void add_bond_strain(const double (&dE_dR)[3], const double (&R)[3], double (&dE_de)[6])
{
    dE_de[0] += dE_dR[0] * R[0];
    dE_de[1] += dE_dR[1] * R[1];
    dE_de[2] += dE_dR[2] * R[2];
    dE_de[3] += dE_dR[0] * R[1] + dE_dR[1] * R[0];
    dE_de[4] += dE_dR[0] * R[2] + dE_dR[2] * R[0];
    dE_de[5] += dE_dR[1] * R[2] + dE_dR[2] * R[1];
}

/// Fold γ's own gradient into the accumulators the SK walk already fills.
///
/// γ is Ewald-summed, so its derivative has a reciprocal half that no
/// real-space walk can produce; `GammaLattice` owns value and derivative
/// together so the two cannot drift apart.
inline void add_gamma_gradient(const internal::GammaLattice& gam, const std::vector<double>& dq, bool want_forces,
                               AccReal* fx, AccReal* fy, AccReal* fz, double* dE_de)
{
    const std::size_t n = gam.molecular_rows().empty() ? dq.size() : gam.molecular_rows().size();
    const bool f = want_forces && fx != nullptr && fy != nullptr && fz != nullptr;
    if (!f && dE_de == nullptr)
        return;
    std::vector<double> gx;
    std::vector<double> gy;
    std::vector<double> gz;
    if (f)
    {
        gx.assign(n, 0.0);
        gy.assign(n, 0.0);
        gz.assign(n, 0.0);
    }
    gam.add_gradient(dq.data(), f ? gx.data() : nullptr, f ? gy.data() : nullptr, f ? gz.data() : nullptr, dE_de);
    if (f)
    {
        for (std::size_t a = 0; a < n; ++a)
        {
            fx[a] += static_cast<AccReal>(gx[a]);
            fy[a] += static_cast<AccReal>(gy[a]);
            fz[a] += static_cast<AccReal>(gz[a]);
        }
    }
}

/// Strain derivative of the self-images (A, A+T). The bond is T alone,
/// independent of every nuclear coordinate, so they carry **no force** — but
/// |T| scales with the cell, so the virial must carry them. Omitting them is
/// invisible for a molecule in a large box (every image is beyond r_cut) and
/// wrong for any cell whose own images sit inside it.
///
/// @param contract Writes ∂E/∂T of the SK block of one image. The derivative
///                 of γ is not part of it; `GammaLattice::add_gradient` owns it.
template <class Contract>
void add_self_image_strain(const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0, const int* type,
                           const std::vector<LatVec>& images, const std::vector<double>& eps_at_a,
                           const std::vector<double>& eps_at_b, double (&dE_de)[6], Contract contract)
{
    for (std::size_t a = 0; a < el.size(); ++a)
    {
        const auto& ea = *el[a];
        const double rcut = pair_rcut_A(ea, ea, type[a], type[a]);
        for (const auto& T : images)
        {
            const double r = std::sqrt(T.tx * T.tx + T.ty * T.ty + T.tz * T.tz);
            if (r < 1e-12 || r > rcut)
                continue;
            const double dir[3] = {T.tx / r, T.ty / r, T.tz / r};
            // Factor 1: the image walk already visits both T and −T, and the
            // (a,a) block is contracted whole, not upper-triangle only.
            // ½(ε_A + ε_A) = ε_A is the Mulliken split of the a<b blocks.
            double dE_dT[3] = {0, 0, 0};
            contract(T, r, ea, ao0[a], eps_at_a[a], eps_at_b[a], dE_dT);
            // E_rep is half-weighted per ordered image.
            const double half_pair = 0.5 * pair_repulsive_dE_dr(type[a], type[a], r);
            for (int k = 0; k < 3; ++k)
                dE_dT[k] += half_pair * dir[k];
            add_bond_strain(dE_dT, {T.tx, T.ty, T.tz}, dE_de);
        }
    }
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
