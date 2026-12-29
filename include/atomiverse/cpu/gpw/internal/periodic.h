/// @file cpu/gpw/internal/periodic.h
/// @brief Orthorhombic Γ-point lattice-image enumeration shared by the analytic
///        one-electron / GTH integrals and the grid collocation.
///
/// At the Γ point each contracted basis function is a periodic image sum
/// χ_μ(r) = Σ_T φ_μ(r − T) over lattice vectors T = (t_x a, t_y b, t_z c). The
/// analytic overlap/kinetic/pseudopotential matrices and the real-space density
/// collocation must use the *same* set of images for the invariant
/// ∫ρ dr = Tr(P S) to hold. This header centralizes the per-axis image count so
/// both sides derive it from one shared cutoff radius (set by EPS_DEFAULT).
#pragma once

#include <array>
#include <cmath>
#include <vector>

namespace ATV::cpu::gpw
{

/// @brief Per-axis half-count of lattice images covering a radius `rcut`.
///
/// For an orthorhombic cell an image t_d a_d can contribute to an integral whose
/// integrand reaches `rcut` only if |t_d| a_d <= rcut, i.e. |t_d| <= rcut / a_d.
/// @param L Box lengths a,b,c [Bohr].
/// @param periodic When false, all counts are 0 (isolated / Martyna-Tuckerman).
/// @param rcut Reach of the integrand [Bohr] (e.g. twice the basis radius for a
///        Gaussian *pair*).
/// @param m Output: half-count per axis; images run t_d ∈ [-m[d], m[d]].
inline void image_counts(const double L[3], bool periodic, double rcut, int m[3])
{
    for (int d = 0; d < 3; ++d)
        m[d] = (periodic && L[d] > 0.0) ? static_cast<int>(std::ceil(rcut / L[d] - 1e-12)) : 0;
}

/// @brief Image counts for a PAIR lattice sum over centers anywhere in the cell.
///
/// `image_counts` covers |T| <= rcut, which is right only when both centers sit at
/// the same point. A pair sum screens on |R_A - R_B - T| <= reach, so it needs
/// |T| <= |R_A - R_B| + reach — and two centers can be a full cell edge apart. One
/// extra shell per axis covers that: m[d] = ceil(rcut/L[d]) + 1.
///
/// Without that shell the Γ-point sum is truncated and is no Gram matrix: the
/// unit-diagonal overlap of a slab with 13726 functions has s_min = -1.92. A
/// single atom at the origin does not show it, because R_A = R_B.
///
/// @param L        Orthorhombic cell edges [Bohr].
/// @param periodic false ⇒ all counts 0 (isolated).
/// @param rcut     Largest pair reach [Bohr] (e.g. 2·rmax).
/// @param m        Out: images to sum per axis.
inline void pair_image_counts(const double L[3], bool periodic, double rcut, int m[3])
{
    image_counts(L, periodic, rcut, m);
    if (periodic)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (L[d] > 0.0)
                m[d] += 1;
        }
    }
}

/// @brief One lattice image.
struct LatticeImage
{
    std::array<int, 3> cell{};     ///< Cells along each axis.
    std::array<double, 3> shift{}; ///< The same translation [Bohr].
};

/// @brief All images within the half-counts, z running fastest.
/// @param m Half-count per axis.
/// @param L Box lengths a,b,c [Bohr].
/// @return (2m+1)^3 images in lexicographic order.
inline std::vector<LatticeImage> lattice_images(const int m[3], const double L[3])
{
    std::vector<LatticeImage> images;
    images.reserve((2 * static_cast<std::size_t>(m[0]) + 1) * (2 * static_cast<std::size_t>(m[1]) + 1) *
                   (2 * static_cast<std::size_t>(m[2]) + 1));
    for (int x = -m[0]; x <= m[0]; ++x)
    {
        for (int y = -m[1]; y <= m[1]; ++y)
        {
            for (int z = -m[2]; z <= m[2]; ++z)
                images.push_back({{x, y, z}, {x * L[0], y * L[1], z * L[2]}});
        }
    }
    return images;
}

} // namespace ATV::cpu::gpw
