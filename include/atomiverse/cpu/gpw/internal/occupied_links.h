/// @file cpu/gpw/internal/occupied_links.h
/// @brief Overlaps between occupied Bloch states at neighbouring k-points.
#pragma once

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/linalg/matrix.h"

#include <array>
#include <complex>
#include <optional>
#include <vector>

namespace ATV::cpu::gpw
{
class PeriodicWannier;
struct PeriodicWannierResult;
} // namespace ATV::cpu::gpw

namespace ATV::cpu::gpw::internal
{

/// Localize a frozen, isolated manifold. A second occupation selects collinear spin.
PeriodicWannierResult localize_occupied(const PeriodicWannier& wannier, const GpwGeometry& geometry,
                                        const GpwResult& result, int n_up, std::optional<int> n_down, double screen);

/// Require an empty level at every k and a common indirect gap above resolution [Ha].
void require_isolated_manifold(const GpwResult& result, int n_up, std::optional<int> n_down, double resolution);

/// @brief A step from one sampled k-point to another.
struct KpointLink
{
    int bra;                      ///< Index of k.
    int ket;                      ///< Index of the point equivalent to k+b.
    std::array<double, 3> b_bohr; ///< b, Cartesian and unwrapped [Bohr⁻¹].
};

/// @brief ⟨ψ_{m,k}| e^{−ib·r} |ψ_{n,k+b}⟩ for a list of links.
///
/// The basis-function part depends on neither spin nor occupation, so it is
/// built once and serves both spin channels.
class OccupiedLinks
{
  public:
    /// @param geometry Basis, radii, images and cell of the finished SCF.
    /// @param k_frac Fractional k-points of that SCF.
    /// @param links Links to evaluate.
    /// @param screen Gaussian-product screen of the SCF (dimensionless).
    OccupiedLinks(const GpwGeometry& geometry, const std::vector<std::array<double, 3>>& k_frac,
                  std::vector<KpointLink> links, double screen);

    /// @brief Link matrices of one spin channel.
    /// @param orbitals Bloch orbitals per k-point, columns by ascending energy.
    /// @param n_occ Number of occupied columns.
    /// @return One n_occ × n_occ matrix per link, in input order.
    /// @throws std::invalid_argument when a k-point has fewer orbitals or
    ///         another basis size.
    [[nodiscard]] std::vector<linalg::CplxMatrix> overlaps(const std::vector<linalg::CplxMatrix>& orbitals,
                                                           int n_occ) const;

  private:
    std::vector<KpointLink> links_;
    std::vector<linalg::CplxMatrix> basis_; ///< One operator per link.
};

/// @brief Occupied columns of the Bloch orbitals at one k-point.
/// @param orbitals Columns by ascending energy.
/// @param n_occ Number of columns to keep.
/// @return Copy, n_basis × n_occ.
/// @throws std::invalid_argument when there are fewer columns.
linalg::CplxMatrix occupied_columns(const linalg::CplxMatrix& orbitals, int n_occ);

} // namespace ATV::cpu::gpw::internal
