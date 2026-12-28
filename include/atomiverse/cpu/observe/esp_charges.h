/// @file cpu/observe/esp_charges.h
/// @brief ESP-fitted atomic charges: `MKCharges` (Merz-Singh-Kollman nested
///        vdW shells) and `ChelpgCharges` (CHELPG cubic grid).
///
/// Both classes sample the molecular electrostatic potential
///   V(r) = Σ_A Z_A/|r−R_A| − Σ_{μν} P_μν ⟨μ|1/|r−r′||ν⟩
/// on a deterministic grid and solve the Lagrange-constrained least squares
///   min Σ_k (V_k − Σ_A q_A/|r_k−R_A|)²   s.t.   Σ_A q_A = q_tot
/// (KKT linear system; SVD minimum-norm fallback when the system is
/// degenerate — buried / coincident atoms must not diverge).
///
/// For a spherical basis, `scf::internal::electronic_potential` transforms
/// the density to Cartesian form once per fit (Pcart = C P Cᵀ). It contracts
/// the Cartesian density with each primitive pair's Hermite coefficients,
/// then evaluates the electronic term in tiles of grid points. The equivalent
/// reference calculation contracts the density with `native::nuclear_block`
/// for a unit point charge at each grid point.
///
/// GRID CONVENTIONS (deterministic; Atomiverse's own, defined in Å):
///
/// - **MK** (Besler, Merz, Kollman, J. Comput. Chem. 11, 431 (1990),
///   DOI 10.1002/jcc.540110404): per atom A and shell scale s in
///   `shell_scales`, a golden-angle Fibonacci sphere of radius
///   r = s·r_Bondi(A) with N = ceil(density_per_ang2 · 4πr²) points:
///   for k = 0..N−1:  z = 1 − 2(k+0.5)/N,  φ = k·π(3−√5),
///   ρ = sqrt(1−z²),  p = R_A + r·(ρcosφ, ρsinφ, z).
///   A point is discarded when |p − R_B| < s·r_Bondi(B) for any B ≠ A.
///
/// - **CHELPG** (Breneman, Wiberg, J. Comput. Chem. 11, 361 (1990),
///   DOI 10.1002/jcc.540110311): cubic grid of spacing `spacing_ang` over
///   the atom bounding box padded by `band_ang` per axis (points at
///   corner + i·spacing while ≤ max + band + 1e-9 Å); a point p is kept
///   iff d_A ≥ r_Bondi(A) for EVERY atom (outside every vdW sphere) and
///   d_A ≤ r_Bondi(A) + band for SOME atom (within the band of at least
///   one).
///
/// Bondi vdW radii (Bondi 1964) are a static table in the implementation;
/// an unsupported element throws (no fallback). Note the fitted charges of
/// symmetry-equivalent atoms agree only to the grid-discretization level
/// (~1e-3 e at the default densities): neither deterministic point set is
/// exactly invariant under the molecular point group.
#pragma once

#include "atomiverse/core/quantity.h"
#include <array>
#include <optional>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/mean_field_method.h"

namespace ATV::cpu
{

/// @brief Merz-Singh-Kollman ESP charges on nested scaled-Bondi shells.
class MKCharges
{
  public:
    /// @brief Choose the nested shells.
    /// @param shell_scales vdW shell scale factors (> 0, dimensionless). The
    ///        default is the literature MK set.
    /// @param density_per_ang2 Target surface density of each shell [points/Å²] (> 0).
    /// @throws std::invalid_argument when a value is out of range.
    explicit MKCharges(std::vector<double> shell_scales = {1.4, 1.6, 1.8, 2.0}, double density_per_ang2 = 1.0);

    /// @return vdW shell scale factors.
    [[nodiscard]] const std::vector<double>& shell_scales() const { return shell_scales_; }
    /// @return Target surface density of each shell [points/Å²].
    [[nodiscard]] double density_per_ang2() const { return density_per_ang2_; }

    /// @brief Generate the MK sampling grid for a geometry.
    /// @param frame Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Grid points in Frame length units, in the documented deterministic order.
    /// @throws std::invalid_argument for an element without a Bondi radius.
    [[nodiscard]] std::vector<std::array<double, 3>> grid(const Frame& frame) const;

    /// @brief Fit ESP charges from a converged mean-field wavefunction.
    /// @param outputs A method's `result_handle()` (determinant + shells +
    ///        c2s), read after the method ran.
    /// @param frame   Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Per-atom fitted charges in Frame charge units, Frame atom order; the total
    ///         charge constraint Σq = Z_tot − N_el holds by construction.
    /// @throws std::invalid_argument on a null / not-ready handle or an
    ///         element without a Bondi radius.
    [[nodiscard]] std::vector<double> fit(const scf::MeanFieldOutputs& outputs, const Frame& frame) const;

    /// @brief Constrained LSQ fit from an externally supplied potential —
    ///        the shared kernel behind `fit()`, public so the fit path is
    ///        testable without a determinant.
    /// @param V     Potential samples in the declared unit (default: Frame potential), one per grid point.
    /// @param grid_ang Grid points in the declared unit (default: Frame length).
    /// @param frame Geometry — supplies the charge sites R_A.
    /// @param q_tot Total-charge constraint in Frame charge units.
    /// @param potential_unit Override Frame potential units (Hartree/e if unannotated).
    /// @param grid_unit Override Frame length units (Å if unannotated).
    /// @return Per-atom fitted charges in Frame charge units, Frame atom order.
    /// @throws std::invalid_argument when V and grid sizes differ.
    [[nodiscard]] std::vector<double> fit_potential(const std::vector<double>& V,
                                                    const std::vector<std::array<double, 3>>& grid_ang,
                                                    const Frame& frame, double q_tot,
                                                    std::optional<units::Unit> potential_unit = {},
                                                    std::optional<units::Unit> grid_unit = {}) const;

  private:
    std::vector<double> shell_scales_;
    double density_per_ang2_;
};

/// @brief CHELPG ESP charges on a cubic grid over the padded bounding box.
class ChelpgCharges
{
  public:
    /// @brief Choose the cubic grid. The defaults are those of Breneman and Wiberg.
    /// @param spacing_ang Grid spacing [Å] (> 0).
    /// @param band_ang Width of the band beyond the vdW surface and padding of the
    ///        bounding box [Å] (≥ 0).
    /// @throws std::invalid_argument when a value is out of range.
    explicit ChelpgCharges(double spacing_ang = 0.3, double band_ang = 2.8);

    /// @return Grid spacing [Å].
    [[nodiscard]] double spacing_ang() const { return spacing_ang_; }
    /// @return Width of the band beyond the vdW surface [Å].
    [[nodiscard]] double band_ang() const { return band_ang_; }

    /// @brief Generate the CHELPG sampling grid for a geometry.
    /// @param frame Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Grid points in Frame length units, in the documented deterministic order.
    /// @throws std::invalid_argument for an element without a Bondi radius.
    /// @throws std::invalid_argument for an empty geometry.
    [[nodiscard]] std::vector<std::array<double, 3>> grid(const Frame& frame) const;

    /// @brief Fit ESP charges from a converged mean-field wavefunction.
    /// @param outputs A method's `result_handle()`.
    /// @param frame   Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Per-atom fitted charges in Frame charge units, Frame atom order; Σq equals the
    ///         molecular net charge by construction.
    /// @throws std::invalid_argument on a null / not-ready handle or an
    ///         element without a Bondi radius.
    [[nodiscard]] std::vector<double> fit(const scf::MeanFieldOutputs& outputs, const Frame& frame) const;

    /// @brief Constrained LSQ fit from an externally supplied potential
    ///        (same kernel and contract as `MKCharges::fit_potential`).
    /// @param V     Potential samples in the declared unit (default: Frame potential), one per grid point.
    /// @param grid_ang Grid points in the declared unit (default: Frame length).
    /// @param frame Geometry — supplies the charge sites R_A.
    /// @param q_tot Total-charge constraint in Frame charge units.
    /// @param potential_unit Override Frame potential units (Hartree/e if unannotated).
    /// @param grid_unit Override Frame length units (Å if unannotated).
    /// @return Per-atom fitted charges in Frame charge units, Frame atom order.
    /// @throws std::invalid_argument when V and grid sizes differ.
    [[nodiscard]] std::vector<double> fit_potential(const std::vector<double>& V,
                                                    const std::vector<std::array<double, 3>>& grid_ang,
                                                    const Frame& frame, double q_tot,
                                                    std::optional<units::Unit> potential_unit = {},
                                                    std::optional<units::Unit> grid_unit = {}) const;

  private:
    double spacing_ang_;
    double band_ang_;
};

} // namespace ATV::cpu
