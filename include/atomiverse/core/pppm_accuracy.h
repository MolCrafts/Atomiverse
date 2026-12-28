/// @file core/pppm_accuracy.h
/// @brief Accuracy → (α, mesh) for ik PPPM, shared by both backends.
///
/// The request is a relative accuracy with optional overrides of α, mesh and
/// order, for ik differentiation without staggered meshes, a 3-d periodic cell
/// and point charges. `two_charge_force` and `q2 = Σq² · qqrd2e` come from
/// `request.unit_system`. The default system is lj, where both factors are 1.
/// The mesh this returns is `PPPM::init`. A later cell change refreshes the
/// Green's function at those counts (`PPPM::setup`) and does not re-run
/// `set_grid_global`.
///
/// Deviations, each deliberate:
///  * The Atomiverse stencil wraps one period, so a mesh axis is never below
///    order + 1; a smaller mesh is raised to the smallest 2·3·5 size ≥ order +
///    1 (the rule `KSpacePPPM` applies to a spacing-derived mesh) before α is
///    adjusted.
///  * The final estimate has no tabulation term: erfc is evaluated
///    analytically.
///  * The triclinic mesh scaling applies only when a tilt is nonzero.
///  * The order is not reduced when a stencil reaches beyond the nearest
///    neighbor processor; that depends on the domain decomposition and is not
///    modelled — the order is the requested one.
#pragma once

#include "atomiverse/core/unit_system.h"

namespace ATV::longrange {

/// Largest order of the accuracy estimate (`acons` rows 1 … 7).
inline constexpr int kPppmAccuracyMaxOrder = 7;

/// @brief One `kspace_style pppm <accuracy>` setup.
struct PppmAccuracyRequest {
    /// Relative RMS force accuracy (dimensionless, in (0, 1]). The absolute
    /// target is this times `unit_system.two_charge_force()`.
    double accuracy = 0.0;
    /// Real-space Coulomb cutoff [Å], > 0.
    double cutoff = 0.0;
    /// Charge-assignment order (count), in [3, 7] (the solvers start at 3).
    int order = 6;
    /// Row-major cell H [Å], lattice vectors in columns (s = H⁻¹ r).
    double cell[9] = {};
    /// Number of atoms (count), > 0.
    long long natoms = 0;
    /// Σ q_i² over every atom [e²].
    double qsqsum = 0.0;
    /// Fixed α [1/Å] (`kspace_modify gewald`); ≤ 0 derives it.
    double alpha = 0.0;
    /// Fixed mesh (`kspace_modify mesh`); all three > 0 fixes it, all zero
    /// derives it. Raised to 2·3·5 sizes.
    int mesh[3] = {0, 0, 0};
    /// `units` row for `two_charge` and `qqrd2e`. Default lj.
    units::UnitSystem unit_system = units::UnitSystem::lj();
};

/// @brief The chosen α and mesh with the final error estimate.
struct PppmAccuracyResult {
    double alpha = 0.0;      ///< G vector α [1/Å] (`g_ewald`).
    int mesh[3] = {0, 0, 0}; ///< Grid points per axis (`n{x,y,z}_pppm`).
    int order = 0;           ///< Stencil order (count).
    /// Estimated absolute RMS force accuracy in the request's force unit
    /// (`final_accuracy`). lj: the force unit is ε/σ, and this equals the
    /// relative accuracy times 1.
    double accuracy_absolute = 0.0;
    /// `accuracy_absolute / two_charge_force` (dimensionless).
    double accuracy_relative = 0.0;
    double df_real = 0.0;   ///< Real-space RMS force error [request force].
    double df_kspace = 0.0; ///< k-space RMS force error [request force].
};

/// @brief ik RMS force error of one axis.
/// @param h      Mesh spacing along the axis [Å] (or its lamda equivalent).
/// @param prd    Box extent along the axis [Å].
/// @param natoms Atom count (count); 0 returns 0.
/// @param q2     Σq² · qqrd2e, in the request's energy·length.
/// @param alpha  α [1/length].
/// @param order  Stencil order, in [1, 7].
/// @return RMS force error contribution in the request's force unit.
double pppm_estimate_ik_error(double h, double prd, long long natoms, double q2,
                              double alpha, int order);

/// @brief Accuracy to parameters for ik PPPM: α, mesh and the final estimate.
/// @throws std::invalid_argument on a non-positive accuracy, cutoff, natoms
///         or cell volume, an order outside [3, 7], a mesh that is neither
///         all-zero nor all-positive, or Σq² = 0 without a fixed α.
/// @throws std::runtime_error when the Newton iteration on α does not converge.
PppmAccuracyResult pppm_from_accuracy(const PppmAccuracyRequest& request);

} // namespace ATV::longrange
