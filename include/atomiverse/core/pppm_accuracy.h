/// @file core/pppm_accuracy.h
/// @brief Accuracy → (α, mesh) for ik PPPM, shared by both backends.
///
/// The request is a relative or absolute force accuracy with optional overrides of α, mesh and
/// order, for ik differentiation without staggered meshes, a 3-d periodic cell
/// and point charges. `two_charge_force` and `q2 = Σq² · qqrd2e` come from
/// `request.unit_system`. The default system is lj, where both factors are 1.
/// The mesh is chosen once, for the initial cell. A later cell change refreshes
/// the Green's function at those counts and does not choose them again.
///
/// Conventions:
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

namespace ATV::longrange
{

/// Largest order of the accuracy estimate (`acons` rows 1 … 7).
inline constexpr int kPppmAccuracyMaxOrder = 7;

/// @brief Interpretation of the requested RMS force error.
enum class PppmAccuracyKind
{
    relative, ///< Fraction of the two-charge reference force.
    absolute  ///< Force in the run's unit system.
};

/// @brief Accuracy target and initial state for periodic ik PPPM.
struct PppmAccuracyRequest
{
    /// Positive finite RMS force target. A relative target must be at most one.
    double accuracy = 0.0;
    /// Target units. Relative accuracy multiplies unit_system.two_charge_force().
    PppmAccuracyKind kind = PppmAccuracyKind::relative;
    /// Real-space Coulomb cutoff [run length], > 0.
    double cutoff = 0.0;
    /// Charge-assignment order (count), in [3, 7] (the solvers start at 3).
    int order = 6;
    /// Row-major cell H [run length], lattice vectors in columns (s = H⁻¹ r).
    double cell[9] = {};
    /// Number of atoms (count), > 0.
    long long natoms = 0;
    /// Σ q_i² over every atom [run charge squared].
    double qsqsum = 0.0;
    /// Fixed α [1/run length]. A nonpositive value requests automatic selection.
    double alpha = 0.0;
    /// Fixed mesh; all three > 0 fixes it, all zero derives it. Raised to 2·3·5
    /// sizes.
    int mesh[3] = {0, 0, 0};
    /// `units` row for `two_charge` and `qqrd2e`. Default lj.
    units::UnitSystem unit_system = units::UnitSystem::lj();
};

/// @brief The chosen α and mesh with the final error estimate.
struct PppmAccuracyResult
{
    double alpha = 0.0;      ///< Ewald splitting parameter α [1/run length].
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
/// @param h      Mesh spacing along the axis [run length] (or its lamda equivalent).
/// @param prd    Box extent along the axis [run length].
/// @param natoms Atom count (count); 0 returns 0.
/// @param q2     Σq² · qqrd2e, in the request's energy·length.
/// @param alpha  α [1/length].
/// @param order  Stencil order, in [1, 7].
/// @return RMS force error contribution in the request's force unit.
double pppm_estimate_ik_error(double h, double prd, long long natoms, double q2, double alpha, int order);

/// @brief Accuracy to parameters for ik PPPM: α, mesh and the final estimate.
/// @param request Initial cell, charges, units, target and any fixed parameters.
/// @return Selected split and mesh with RMS errors in the request units.
/// @throws std::invalid_argument on an invalid target, non-positive cutoff, natoms
///         or cell volume, an order outside [3, 7], a mesh that is neither
///         all-zero nor all-positive, or automatic selection without a
///         finite positive initial α (including Σq² = 0).
/// @throws std::runtime_error when the Newton iteration on α does not converge.
PppmAccuracyResult pppm_from_accuracy(const PppmAccuracyRequest& request);

} // namespace ATV::longrange
