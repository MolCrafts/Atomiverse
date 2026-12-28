/// @file cpu/electronic/berry_phase.h
/// @brief Berry-phase polarization from link matrices alone.
///
/// What King-Smith & Vanderbilt, Phys. Rev. B 47, 1651 (1993) and Resta, Rev.
/// Mod. Phys. 66, 899 (1994) need beyond the overlaps between neighbouring
/// k-points: the strings, the phase of a closed string, the average over
/// strings and the polarization quantum. The plane-wave and the Gaussian-basis
/// method differ only in how they compute the overlaps.
#pragma once

#include <array>
#include <complex>
#include <span>
#include <vector>

#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::electronic {

/// @brief Fractional k-points of all strings along one reciprocal direction.
///
/// `k_perp`² blocks of `k_string` consecutive points. Within a string the
/// `dir` component is j/`k_string`; transverse components are i/`k_perp`.
/// @param dir Reciprocal direction, 0 to 2.
/// @param k_perp Transverse mesh (≥ 1).
/// @param k_string Points per string (≥ 2).
/// @return Fractional k-points in [0, 1).
/// @throws std::invalid_argument for an argument out of range.
std::vector<std::array<double, 3>> string_kpoints(int dir, int k_perp,
                                                  int k_string);

/// @brief Determinant by LU decomposition with partial pivoting.
/// @param matrix Square matrix.
/// @return Determinant. 0 for a singular matrix.
/// @throws std::invalid_argument when the matrix is not square.
std::complex<double> determinant(linalg::CplxMatrix matrix);

/// @brief \(\operatorname{Im}\ln\prod_j d_j\) of a closed string.
///
/// Each determinant is divided by its modulus, so only phases enter.
/// @param dets Link determinants of one string.
/// @return Berry phase [rad] in \((-\pi,\pi]\).
/// @throws std::invalid_argument for an empty string or a modulus ≤ 1e-12
///         (metallic occupation or broken string).
double phase_from_link_dets(std::span<const std::complex<double>> dets);

/// @brief Average phase of equally weighted strings.
///
/// Every phase is moved to the branch nearest the circular mean first, so the
/// result does not depend on which string comes first or on phases that
/// straddle ±π.
/// @param phases String phases [rad].
/// @return Mean phase [rad].
/// @throws std::invalid_argument for no phases.
double average_string_phase(std::span<const double> phases);

/// @brief Period of the formal polarization along a lattice vector.
///
/// Moving an ion of valence Z by a lattice vector changes the polarization by
/// Z e. With doubly occupied bands and even valences only every change is
/// even, so the period is 2 e. Otherwise it is 1 e.
/// @param valences Ionic valence charges [e].
/// @param closed_shell Whether every band holds two electrons.
/// @return 1 or 2 [e].
double polarization_quantum(std::span<const double> valences,
                            bool closed_shell);

/// @brief Wrap a value into \((-q/2, q/2]\).
/// @param p Value.
/// @param quantum Period q (same unit, > 0).
/// @return Wrapped value.
/// @throws std::invalid_argument for a period that is not positive.
double wrap_centered(double p, double quantum);

} // namespace ATV::cpu::electronic
