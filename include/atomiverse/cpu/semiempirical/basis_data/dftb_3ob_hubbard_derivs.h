/// @file cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h
/// @brief Published 3ob-3-1 Hubbard derivatives \(U^{\mathrm d}=dU/dq\) [Ha]
///        (atomic units — NOT eV).
///
/// Used by default for 3ob ions, open shells, explicit temperatures and P/S frames.
/// For other calculations, pass `basis_data::k3obHubbardDerivsHa` to
/// `DFTB3::set_hubbard_derivatives`.
///
/// Provenance:
///   * Source artifact: DFTB.org **3ob-3-1** parameter-release README,
///     "List of all atomic Hubbard derivatives (atomic units)",
///     https://github.com/dftbparams/3ob (not a journal table number).
///   * Method paper (DFTB3): M. Gaus, Q. Cui, M. Elstner, *J. Chem. Theory
///     Comput.* **7**, 931–948 (2011), DOI 10.1021/ct100684s.
///   * Parameter-set paper (3OB): M. Gaus, A. Goez, M. Elstner, *J. Chem.
///     Theory Comput.* **9**, 338–354 (2013), DOI 10.1021/ct300849w.
///     These are distinct papers; the author lists must not be merged.
///   * Units: Hartree (atomic units).
///   * ζ = 4.00 (the γ^h X–H damping exponent) is the ThreeOb default
///     for all pairs containing H, including H–H. MioSketch uses undamped
///     interactions.
///   * No published mio-1-1 \(U^{\mathrm d}\) set exists; 3ob supersedes MIO
///     and ships its own derivatives.
///
/// The numbers are taken from the parameter release, not from a table of the paper.
#pragma once

#include <array>

namespace ATV
{
namespace cpu
{
namespace semiempirical
{
namespace basis_data
{

/// @brief 3ob-3-1 Hubbard derivatives \(U^{\mathrm d}\) [Ha] (atomic units —
///        NOT eV), index = atomic number \(Z\).
///
/// Only \(Z = 1, 6, 7, 8, 15, 16\) are nonzero (H −0.1857, C −0.1492, N −0.1535,
/// O −0.1575, P -0.14, S -0.11). All other entries are 0.0 = unset. For neutral closed
/// shells with only H/C/N/O and no temperature, pass the table to DFTB3::set_hubbard_derivatives.
inline constexpr std::array<double, 96> k3obHubbardDerivsHa = [] {
    std::array<double, 96> u{};
    u[1] = -0.1857;
    u[6] = -0.1492;
    u[7] = -0.1535;
    u[8] = -0.1575;
    u[15] = -0.14;
    u[16] = -0.11;
    return u;
}();

} // namespace basis_data
} // namespace semiempirical
} // namespace cpu
} // namespace ATV
