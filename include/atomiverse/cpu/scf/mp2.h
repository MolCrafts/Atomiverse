/// @file cpu/scf/mp2.h
/// @brief Canonical MP2 correlation energy and unrelaxed densities.
///
/// User path: `MP2{rhf}.calc_energy(frame)` (closed-shell RMP2 / RI-MP2),
/// `MP2{uhf}.calc_energy(frame)` (UMP2 / RI-UMP2),
/// `MP2{ghf}.calc_energy(frame)` (GMP2), or `MP2{rohf}.calc_energy(frame)` (ROMP2). Scales live
/// on `MP2`, not on the mean-field method. This header exposes the
/// result types; the AO→MO transform kernels are private workspace
/// declared in `internal/ao2mo.h`.
#pragma once
#include <optional>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{

/// @brief Canonical or density-fitted MP2 energy (RMP2 / UMP2 / ROMP2 / GMP2 / RI-MP2 / SCS).
///
/// GMP2 reports only the full correlation and total. Its spin components
/// remain zero because real generalized spinors have no fixed spin labels.
/// For collinear references the spin-component channels `e_corr_os` / `e_corr_ss` are the **unscaled**
/// opposite-spin and same-spin pieces of the doubles sum. The reported `e_corr`
/// applies optional Grimme scales from `MP2::set_spin_scaling`:
///
/// \f[
///   E_{\mathrm{corr}} = c_{\mathrm{OS}}\,E_{\mathrm{OS}}
///                     + c_{\mathrm{SS}}\,E_{\mathrm{SS}} + E_1.
/// \f]
///
/// Defaults \(c_{\mathrm{OS}}=c_{\mathrm{SS}}=1\) recover plain MP2.
/// SCS-MP2 (Grimme, J. Chem. Phys. 118, 9095 (2003)): \(c_{\mathrm{OS}}=1.2\),
/// \(c_{\mathrm{SS}}=1/3\). SOS-MP2: \(c_{\mathrm{OS}}=1.3\), \(c_{\mathrm{SS}}=0\).
struct MP2Result
{
    double e_corr{}; ///< Scaled MP2 correlation energy [Hartree].
    double e_tot{};  ///< Total energy = scf.energy + e_corr [Hartree].
    /// @brief true when the correlation energy used density-fitted (ia|jb).
    bool ri = false;
    /// @brief Number of lowest occupied spatial MOs frozen in the sum
    ///        (0 = full valence+core correlation).
    int frozen = 0;
    /// @brief Unscaled opposite-spin correlation [Hartree].
    double e_corr_os = 0.0;
    /// @brief Unscaled same-spin correlation [Hartree].
    double e_corr_ss = 0.0;
    /// @brief Unscaled singles energy [Hartree], zero outside semicanonical ROMP2.
    double e_corr_singles = 0.0;
};

/// @brief Snapshot of canonical MP2 energies and dimensionless AO energy densities.
///
/// One spin-summed block for RHF. UHF gives (α, β) and (αα, αβ, ββ).
/// Pair indices follow (pq|rs), with βα obtained by interchanging pairs.
/// The unrelaxed pair density reproduces the energy but omits the quadratic
/// doubles cumulant and does not obey the full fixed-particle-number trace.
struct MP2DensityResult
{
    MP2Result energy;                                        ///< Reference plus correlation [Hartree].
    std::vector<xt::xtensor<double, 2>> rdm1;                ///< Row-major [p,q] blocks.
    std::optional<std::vector<xt::xtensor<double, 4>>> rdm2; ///< Row-major [p,q,r,s] blocks for order 2.
};

// The AO→MO integral transforms are private post-HF workspace — declared in
// internal/ao2mo.h, not on this public path.
//
// Pack-based entry is private implementation — declared in
// internal/mp2_pack.h if needed by unit tests.

} // namespace ATV::cpu::scf
