/// @file cpu/semiempirical/internal/nddo_system.h
/// @brief **PRIVATE WORKSPACE** for `NDDOSolver` — AO indexing + valence
///        charges. Not a parallel "System" beside Frame. Users never
///        construct this; Frame is the only I/O currency.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/nddo_parameters.h"

namespace ATV::cpu::semiempirical
{

constexpr bool is_mndo_or_pm3(ATV::semiempirical::SemiEmpiricalMethod method)
{
    using Method = ATV::semiempirical::SemiEmpiricalMethod;
    return method == Method::MNDO || method == Method::PM3;
}

constexpr bool is_ionic_mndo_or_pm3(ATV::semiempirical::SemiEmpiricalMethod method, int charge)
{
    return charge != 0 && is_mndo_or_pm3(method);
}

namespace internal
{
/// Complete molecular neighbors in the lower triangle of packed atom order.
std::vector<int> nddo_partners(const cpu::Frame& frame);
} // namespace internal

struct NDDOAtom
{
    int atomic_number = 0;
    int first_ao = 0; ///< 0-based first orbital of the atom
    int last_ao = -1; ///< 0-based last orbital of the atom
    int n_orbitals = 0;
    double core_charge = 0.0; ///< valence electron/core charge.
    /// Non-owning pointer into the static method parameter table.
    const ATV::semiempirical::AM1Parameter* params = nullptr;
};

struct NDDOSystem
{
    std::vector<NDDOAtom> atoms;
    std::vector<int> partners; ///< Lower molecular neighbor rows in packed atom order.
    int n_orbitals = 0;
    int n_electrons = 0;
    int n_alpha = 0;
    int n_beta = 0;
    int charge = 0;
    ATV::semiempirical::SemiEmpiricalMethod method = ATV::semiempirical::SemiEmpiricalMethod::AM1;

    /// @brief Empty system (fields filled by the caller).
    NDDOSystem() = default;

    /// @brief Build an NDDO AO-indexing snapshot from a Frame.
    ///
    /// Defaults to AM1 when `method` is omitted. Throws if the method table
    /// lacks a parameter row for any atom, or if charge/multiplicity is
    /// inconsistent with the valence electron count.
    ///
    /// @param frame         CPU Frame (atomic_number column = Z).
    /// @param charge        Molecular charge.
    /// @param multiplicity  Spin multiplicity M = 2S + 1 (>= 1).
    /// @param method        NDDO parameter table.
    /// @param sto6g Use STO-6G conventions for AM1, MNDO or PM3 on H, C, N and O.
    NDDOSystem(const cpu::Frame& frame, int charge, int multiplicity,
               ATV::semiempirical::SemiEmpiricalMethod method = ATV::semiempirical::SemiEmpiricalMethod::AM1,
               bool sto6g = false);
};

/// @brief Packed lower-triangle index for 0-based AO indices.
/// Inline: every Fock, density and force contraction indexes through it.
inline std::size_t packed_index(int i, int j) noexcept
{
    const auto hi = static_cast<std::size_t>(i < j ? j : i);
    const auto lo = static_cast<std::size_t>(i < j ? i : j);
    return hi * (hi + 1) / 2 + lo;
}

/// @brief Net Mulliken charges from the diagonal of the density.
/// @param system Atom and orbital ranges.
/// @param packed_density Total lower-triangle density [e].
/// @param charges Output charge per atom [e].
void atomic_charges_from_packed_density(const NDDOSystem& system, const std::vector<double>& packed_density,
                                        std::span<double> charges);

/// @brief Initial diagonal density guess for AM1 RHF.
std::vector<double> initial_diagonal_density_guess(const NDDOSystem& system);

} // namespace ATV::cpu::semiempirical
