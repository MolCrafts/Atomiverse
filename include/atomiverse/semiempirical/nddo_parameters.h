/// @file semiempirical/nddo_parameters.h
/// @brief Method-qualified access to the unique NDDO parameter data.
#pragma once
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/nddo_result.h"
#include <algorithm>

namespace ATV::semiempirical
{
namespace internal
{
constexpr bool uses_pddg(SemiEmpiricalMethod method) { return method == SemiEmpiricalMethod::PDDGPM3; }

// Forces respond linearly to projector errors even when the energy is stationary.
constexpr double nddo_density_tolerance(double requested, bool unrestricted)
{
    return unrestricted ? std::min(requested, 1e-13) : requested;
}

// Nalpha + Nbeta = electrons, Nalpha - Nbeta = multiplicity - 1.
// Keep the solvers' existing exception types for invalid Frame inputs.
template <typename Error>
int nddo_alpha_count(long long electrons, int unpaired, int orbitals, const char* too_few, const char* parity,
                     const char* capacity)
{
    if (electrons <= 0 || unpaired > electrons)
        throw Error(too_few);
    if ((electrons - unpaired) % 2 != 0)
        throw Error(parity);
    const auto alpha = (electrons + unpaired) / 2;
    if (alpha > orbitals)
        throw Error(capacity);
    return static_cast<int>(alpha);
}
} // namespace internal

/// Explicit method lookup; unknown methods and unsupported elements return null.
const AM1Parameter* nddo_parameter(SemiEmpiricalMethod method, int z) noexcept;
bool nddo_has_parameter(SemiEmpiricalMethod method, int z) noexcept;
/// Experimental atomic heat [kcal/mol]; requires a supported method/element row.
double nddo_atomic_heat_kcal_mol(SemiEmpiricalMethod method, int z);
/// Method label, or "unknown" for an invalid identity.
const char* nddo_method_name(SemiEmpiricalMethod method) noexcept;
} // namespace ATV::semiempirical
