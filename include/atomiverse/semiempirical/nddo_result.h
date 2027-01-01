/// @file semiempirical/nddo_result.h
/// @brief Backend-independent NDDO method identity and physical results.
#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/electronic/energy_result.h"

namespace ATV::semiempirical
{

/// @brief NDDO parameter family; the fitted Hamiltonian identity.
enum class SemiEmpiricalMethod
{
    AM1,
    RM1,
    MNDO,
    PM3
};

/// @brief Physical results of an NDDO method; no execution workspace.
struct NDDOResult : ATV::electronic::EnergyResult
{
    SemiEmpiricalMethod method = SemiEmpiricalMethod::AM1;
    /// @brief `energy_ha` in eV.
    double total_energy_ev = 0.0;
    double heat_of_formation_kcal_mol = 0.0;
    std::vector<double> mulliken_charges;
    /// @brief Nuclear Cartesian forces [eV/Å], layout (fx0,fy0,fz0, fx1, …).
    /// Empty unless the method's force evaluation succeeds.
    std::vector<double> forces_ev_a;
    std::string reference;
    /// @brief Cartesian dipole [D] about the unwrapped input origin.
    /// Origin dependent for ions. Absent if unavailable, including after failure.
    std::optional<std::array<double, 3>> dipole_debye;

    /// @brief Magnitude of the total molecular dipole.
    /// @return Norm [D], or no value when the vector is absent.
    [[nodiscard]] std::optional<double> dipole_norm_debye() const
    {
        if (!dipole_debye)
            return std::nullopt;
        const auto& [x, y, z] = *dipole_debye;
        return std::hypot(x, y, z);
    }
};

} // namespace ATV::semiempirical
