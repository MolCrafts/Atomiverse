/// @file cpu/planewave/internal/dispersion_term.h
/// @brief One evaluated dispersion term and its host publication into a PW
///        result, shared by both backends and by every dispersion model.
#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace ATV::cpu::pw::internal {

/// @brief Energy, forces and virial of one dispersion evaluation, in atomic
///        units. Geometry only: it never depends on the density.
struct DispersionTerm {
    double energy_ha = 0; ///< Energy [Ha].
    /// @brief Forces −∂E/∂R_A [Ha/Bohr], one row per local atom.
    std::vector<std::array<double, 3>> forces_ha_bohr;
    /// @brief Virial W = −∂E/∂ε [Ha] in Voigt order (xx, yy, zz, xy, xz, yz);
    ///        the stress is W/Ω.
    std::array<double, 6> virial_ha{};
};

/// @brief Reject a dispersion model the functional has no parameters for.
/// @param dispersion The method's dispersion term.
/// @param xc The method's exchange–correlation functional.
/// @throws std::invalid_argument when D3 is combined with a functional
///         other than `XCType::PBE` (only the PBE parameters are tabulated).
void validate_dispersion(const ATV::pw::Dispersion& dispersion,
                         xc::XCType xc);

/// @brief Add a dispersion energy to an SCF result.
/// @param energy_ha Dispersion energy [Ha].
/// @param result Result whose `energy_ha` and `energy` [Ry] both change.
void add_dispersion_energy(double energy_ha, PWResult& result);

/// @brief Add dispersion forces and stress to host derivative buffers.
/// @param volume_ang3 Cell volume [Å³].
/// @param forces_ha_bohr Row-major forces [Ha/Bohr], three per atom (a
///        `DispersionTerm` passes `forces_ha_bohr.data()->data()`), or null
///        when `forces` is null.
/// @param virial_ha Voigt virial [Ha], or null when `stress` is null.
/// @param forces Forces [eV/Å] to add to (one row per atom), or null.
/// @param stress Voigt stress [eV/Å³] to add to, or null.
void add_dispersion_derivatives(double volume_ang3,
                                const double* forces_ha_bohr,
                                const double* virial_ha,
                                std::vector<std::array<double, 3>>* forces,
                                std::array<double, 6>* stress);

} // namespace ATV::cpu::pw::internal
