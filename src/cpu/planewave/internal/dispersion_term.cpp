/// @file cpu/planewave/internal/dispersion_term.cpp
/// @brief Validation and host publication of a PW dispersion term.

#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

#include <stdexcept>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/qe_units.h"

namespace ATV::cpu::pw::internal {

static_assert(sizeof(std::array<double, 3>) == 3 * sizeof(double),
              "DispersionTerm force rows are read as one flat array");

void validate_dispersion(const ATV::pw::Dispersion& dispersion,
                         xc::XCType xc) {
    if (std::holds_alternative<ATV::pw::D3>(dispersion)
        && xc != xc::XCType::PBE)
        throw std::invalid_argument(
            "PW D3 carries the PBE parameters only: construct the PW with "
            "XCType::PBE or without a dispersion term");
}

void add_dispersion_energy(double energy_ha, PWResult& result) {
    result.energy_ha += energy_ha;
    result.energy = result.energy_ha / qe_units::rydberg_to_hartree;
}

void add_dispersion_derivatives(double volume_ang3,
                                const double* forces_ha_bohr,
                                const double* virial_ha,
                                std::vector<std::array<double, 3>>* forces,
                                std::array<double, 6>* stress) {
    if (forces)
        for (std::size_t atom = 0; atom < forces->size(); ++atom)
            for (int axis = 0; axis < 3; ++axis)
                (*forces)[atom][axis] +=
                    forces_ha_bohr[3 * atom + axis]
                    * units::kHartreePerBohrInEvPerAngstrom;
    if (stress)
        for (int lane = 0; lane < 6; ++lane)
            (*stress)[lane] += virial_ha[lane] * units::kHartreeInEv / volume_ang3;
}

} // namespace ATV::cpu::pw::internal
