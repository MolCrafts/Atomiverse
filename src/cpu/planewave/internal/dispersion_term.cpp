/// @file cpu/planewave/internal/dispersion_term.cpp
/// @brief Validation, lattice images, species and host publication of a PW
///        dispersion term.

#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/rounded_units.h"

namespace ATV::cpu::pw::internal {

static_assert(sizeof(std::array<double, 3>) == 3 * sizeof(double),
              "DispersionTerm force rows are read as one flat array");

DispersionGeometry::DispersionGeometry(const Frame& frame,
                                       double pair_cutoff_bohr,
                                       double coordination_cutoff_bohr)
    : positions(frame.nlocal()) {
    const int count = frame.nlocal();
    const auto& box = frame.box;
    if (!(box.volume() > 0))
        throw std::invalid_argument("PW dispersion requires a periodic cell");
    if (!(pair_cutoff_bohr > 0) || !(coordination_cutoff_bohr >= 0))
        throw std::invalid_argument("PW dispersion: invalid image cutoff");
    for (int atom = 0; atom < count; ++atom) {
        auto frac = box.to_fractional({frame.span(kAtom_x)[atom],
                                       frame.span(kAtom_y)[atom],
                                       frame.span(kAtom_z)[atom]});
        for (int axis = 0; axis < 3; ++axis)
            frac[axis] -= std::floor(frac[axis]);
        positions[atom] = box.to_cartesian(frac) * units::kAngstromInBohr;
    }
    int bounds[3], images = 1;
    for (int axis = 0; axis < 3; ++axis) {
        const double inverse = units::kBohrInAngstrom / box.face_height(axis);
        const double bound = std::ceil(pair_cutoff_bohr * inverse);
        if (!(bound > 0 && (2 * bound + 1) * images < INT_MAX / 2))
            throw std::length_error("PW dispersion image bounds exceeded");
        bounds[axis] = int(bound);
        pair_extent[axis] = 2 * bounds[axis] + 1;
        coordination_extent[axis] =
            2 * int(std::ceil(coordination_cutoff_bohr * inverse)) + 1;
        images *= pair_extent[axis];
        capacity *= coordination_extent[axis];
    }
    shifts.reserve(images);
    for (int first = -bounds[0]; first <= bounds[0]; ++first)
        for (int second = -bounds[1]; second <= bounds[1]; ++second)
            for (int third = -bounds[2]; third <= bounds[2]; ++third)
                shifts.push_back(
                    box.to_cartesian(
                        {double(first), double(second), double(third)})
                    * units::kAngstromInBohr);
}

FrameSpecies::FrameSpecies(const Frame& frame) : species(frame.nlocal()) {
    const auto numbers = frame.span(kAtom_atomic_number);
    for (int atom = 0; atom < frame.nlocal(); ++atom) {
        const int z = int(numbers[atom]);
        int index = 0;
        while (index < int(elements.size()) && elements[index] != z)
            ++index;
        if (index == int(elements.size()))
            elements.push_back(z);
        species[atom] = index;
    }
}

void validate_dispersion(const ATV::pw::Dispersion& dispersion, xc::XCType xc) {
    if (std::holds_alternative<ATV::pw::D3>(dispersion)
        && xc != xc::XCType::PBE)
        throw std::invalid_argument(
            "PW D3 carries the PBE parameters only: construct the PW with "
            "XCType::PBE or without a dispersion term");
    if (const auto* ts = std::get_if<ATV::pw::TS>(&dispersion);
        ts
        && (xc != xc::XCType::PBE || !(ts->shell_tolerance_ha > 0)
            || !std::isfinite(ts->shell_tolerance_ha)))
        throw std::invalid_argument(
            "PW TS requires PBE and a positive finite shell threshold");
    const auto* d2 = std::get_if<ATV::pw::D2>(&dispersion);
    if (!d2)
        return;
    if (!std::isfinite(d2->scale) || d2->scale < 0)
        throw std::invalid_argument("PW D2: the scale s6 must be finite and "
                                    ">= 0 (pw::kD2PbeScale for PBE)");
    if (!std::isfinite(d2->cutoff_bohr) || d2->cutoff_bohr <= 0)
        throw std::invalid_argument("PW D2: the cutoff must be finite and > "
                                    "0 Bohr (pw::kD2DefaultCutoffBohr is the "
                                    "default)");
    for (const auto& [z, element] : d2->elements)
        if (z < 1 || z > dispersion::kD2MaxElement
            || !std::isfinite(element.c6_ry_bohr6) || element.c6_ry_bohr6 < 0
            || !std::isfinite(element.radius_bohr) || element.radius_bohr <= 0)
            throw std::invalid_argument(
                "PW D2: element " + std::to_string(z)
                + " needs Z in 1..86, C6 >= 0 Ry Bohr^6 and R0 > 0 Bohr");
}

void add_dispersion_energy(double energy_ha, PWResult& result) {
    result.energy_ha += energy_ha;
    result.energy = result.energy_ha / rounded_units::rydberg_to_hartree;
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
            (*stress)[lane] +=
                virial_ha[lane] * units::kHartreeInEv / volume_ang3;
}

} // namespace ATV::cpu::pw::internal
