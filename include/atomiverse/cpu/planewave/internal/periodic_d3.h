#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace ATV::cpu::pw::internal {
using ATV::pw::D3Damping;

inline void validate_d3(D3Damping damping, xc::XCType functional) {
    if (damping != D3Damping::none && functional != xc::XCType::PBE)
        throw std::invalid_argument("PW D3 requires PBE");
}

inline void add_d3_energy(double correction_ha, auto& result) {
    result.energy_ha += correction_ha;
    result.energy = result.energy_ha / qe_units::rydberg_to_hartree;
}

// CPU forces are rows of three doubles. CUDA retrieves a packed prefix
// containing only the requested observables, so access each row lazily.
inline void add_d3_derivatives(const Frame& frame,
                               std::vector<std::array<double, 3>>* forces,
                               std::array<double, 6>* stress,
                               const double* virial_ha, auto force_row) {
    if (forces) {
        const double scale = units::convert(
            1., units::Force::HartreePerBohr, units::Force::eVPerAngstrom);
        for (int atom = 0; atom < frame.nlocal(); ++atom) {
            const auto row = force_row(atom);
            for (int axis = 0; axis < 3; ++axis)
                (*forces)[atom][axis] += row[axis] * scale;
        }
    }
    if (stress)
        for (int lane = 0; lane < 6; ++lane)
            (*stress)[lane] +=
                virial_ha[lane] * units::kHartreeInEv / frame.box.volume();
}

struct D3Geometry {
    explicit D3Geometry(const Frame& frame);
    std::vector<Vec3> positions, shifts;
    std::array<int, 3> pair_extent, coordination_extent;
    int capacity = 1;
};

struct PeriodicD3 {
    PeriodicD3(const Frame& frame, D3Damping damping, bool three_body);
    double energy_ha = 0;
    std::vector<std::array<double, 3>> forces_ha_bohr;
    std::array<double, 6> virial_ha{};
};
} // namespace ATV::cpu::pw::internal
