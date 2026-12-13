#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/pw_forces.h"

#include <iomanip>
#include <iostream>
#include <type_traits>

using namespace ATV;

template <class Method>
int displaced_si() {
    cpu::Frame frame(2);
    Mat3 cell;
    for (int axis = 0; axis < 3; ++axis)
        cell(axis, axis) = 6;
    frame.box.set_cell(cell);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 14;
        frame.span(kAtom_x)[atom] = atom ? 3.8 : 2;
        frame.span(kAtom_y)[atom] = atom ? 3.2 : 2;
        frame.span(kAtom_z)[atom] = atom ? 3 : 2;
    }
    Method method{{std::make_shared<cpu::pw::UpfPseudopotential>(
                            "tests/data/pw/Si_lda_nc.upf")},
                       48, 1, cpu::xc::XCType::PBE};
    method.smearing = electronic::Smearing::fermi_dirac;
    method.degauss = 0.02;
    method.extra_bands = 2;
    if constexpr (std::is_same_v<Method, cpu::pw::PW>)
        method.fft_grid = {60, 60, 60};
    method.mix_beta = 0.2;
    method.tol = 1e-8;
    method.max_iter = 200;
    cpu::pw::internal::ForceBreakdown parts;
    const auto& result = parts.evaluate(method, frame);
    if (!result.converged || !(result.e_entropy < 0))
        return 1;
    const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                       units::Force::HartreePerBohr);
    std::cout << std::setprecision(16) << "{\"energy\":" << result.energy_ha
              << ",\"entropy_ry\":" << result.e_entropy << ",\"iterations\":"
              << result.iterations;
    const auto emit = [](const char* name, const auto& rows, double scale) {
        std::cout << ",\"" << name << "\":[";
        bool first = true;
        for (const auto& row : rows)
            for (double value : row) {
                std::cout << (first ? "" : ",") << value * scale;
                first = false;
            }
        std::cout << ']';
    };
    emit("forces", parts.forces_ev_angstrom, factor);
    emit("kb", parts.kb_ha_bohr, 1);
    emit("without_kb", parts.without_kb_ha_bohr, 1);
    emit("stress", std::array<std::array<double, 6>, 1>{parts.stress_ev_angstrom3}, 1);
    std::cout << "}\n";
    return 0;
}
