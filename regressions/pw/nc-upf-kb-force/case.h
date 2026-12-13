#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/pw_forces.h"

#include <iomanip>
#include <iostream>

using namespace ATV;

template <class Method, class Breakdown>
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
    method.mix_beta = 0.2;
    method.tol = 1e-8;
    method.max_iter = 200;
    Breakdown parts;
    std::vector<std::array<double, 3>> forces;
    std::array<double, 6> stress;
    parts.evaluate(method, frame, forces, stress);
    const auto& result = method.last_result();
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
    emit("forces", forces, factor);
    emit("kb", parts.kb_ha_bohr, 1);
    emit("without_kb", parts.without_kb_ha_bohr, 1);
    emit("stress", std::array<std::array<double, 6>, 1>{stress}, 1);
    std::cout << "}\n";
    return 0;
}
