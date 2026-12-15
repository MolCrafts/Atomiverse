#pragma once
/// Displaced Si₂ with nonzero NC-UPF Kleinman–Bylander forces (input.in).
/// Prints one JSON record in the units of the QE pin (qe.json): free energy
/// [Ha, including −TS], forces [Ha/Bohr], stress [eV/Å³, compression
/// positive, xx yy zz xy xz yz]. Public API only; compare with
/// `tools/qe_oracle/pin_nc_upf_kb_force.py check`.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <cstdio>
#include <iomanip>
#include <iostream>

using namespace ATV;

template <class Method>
Method displaced_si_method() {
    Method method{{std::make_shared<cpu::pw::UpfPseudopotential>(
                      "tests/data/pw/Si_lda_nc.upf")},
                  48,
                  1,
                  cpu::xc::XCType::PBE};
    method.smearing = electronic::Smearing::fermi_dirac;
    method.degauss = 0.02;
    method.extra_bands = 2;
    method.fft_grid = {60, 60, 60}; // the deck's nr1/nr2/nr3
    method.mix_beta = 0.2;
    method.tol = 1e-8;
    method.max_iter = 200;
    return method;
}

inline cpu::Frame displaced_si_frame() {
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
    return frame;
}

template <class Method>
int displaced_si() {
    auto method = displaced_si_method<Method>();
    cpu::Frame frame = displaced_si_frame();
    const auto& result = method.forces(frame);
    if (!result.converged) {
        std::fprintf(stderr,
                     "displaced Si2: SCF did not converge in %d "
                     "iterations\n",
                     result.iterations);
        return 1;
    }
    if (!(result.e_entropy < 0)) {
        std::fprintf(stderr,
                     "displaced Si2: expected a nonzero smearing "
                     "entropy, got -TS = %g Ry\n",
                     result.e_entropy);
        return 1;
    }
    const double energy = result.energy_ha;
    const double entropy = result.e_entropy;
    const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                       units::Force::HartreePerBohr);
    std::array<double, 6> forces{};
    for (int atom = 0; atom < 2; ++atom) {
        forces[3 * atom] = frame.span(kAtom_fx)[atom] * factor;
        forces[3 * atom + 1] = frame.span(kAtom_fy)[atom] * factor;
        forces[3 * atom + 2] = frame.span(kAtom_fz)[atom] * factor;
    }
    cpu::Frame stressed = displaced_si_frame();
    const auto stress = method.stress(stressed);
    std::cout << std::setprecision(16) << "{\"energy\":" << energy
              << ",\"entropy_ry\":" << entropy;
    const auto emit = [](const char* name, const std::array<double, 6>& v) {
        std::cout << ",\"" << name << "\":[";
        for (std::size_t i = 0; i < v.size(); ++i)
            std::cout << (i ? "," : "") << v[i];
        std::cout << ']';
    };
    emit("forces", forces);
    emit("stress", stress);
    std::cout << "}\n";
    return 0;
}
