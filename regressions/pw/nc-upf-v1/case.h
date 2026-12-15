#pragma once
/// Skew-cell displaced Si₂ with a non-diagonal positional UPF v1 operator
/// (gamma.in, k222.in). Prints one JSON record in the units of the QE pins
/// (qe.json): free energy [Ha, including −TS], forces [Ha/Bohr], stress
/// [eV/Å³, compression positive, xx yy zz xy xz yz]. Public API only; run
/// from the repository root and compare with
/// `tools/qe_oracle/pin_nc_upf_v1.py check`.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <array>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>

using namespace ATV;

/// @brief The deck's PW method on one archived UPF v1 variant.
/// @param variant `coupled` or `diagonal` (Si-v1-<variant>.upf).
/// @param k_mesh Monkhorst–Pack points per axis (1 = Γ, 2 = 2³).
/// @return Method with the deck's cutoff, smearing, bands and thresholds.
template <class Method>
Method skew_si_method(const std::string& variant, int k_mesh) {
    Method method{{std::make_shared<cpu::pw::UpfPseudopotential>(
                      "regressions/pw/nc-upf-v1/Si-v1-" + variant + ".upf")},
                  48,
                  k_mesh,
                  cpu::xc::XCType::PBE};
    method.smearing = electronic::Smearing::fermi_dirac;
    method.degauss = 0.02;
    method.extra_bands = 2;
    method.fft_grid = {42, 42, 42}; // the deck's nr1/nr2/nr3
    method.mix_beta = 0.2;
    method.tol = 1e-11;
    method.max_iter = 200;
    return method;
}

/// @brief The decks' skew cell and displaced positions (Å).
inline cpu::Frame skew_si_frame() {
    cpu::Frame frame(2);
    Mat3 cell{};
    cell(0, 0) = 4.65;
    cell(0, 1) = .37;
    cell(1, 1) = 4.68;
    cell(0, 2) = -.32;
    cell(1, 2) = .41;
    cell(2, 2) = 4.70;
    frame.box.set_cell(cell);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 14;
        frame.span(kAtom_x)[atom] = atom ? 2.8 : 1;
        frame.span(kAtom_y)[atom] = atom ? 2.2 : 1;
        frame.span(kAtom_z)[atom] = atom ? 2.0 : 1;
    }
    return frame;
}

/// @brief Run one pinned case and print its JSON record.
/// @param argc Argument count of main.
/// @param argv `<coupled|diagonal> <1|2>`.
/// @return 0 on success, 1 if SCF fails to converge, 2 on bad arguments.
template <class Method>
int skew_si(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <coupled|diagonal> <1|2>\n", argv[0]);
        return 2;
    }
    const std::string variant = argv[1];
    const int k_mesh = std::stoi(argv[2]);
    if ((variant != "coupled" && variant != "diagonal")
        || (k_mesh != 1 && k_mesh != 2)) {
        std::fprintf(stderr, "usage: %s <coupled|diagonal> <1|2>\n", argv[0]);
        return 2;
    }
    auto method = skew_si_method<Method>(variant, k_mesh);
    cpu::Frame frame = skew_si_frame();
    const auto& result = method.forces(frame);
    if (!result.converged) {
        std::fprintf(stderr,
                     "skew Si2: SCF did not converge in %d iterations\n",
                     result.iterations);
        return 1;
    }
    const double energy = result.energy_ha;
    const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                       units::Force::HartreePerBohr);
    std::array<double, 6> forces{};
    for (int atom = 0; atom < 2; ++atom) {
        forces[3 * atom] = frame.span(kAtom_fx)[atom] * factor;
        forces[3 * atom + 1] = frame.span(kAtom_fy)[atom] * factor;
        forces[3 * atom + 2] = frame.span(kAtom_fz)[atom] * factor;
    }
    cpu::Frame stressed = skew_si_frame();
    const auto stress = method.stress(stressed);
    std::cout << std::setprecision(16) << "{\"case\":\""
              << (k_mesh == 1 ? "gamma" : "k222") << "-v1-" << variant
              << "\",\"energy\":" << energy;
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
