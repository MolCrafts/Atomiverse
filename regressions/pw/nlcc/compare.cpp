#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#ifdef NLCC_CUDA
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#endif
#include <chrono>
#include <iomanip>
#include <iostream>

using namespace ATV;

int main(int argc, char** argv) {
    const auto start = std::chrono::steady_clock::now();
    if (argc != 3)
        return 2;
    const bool spin = std::string(argv[1]) == "uks";
    cpu::Frame frame(2);
    Mat3 cell{};
    cell(0, 0) = 5.7;
    cell(0, 1) = .3;
    cell(0, 2) = .2;
    cell(1, 1) = 5.5;
    cell(1, 2) = .1;
    cell(2, 2) = 5.3;
    frame.box.set_cell(cell);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 14;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_mass)[atom] = 28.0855;
        frame.span(kAtom_x)[atom] = atom ? 3.2 : 1.4;
        frame.span(kAtom_y)[atom] = atom ? 2.45 : 1.25;
        frame.span(kAtom_z)[atom] = atom ? 2.1 : 1.1;
    }
    auto potential = std::make_shared<cpu::pw::UpfPseudopotential>(argv[2]);
#ifdef NLCC_CUDA
    ATV::cuda::pw::PW method{{potential}, 12., 1, cpu::xc::XCType::PBE};
#else
    cpu::pw::PW method{{potential}, 12., 1, cpu::xc::XCType::PBE};
#endif
    method.spin_polarized = spin;
    method.multiplicity = spin ? 3 : 1;
    if (!spin) {
        method.smearing = electronic::Smearing::fermi_dirac;
        method.degauss = .02;
        method.extra_bands = 3;
    }
    method.max_iter = 250;
    method.tol = 1e-9;
    method.mix_beta = .25;
    const auto ready = std::chrono::steady_clock::now();
    const auto& result = method.forces(frame, true);
    const auto done = std::chrono::steady_clock::now();
    const auto& stress = frame.meta.get(kStress);
    if (!result.converged || !result.orbital_electrons
        || (!spin && !(result.e_entropy < 0)))
        return 1;
    std::cout << std::setprecision(16) << "\n{\"energy_ha\":" << result.energy_ha
              << ",\"iterations\":" << result.iterations
              << ",\"setup_s\":" << std::chrono::duration<double>(ready - start).count()
              << ",\"solve_s\":" << std::chrono::duration<double>(done - ready).count()
              << ",\"integrated\":" << *result.orbital_electrons
              << ",\"minus_ts_ha\":" << result.e_entropy / 2
              << ",\"electrons\":" << result.n_elec_occ << ",\"moment\":" << result.magnetization
              << ",\"forces_ha_bohr\":[";
    for (int atom = 0; atom < 2; ++atom) {
        const auto unit = units::kHartreePerBohrInEvPerAngstrom;
        std::cout << (atom ? "," : "") << frame.span(kAtom_fx)[atom] / unit << ","
                  << frame.span(kAtom_fy)[atom] / unit << "," << frame.span(kAtom_fz)[atom] / unit;
    }
    std::cout << "],\"stress_ev_ang3\":[";
    for (int lane = 0; lane < 6; ++lane)
        std::cout << (lane ? "," : "") << stress[lane] / frame.box.volume();
    std::cout << "]}\n";
}
