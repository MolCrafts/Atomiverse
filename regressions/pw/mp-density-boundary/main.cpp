#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#ifdef MP_CUDA
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace ATV;
using namespace ATV::cpu::pw;

namespace {
void geometry(cpu::Frame& frame, const std::string& path) {
    std::ifstream deck(path);
    std::string line;
    while (std::getline(deck, line) && line != "CELL_PARAMETERS angstrom") {}
    Mat3 cell{};
    for (int column = 0; column < 3; ++column)
        for (int row = 0; row < 3; ++row)
            deck >> cell(row, column);
    frame.box.set_cell(cell);
    deck >> line >> line;
    for (int atom = 0; atom < 3; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        deck >> line >> frame.span(kAtom_x)[atom] >> frame.span(kAtom_y)[atom]
             >> frame.span(kAtom_z)[atom];
        if (!deck || line != "H")
            throw std::runtime_error(path);
    }
}

bool compare_modes(const internal::GVectorList& fixed, const internal::GVectorList& native,
                   std::ofstream& modes) {
    if (fixed.nx != native.nx || fixed.ny != native.ny || fixed.nz != native.nz)
        throw std::runtime_error("FFT dimensions changed");
    const auto labels = [](const internal::GVectorList& list) {
        std::vector<std::array<int, 3>> triples;
        for (int index = 0; index < list.count(); ++index)
            triples.push_back({list.h[index], list.k[index], list.l[index]});
        std::sort(triples.begin(), triples.end());
        return triples;
    };
    modes << native.count() << ' ' << native.nx << ' ' << native.ny << ' ' << native.nz << '\n';
    for (int index = 0; index < native.count(); ++index)
        modes << native.h[index] << ' ' << native.k[index] << ' ' << native.l[index] << '\n';
    return labels(fixed) == labels(native);
}
}

namespace ATV::cpu::pw::internal {
void diagnostic_setup(const Frame& frame, NcProviders potentials, double cutoff,
                      int mesh, PWSetup& out, PWWorkspace& workspace) {
    const char* path = std::getenv("MP_FIXED_REFERENCE");
    if (!path) {
        setup_pw_problem(frame, potentials, cutoff, mesh, out, workspace);
        return;
    }
    Frame reference(3);
    geometry(reference, path);
    PWSetup base;
    PWWorkspace scratch;
    setup_pw_problem(reference, potentials, cutoff, mesh, base, scratch);
    setup_pw_problem_fixed_basis(frame, base.strain_reference(), cutoff, mesh, out, workspace);
}
}

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
#if defined(MP_CUDA) && defined(__linux__)
    // This standalone solve orders the SCF graph and derivatives on one
    // stream. Request one hardware work queue before CUDA initializes.
    // Keep this process-wide choice out of the embeddable PW library.
    if (setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1", 0) != 0) {
        std::perror("CUDA_DEVICE_MAX_CONNECTIONS");
        return 1;
    }
#endif
    cpu::Frame frame(3);
    geometry(frame, argv[1]);
#ifdef MP_CUDA
    using Method = ATV::cuda::pw::PW;
#else
    using Method = PW;
#endif
    Method method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
              6., 1, cpu::xc::XCType::LSDA};
    method.spin_polarized = true;
    method.multiplicity = 2;
    method.smearing = electronic::Smearing::methfessel_paxton;
    method.degauss = .04;
    method.extra_bands = 3;
    method.tol = 1e-9;
    method.max_iter = 250;
    method.mix_beta = .35;
    if (std::string(argv[2]) == "basis") {
        cpu::Frame reference(3);
        geometry(reference, "reference/h3.in");
        internal::PWSetup base, fixed, native;
        internal::PWWorkspace base_ws, fixed_ws, native_ws;
        setup_pw_problem(reference, method.potentials, 6., 1, base, base_ws);
        setup_pw_problem_fixed_basis(frame, base.strain_reference(), 6., 1, fixed, fixed_ws);
        setup_pw_problem(frame, method.potentials, 6., 1, native, native_ws);
        std::ofstream modes("modes.txt");
        const bool density = compare_modes(fixed.gv0, native.gv0, modes);
        const bool wave = compare_modes(fixed.mesh.gv_k.at(0), native.mesh.gv_k.at(0), modes);
        std::cout << std::boolalpha << "{\"density_equal\":" << density
                  << ",\"wave_equal\":" << wave << "}\n";
        return fixed.mesh.kg.weights != native.mesh.kg.weights;
    }
    std::vector<std::array<double, 3>> forces;
    std::array<double, 6> stress{};
    if (std::string(argv[2]) == "scf")
        method.run(frame);
    else
#ifdef MP_CUDA
        method.standalone_(frame, &forces, &stress);
#else
        method.evaluate_(frame, &forces, &stress);
#endif
    const auto& result = method.last_result();
    std::cout << std::setprecision(17) << "{\"energy_ha\":" << result.energy_ha
              << ",\"converged\":" << std::boolalpha << result.converged
              << ",\"iterations\":" << result.iterations
              << ",\"residual\":" << method.metrics_.residual
              << ",\"electrons\":" << result.n_elec_occ
              << ",\"moment\":" << result.magnetization
              << ",\"mu_ha\":" << result.e_fermi / 2
              << ",\"entropy_ha\":" << result.e_entropy / 2
              << ",\"forces_ha_bohr\":[";
    const char* separator = "";
    for (const auto& force : forces)
        for (double component : force) {
            std::cout << separator << component / (27.211386245988 * 1.8897261245650618);
            separator = ",";
        }
    std::cout << "],\"stress_ev_ang3\":[";
    for (int index = 0; index < 6; ++index)
        std::cout << (index ? "," : "") << stress[index];
    std::cout << "]}" << std::endl;
}
