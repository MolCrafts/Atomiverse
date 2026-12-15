#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#ifdef PROBE_CUDA
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#endif
#include <chrono>
#include <iomanip>
#include <iostream>

int main() {
    using namespace ATV;
    using namespace ATV::cpu::pw;
    int count, version;
    bool atm;
    std::cin >> count >> version >> atm;
    cpu::Frame frame(count);
    Mat3 cell;
    for (int column = 0; column < 3; ++column)
        for (int row = 0; row < 3; ++row)
            std::cin >> cell(row, column);
    frame.box.set_cell(cell);
    bool oxygen = false;
    for (int atom = 0; atom < count; ++atom) {
        std::string symbol;
        std::cin >> symbol >> frame.span(kAtom_x)[atom]
            >> frame.span(kAtom_y)[atom] >> frame.span(kAtom_z)[atom];
        oxygen |= symbol == "O";
        frame.span(kAtom_atomic_number)[atom] = symbol == "O" ? 8 : 1;
    }
    if (!std::cin)
        return 2;
    std::vector<std::shared_ptr<const electronic::NormConservingPotential>>
        potentials;
    if (oxygen)
        potentials.push_back(std::make_shared<UpfPseudopotential>(
            "tests/data/pw/O_ONCV_PBE-1.2.upf"));
    potentials.push_back(
        std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1"));
#ifdef PROBE_CUDA
    ATV::cuda::pw::PW method(std::move(potentials), 12., 1);
#else
    PW method(std::move(potentials), 12., 1);
#endif
    method.mix_beta = .3;
    method.max_iter = 200;
    method.tol = 1e-9;
    method.d3_damping = version == 3   ? pw::D3Damping::zero
                        : version == 4 ? pw::D3Damping::bj
                                       : pw::D3Damping::none;
    method.d3_three_body = atm;
    const auto start = std::chrono::steady_clock::now();
    const auto& result = method.forces(frame, true);
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    std::cout << std::setprecision(16) << "PW_SECONDS " << elapsed.count()
              << '\n';
    if (!result.converged)
        return 3;
    std::cout << std::setprecision(16) << "PW_D3 " << result.energy_ha;
    const double conversion = units::convert(1., units::Force::eVPerAngstrom,
                                             units::Force::HartreePerBohr);
    for (int atom = 0; atom < count; ++atom)
        for (auto column :
             {frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)})
            std::cout << ' ' << column[atom] * conversion;
    for (int axis = 0; axis < 6; ++axis)
        std::cout << ' ' << frame.meta.get(kStress)[axis] / frame.box.volume();
    std::cout << '\n';
}
