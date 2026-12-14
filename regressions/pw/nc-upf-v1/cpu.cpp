#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include <iomanip>
#include <iostream>

#ifdef __CUDACC__
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/planewave/pw_solver.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

using namespace ATV;

#ifndef __CUDACC__
class StressRequest final : public cpu::Component {
  public:
    std::string name() const override { return "stress-request"; }
    bool requires_system_stress() const override { return true; }
    void launch(const cpu::LaunchContext&) override {}
};
#endif

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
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
    backend::pw::PW method{{std::make_shared<cpu::pw::UpfPseudopotential>(argv[1])},
                       48, std::stoi(argv[2]), cpu::xc::XCType::PBE};
    method.smearing = electronic::Smearing::fermi_dirac;
    method.degauss = .02;
    method.extra_bands = 2;
    method.mix_beta = .2;
    method.tol = 1e-11;
    method.max_iter = 200;
    backend::Evaluate driver;
    driver.set_units("metal");
    driver.on(evaluate::Phase::evaluate).add_ref(method);
#ifndef __CUDACC__
    driver.on(evaluate::Phase::finalize).add(StressRequest{});
#endif
    driver.build();
    driver.run(frame);
    const auto& result = method.last_result();
    if (!result.converged)
        return 1;
    const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                       units::Force::HartreePerBohr);
    std::cout << std::setprecision(16) << "{\"energy\":" << result.energy_ha
              << ",\"iterations\":" << result.iterations << ",\"forces\":[";
    for (int atom = 0; atom < 2; ++atom)
        std::cout << (atom ? "," : "") << frame.span(kAtom_fx)[atom] * factor
                  << ',' << frame.span(kAtom_fy)[atom] * factor << ','
                  << frame.span(kAtom_fz)[atom] * factor;
    std::cout << "],\"stress\":[";
    for (int axis = 0; axis < 6; ++axis)
        std::cout << (axis ? "," : "")
                  << frame.meta.get(kStress)[axis] / frame.box.volume();
    std::cout << "]}\n";
}
