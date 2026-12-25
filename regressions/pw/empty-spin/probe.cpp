#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include <iomanip>
#include <iostream>
#include <map>

namespace ATV::cpu::pw::internal {
struct StressProbe {
    static void measure(PW& method, const Frame& frame) {
        FinalBandState bands;
        std::vector<std::array<double, 3>> forces;
        std::array<double, 6> stress;
        method.evaluate_(frame, &forces, &stress, &bands);
        if (!bands.reference_result.converged || !bands.local_band_solves)
            throw std::runtime_error("no analytic final state");
        std::cout << "ANALYTIC " << bands.reference_result.energy_ha << ' '
                  << bands.auxiliary_magnetization << ' '
                  << bands.minority.empty();
        for (const auto& force : forces)
            for (double value : force)
                std::cout << ' '
                          << value / units::kHartreePerBohrInEvPerAngstrom;
        for (double value : stress)
            std::cout << ' ' << value;
        std::cout << std::endl;
        for (const auto& block : bands.local_blocks) {
            std::cout << "BLOCK " << block.ik << ' ' << block.spin << ' '
                      << block.k_weight;
            for (double occupation : block.occupations)
                std::cout << ' ' << occupation;
            std::cout << std::endl;
        }
    }
};
} // namespace ATV::cpu::pw::internal

int main() try {
    using namespace ATV;
    int atoms, mesh, bands;
    double cutoff, width;
    std::string model, filling;
    std::cin >> atoms >> mesh >> bands >> cutoff >> width >> model >> filling;
    cpu::Frame frame(atoms);
    Mat3 cell;
    for (int column = 0; column < 3; ++column)
        for (int row = 0; row < 3; ++row)
            std::cin >> cell(row, column);
    frame.box.set_cell(cell);
    for (int atom = 0; atom < atoms; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_mass)[atom] = 1.008;
        std::cin >> frame.span(kAtom_x)[atom] >> frame.span(kAtom_y)[atom]
            >> frame.span(kAtom_z)[atom];
    }
    if (!std::cin)
        throw std::runtime_error("invalid deck geometry");
    using cpu::xc::XCType;
    const std::map<std::string, XCType> models{{"lsda", XCType::LSDA},
                                               {"pbe", XCType::PBE},
                                               {"pbesol", XCType::PBEsol},
                                               {"revpbe", XCType::RevPBE},
                                               {"rpbe", XCType::RPBE}};
    auto potential = std::make_shared<cpu::pw::GthPseudopotential>(
        molrs::Element::H, "GTH-PBE-q1");
    cpu::pw::PW method{{potential}, cutoff, mesh, models.at(model)};
    method.spin_polarized = true;
    method.multiplicity = atoms + 1;
    method.tol = 1e-9;
    method.mix_beta = .35;
    method.max_iter = 250;
    method.extra_bands = bands - 1;
    if (filling != "fixed") {
        method.smearing = filling == "gaussian"
                              ? electronic::Smearing::gaussian
                              : electronic::Smearing::fermi_dirac;
        method.degauss = width;
    }
    std::cout << std::setprecision(17);
    cpu::pw::internal::StressProbe::measure(method, frame);
    for (double step : {2e-5, 1e-5}) {
        const auto stress = cpu::pw::pw_stress_fd(frame, method, step);
        std::cout << "FD " << step;
        for (double value : stress)
            std::cout << ' ' << value;
        std::cout << std::endl;
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
