#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

#include <iomanip>
#include <iostream>
#include <string>

using namespace ATV;

template <class Method>
void compare(const std::string& name, cpu::xc::XCType functional) {
    const bool projector = name == "sih-uks-fd";
    const int atoms = projector ? 2 : 3;
    cpu::Frame frame(atoms);
    Mat3 cell{};
    cell(0, 0) = 4.2;
    cell(0, 1) = .3;
    cell(0, 2) = .2;
    cell(1, 1) = 4;
    cell(1, 2) = .1;
    cell(2, 2) = 3.8;
    frame.box.set_cell(cell);
    constexpr double positions[][3] = {
        {1.2, 1.1, 1}, {2.1, 1.6, 1.3}, {1.6, 2.25, 1.8}, {2.5, 1.8, 1.5}};
    for (int atom = 0; atom < atoms; ++atom) {
        const bool silicon = projector && atom == 0;
        const auto& position = positions[projector && atom == 1 ? 3 : atom];
        frame.span(kAtom_atomic_number)[atom] = silicon ? 14 : 1;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_mass)[atom] = silicon ? 28.0855 : 1.008;
        frame.span(kAtom_x)[atom] = position[0];
        frame.span(kAtom_y)[atom] = position[1];
        frame.span(kAtom_z)[atom] = position[2];
    }
    std::vector<std::shared_ptr<const electronic::NormConservingPotential>> potentials;
    if (projector)
        potentials.push_back(std::make_shared<cpu::pw::GthPseudopotential>(
            molrs::Element::Si, "GTH-PBE-q4"));
    potentials.push_back(std::make_shared<cpu::pw::GthPseudopotential>(
        molrs::Element::H, "GTH-PBE-q1"));
    Method method{potentials, 6., 1, functional};
    method.spin_polarized = true;
    method.multiplicity = 2;
    method.smearing = electronic::Smearing::fermi_dirac;
    method.degauss = .02;
    method.extra_bands = projector ? 2 : 3;
    method.max_iter = 250;
    method.mix_beta = .35;
    method.tol = 1e-9;
    const auto result = method.forces(frame);
    std::vector<double> forces;
    for (int atom = 0; atom < atoms; ++atom)
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            forces.push_back(frame.span(key)[atom]
                             / units::kHartreePerBohrInEvPerAngstrom);
    const auto stress = method.stress(frame);
    std::cout << std::setprecision(17) << "{\"case\":\"" << name
              << "\",\"converged\":" << (result.converged && method.last_result().converged)
              << ",\"energy_ha\":" << result.energy_ha
              << ",\"stress_energy_ha\":" << method.last_result().energy_ha
              << ",\"magnetization\":" << result.magnetization
              << ",\"entropy_ry\":" << result.e_entropy
              << ",\"electrons\":" << result.n_elec_occ
              << ",\"mu_ry\":" << result.e_fermi
              << ",\"iterations\":" << result.iterations << ",\"forces\":[";
    for (std::size_t index = 0; index < forces.size(); ++index)
        std::cout << (index ? "," : "") << forces[index];
    std::cout << "],\"stress\":[";
    for (std::size_t index = 0; index < stress.size(); ++index)
        std::cout << (index ? "," : "") << stress[index];
    std::cout << "]}" << std::endl;
}

int main() {
    using Model = cpu::xc::XCType;
    compare<cpu::pw::PW>("sih-uks-fd", Model::PBE);
    compare<cpu::pw::PW>("lsda-fd-0.02", Model::LSDA);
    compare<cpu::pw::PW>("pbe-fd-0.02", Model::PBE);
    compare<cpu::pw::PW>("h3-uks-pbesol", Model::PBEsol);
    compare<cpu::pw::PW>("h3-uks-revpbe", Model::RevPBE);
    compare<cpu::pw::PW>("h3-uks-rpbe", Model::RPBE);
}
