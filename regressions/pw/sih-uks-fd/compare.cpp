#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#ifdef COMPARE_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#endif

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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
    std::vector<std::shared_ptr<const electronic::NormConservingPotential>>
        potentials;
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
    const auto final = method.last_result();
    if (std::abs(result.e_entropy - final.e_entropy) > 1e-8)
        throw std::runtime_error("reference entropy mismatch");
#ifdef COMPARE_CUDA
    if (projector) {
        Method reused(std::move(method));
        const auto verify = [&] {
            std::size_t index = 0;
            for (int atom = 0; atom < atoms; ++atom)
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
                    const double actual =
                        frame.span(key)[atom]
                        / units::kHartreePerBohrInEvPerAngstrom;
                    if (!(std::abs(actual - forces[index++]) <= 1e-4))
                        throw std::runtime_error("stale or accumulated force");
                }
            for (std::size_t axis = 0; axis < stress.size(); ++axis)
                if (!(std::abs(frame.meta.get(kStress)[axis]
                                   / frame.box.volume()
                               - stress[axis])
                      <= 2e-3))
                    throw std::runtime_error("stale or accumulated stress");
        };
        frame.span(kAtom_x)[1] += .1;
        reused.stress(frame);
        if (std::abs(reused.last_result().energy_ha - final.energy_ha) < 1e-6)
            throw std::runtime_error("unchanged energy after displacement");
        frame.span(kAtom_x)[1] = positions[3][0];
        reused.stress(frame);
        reused.forces(frame);
        verify();
        reused.degauss = 0;
        try {
            reused.stress(frame);
            throw std::runtime_error("accepted zero width");
        } catch (const std::invalid_argument&) {
            verify();
        }
        reused.degauss = .02;
        ATV::cuda::Evaluate parent;
        parent.set_units("metal");
        parent.on(evaluate::Phase::evaluate).add_ref(reused);
        parent.build();
        for (int repeat = 0; repeat < 2; ++repeat) {
            parent.run(frame);
            verify();
            const auto& nested = reused.last_result();
            if (!(std::abs(nested.energy_ha - result.energy_ha) <= 1e-5))
                throw std::runtime_error("borrowed result mismatch");
        }
    }
#endif
    std::cout << std::setprecision(17) << "{\"case\":\"" << name
              << "\",\"converged\":" << (result.converged && final.converged)
              << ",\"energy_ha\":" << result.energy_ha
              << ",\"stress_energy_ha\":" << final.energy_ha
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
#ifdef COMPARE_CUDA
    using Method = ATV::cuda::pw::PW;
#else
    using Method = cpu::pw::PW;
#endif
    compare<Method>("sih-uks-fd", Model::PBE);
    compare<Method>("lsda-fd-0.02", Model::LSDA);
    compare<Method>("pbe-fd-0.02", Model::PBE);
    compare<Method>("h3-uks-pbesol", Model::PBEsol);
    compare<Method>("h3-uks-revpbe", Model::RevPBE);
    compare<Method>("h3-uks-rpbe", Model::RPBE);
}
