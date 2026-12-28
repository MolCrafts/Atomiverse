#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/scf_loop.h"
#include <iomanip>
#include <iostream>
#include <map>

namespace ATV::cpu::pw::internal {
struct StressProbe {
    static void measure(PW& method, const Frame& frame, bool numerical,
                        bool forces_only = false) {
        FinalBandState bands;
        std::vector<std::array<double, 3>> forces;
        std::array<double, 6> stress;
        method.evaluate_(frame, &forces, forces_only ? nullptr : &stress,
                         numerical ? nullptr : &bands);
        if (numerical) {
            const auto& setup = *method.setup_;
            const auto& ws = *method.workspace_;
            bands = extract_final_bands(setup.grid(), setup.ions, setup.mesh,
                                        ws.density(), ws.wfc, method,
                                        method.last_result(), 0, ws.wfc_k);
        }
        if (!bands.reference_result.converged || !bands.local_band_solves)
            throw std::runtime_error("no converged final state");
        std::cout << "RESIDUAL " << bands.max_local_eigen_residual_ha << '\n';
        std::cout << (numerical ? "NUMERICAL " : "ANALYTIC ")
                  << bands.reference_result.energy_ha << ' '
                  << bands.auxiliary_magnetization << ' '
                  << bands.minority.empty();
        for (const auto& force : forces)
            for (double value : force)
                std::cout << ' '
                          << value / units::kHartreePerBohrInEvPerAngstrom;
        if (!forces_only)
            for (double value : stress)
                std::cout << ' ' << value;
        std::cout << std::endl;
        for (const auto& block : bands.local_blocks) {
            std::cout << "BLOCK " << block.ik << ' ' << block.spin << ' '
                      << block.k_weight;
            const auto& mesh = method.setup_->mesh;
            for (int axis = 0; axis < 3; ++axis)
                std::cout << ' ' << mesh.kg.kpoints.at(block.ik)[axis];
            std::cout << ' ' << mesh.gv_k.at(block.ik).count();
            for (double occupation : block.occupations)
                std::cout << ' ' << occupation;
            std::cout << std::endl;
        }
    }
};
} // namespace ATV::cpu::pw::internal

int main(int argc, char** argv) try {
    using namespace ATV;
    int atoms, mesh, bands, depth;
    double cutoff, width;
    std::string model, filling;
    std::cin >> atoms >> mesh >> bands >> cutoff >> width >> model >> filling
        >> depth;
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
    cpu::pw::PW method{{potential}, cutoff,
                       mesh,        models.at(model),
                       {},          filling == "gaussian" && model == "pbe"};
    method.spin_polarized = true;
    method.multiplicity = atoms + 1;
    method.tol = 1e-9;
    method.mix_beta = .35;
    method.pulay_depth = depth;
    method.max_iter = 250;
    method.fft_grid = {72, 72, 72};
    method.extra_bands = bands - (atoms + 1) / 2;
    using electronic::Smearing;
    const std::map<std::string, Smearing> fillings{
        {"fixed", Smearing::none},
        {"gaussian", Smearing::gaussian},
        {"fermi-dirac", Smearing::fermi_dirac},
        {"mp", Smearing::methfessel_paxton}};
    method.smearing = fillings.at(filling);
    method.mp_order = 1;
    method.degauss = width;
    std::cout << std::setprecision(17);
    const std::string mode = argc == 2 ? argv[1] : "compare";
    if (mode == "bands") {
        cpu::pw::internal::StressProbe::measure(method, frame, false, true);
        return 0;
    }
    if (mode == "stress" || mode == "compare" || mode == "numerical") {
        auto fresh = cpu::pw::internal::copy_pw_params(method);
        auto input = frame;
        const auto stress = fresh.stress(input);
        if (!fresh.last_result().converged)
            throw std::runtime_error("stress SCF failed");
        std::cout << "STRESS " << fresh.last_result().energy_ha;
        for (auto value : stress)
            std::cout << ' ' << value;
        std::cout << std::endl;
        if (mode == "stress")
            return 0;
        auto force_method = cpu::pw::internal::copy_pw_params(method);
        auto force_input = frame;
        const auto& result = force_method.forces(force_input);
        if (!result.converged)
            throw std::runtime_error("force SCF failed");
        std::cout << "FORCES " << result.energy_ha;
        for (int i = 0; i < atoms; ++i)
            for (auto value :
                 {force_input.span(kAtom_fx)[i], force_input.span(kAtom_fy)[i],
                  force_input.span(kAtom_fz)[i]})
                std::cout << ' '
                          << value / units::kHartreePerBohrInEvPerAngstrom;
        std::cout << std::endl;
        cpu::pw::internal::StressProbe::measure(method, frame,
                                                mode == "numerical");
        return 0;
    }
    if (mode != "fd")
        throw std::invalid_argument(
            "expected bands, compare, numerical, stress or fd");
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
