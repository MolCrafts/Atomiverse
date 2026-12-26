/// Public PW replay of the paired Si3 decks. Run from the source root.
#include "../nlcc/case.h"

template <class Method>
int replay(int argc, char** argv) {
    for (int arg = 1; arg < argc; ++arg) {
        const std::string text = read_text(argv[arg]);
        const auto name = std::filesystem::path(argv[arg]).stem().string();
        const bool enabled = text.find("vdw_corr='TS'") != std::string::npos;
        cpu::Frame frame(3);
        std::istringstream cell(
            text.substr(text.find("CELL_PARAMETERS angstrom") + 24));
        Mat3 lattice;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cell >> lattice(j, i);
        frame.box.set_cell(lattice);
        std::istringstream sites(
            text.substr(text.find("ATOMIC_POSITIONS angstrom") + 25));
        for (int i = 0; i < 3; ++i) {
            std::string symbol;
            double x, y, z;
            sites >> symbol >> x >> y >> z;
            if (!cell || !sites || symbol != "Si")
                throw std::runtime_error("invalid TS deck");
            frame.span(kAtom_x)[i] = x;
            frame.span(kAtom_y)[i] = y;
            frame.span(kAtom_z)[i] = z;
            frame.span(kAtom_atomic_number)[i] = 14;
            frame.span(kAtom_mass)[i] = 28.0855;
        }
        pw::Dispersion model;
        if (enabled)
            model = pw::TS{1e-8};
        Method method({std::make_shared<cpu::pw::UpfPseudopotential>(
                          "regressions/pw/nlcc/Si.upf")},
                      12, 1, cpu::xc::XCType::PBE, model);
        method.fft_grid = {48, 48, 48};
        method.smearing = electronic::Smearing::fermi_dirac;
        method.degauss = 0.02;
        method.extra_bands = 4;
        method.mix_beta = 0.25;
        // Resolve small force components before comparing independent solvers.
        method.tol = 1e-13;
        method.max_iter = 250;
        const auto run = method.run(frame);
        const auto& result = method.forces(frame);
        if (!run.converged || !result.converged
            || std::abs(run.energy_ha - result.energy_ha) > 1e-9)
            return 1;
        const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                           units::Force::HartreePerBohr);
        std::vector<double> forces;
        for (int i = 0; i < 3; ++i)
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                forces.push_back(frame.span(key)[i] * factor);
        const auto stress = method.stress(frame);
        const auto& last = method.last_result();
        std::cout << std::setprecision(16) << "{\"case\":\"" << name
                  << "\",\"energy\":" << last.energy_ha
                  << ",\"ts_ha\":" << last.ts_energy_ha;
        auto print = [](const char* key, const auto& values) {
            std::cout << ",\"" << key << "\":[";
            for (std::size_t i = 0; i < values.size(); ++i)
                std::cout << (i ? "," : "") << values[i];
            std::cout << "]";
        };
        print("forces", forces);
        print("stress", stress);
        print("volumes", last.ts_volumes);
        print("ratios", last.ts_ratios);
        std::cout << "}\n";
    }
    return 0;
}
