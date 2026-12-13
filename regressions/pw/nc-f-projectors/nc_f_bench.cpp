#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#endif
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <type_traits>

using namespace ATV;

template <class Method, class Evaluation>
void evaluate_deck(const std::filesystem::path& path) {
    std::ifstream deck(path);
    std::string line;
    double cutoff = 0;
    while (std::getline(deck, line) && line != "CELL_PARAMETERS bohr") {
        const auto start = line.find("ecutwfc=");
        if (start != std::string::npos)
            cutoff = std::stod(line.substr(start + 8));
    }
    constexpr double bohr = 1 / 1.8897261245650618;
    cpu::Frame frame(2);
    Mat3 cell;
    for (int column = 0; column < 3; ++column)
        for (int row = 0; row < 3; ++row) {
            deck >> cell(row, column);
            cell(row, column) *= bohr;
        }
    frame.box.set_cell(cell);
    std::string tag, unit;
    deck >> tag >> unit;
    if (tag != "ATOMIC_POSITIONS" || unit != "bohr")
        throw std::invalid_argument("expected positions in Bohr");
    for (int atom = 0; atom < 2; ++atom) {
        double px, py, pz;
        if (!(deck >> tag >> px >> py >> pz) || tag != "Si")
            throw std::invalid_argument("expected Si2");
        frame.span(kAtom_atomic_number)[atom] = 14;
        frame.span(kAtom_x)[atom] = px * bohr;
        frame.span(kAtom_y)[atom] = py * bohr;
        frame.span(kAtom_z)[atom] = pz * bohr;
    }
    deck >> tag >> unit;
    const int mesh = unit == "gamma" ? 1 : 2;
    if (tag != "K_POINTS" || (mesh == 2 && unit != "crystal"))
        throw std::invalid_argument("expected gamma or full222");
    if (mesh == 2) {
        int count;
        if (!(deck >> count) || count != 8)
            throw std::invalid_argument("expected eight k points");
        for (int index = 0; index < count; ++index) {
            double kx, ky, kz, weight;
            if (!(deck >> kx >> ky >> kz >> weight) || kx != .5 * (index >> 2)
                || ky != .5 * ((index >> 1) & 1) || kz != .5 * (index & 1) || weight != .125)
                throw std::invalid_argument("expected unshifted uniform grid");
        }
    }
    Method method{{std::make_shared<cpu::pw::UpfPseudopotential>(
                            (path.parent_path() / "Si.upf").string())},
                       cutoff, mesh, cpu::xc::XCType::PBE};
    method.tol = 1e-8;
    method.max_iter = 200;
    method.mix_beta = .5;
    Evaluation evaluation;
    evaluation.set_units("metal");
    evaluation.on(evaluate::Phase::evaluate).add_ref(method);
    if constexpr (std::is_same_v<Evaluation, cpu::Evaluate>)
        evaluation.add_criterion(cpu::PressureConverged{0., 1.});
    evaluation.build();
    evaluation.run(frame);
    const auto& result = method.last_result();
    if (!result.converged || result.n_kpts != mesh * mesh * mesh)
        throw std::runtime_error("unconverged or incomplete mesh");
    const auto factor = units::convert(1., units::Force::eVPerAngstrom,
                                       units::Force::HartreePerBohr);
    std::cout << std::setprecision(16) << "{\"energy\":" << result.energy_ha
              << ",\"iterations\":" << result.iterations << ",\"forces\":[";
    for (int atom = 0; atom < 2; ++atom)
        std::cout << (atom ? "," : "") << frame.span(kAtom_fx)[atom] * factor << ','
                  << frame.span(kAtom_fy)[atom] * factor << ',' << frame.span(kAtom_fz)[atom] * factor;
    std::cout << "],\"stress\":[";
    for (int axis = 0; axis < 6; ++axis)
        std::cout << (axis ? "," : "") << frame.meta.get(kStress)[axis] / frame.box.volume();
    std::cout << "]}\n";
}

int main(int argc, char** argv) {
    if (argc != 5 || std::string_view(argv[1]) != "--backend"
        || std::string_view(argv[3]) != "--input")
        throw std::invalid_argument("nc_f_bench --backend cpu|cuda --input qe.in");
    const std::string_view backend(argv[2]);
    if (backend == "cpu")
        evaluate_deck<cpu::pw::PW, cpu::Evaluate>(argv[4]);
#ifdef ATV_HAS_CUDA
    else if (backend == "cuda")
        evaluate_deck<ATV::cuda::pw::PW, ATV::cuda::Evaluate>(argv[4]);
#endif
    else
        throw std::invalid_argument("backend not built");
}
