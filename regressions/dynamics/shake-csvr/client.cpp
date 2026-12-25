/// @brief Deterministic LJ SHAKE comparison, including a bond across the x face.
/// Compile as C++ for CPU only, or as CUDA for both backends.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/fix_shake.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover_nh.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif

namespace {
using namespace ATV;

void write_state(const cpu::Frame& f, std::string_view name, BigInt step,
                 std::string_view path) {
    // LAMMPS dump sorted by id. The engine can reorder rows during a run.
    auto number = [](double value) {
        if (!std::isfinite(value))
            throw std::runtime_error("nonfinite SHAKE result");
        std::cout << value;
    };
    std::cout << "{\"" << name << path << "/" << step << "\":[";
    number(f.meta.get(kEnergy));
    const auto* tags = f.span(kAtom_tag).data();
    auto by_tag = [&](auto emit) {
        for (TagInt tag = 1; tag <= 3; ++tag) {
            const auto row = std::find(tags, tags + f.nlocal(), tag) - tags;
            if (row == f.nlocal())
                throw std::runtime_error("missing atom in SHAKE result");
            emit(static_cast<std::size_t>(row));
        }
    };
    auto triples = [&](auto x, auto y, auto z) {
        by_tag([&](std::size_t row) {
            for (auto key : {x, y, z}) {
                std::cout << ',';
                number(f.span(key)[row]);
            }
        });
    };
    triples(kAtom_fx, kAtom_fy, kAtom_fz);
    triples(kAtom_x, kAtom_y, kAtom_z);
    for (double w : f.meta.get(kStress)) {
        std::cout << ',';
        number(w);
    }
    if (!path.empty()) {
        triples(kAtom_vx, kAtom_vy, kAtom_vz);
        for (int d = 0; d < 3; ++d) {
            std::cout << ',';
            number(f.box.length(d));
        }
        std::cout << "],\"images\":[";
        const auto images = f.span(kAtom_image);
        bool first = true;
        by_tag([&](std::size_t row) {
            for (int d = 0; d < 3; ++d) {
                if (!first)
                    std::cout << ',';
                std::cout << images(row, d);
                first = false;
            }
        });
    }
    std::cout << "]}\n";
}

template <class Driver, class Neighbor, class Pair, class Verlet, class Shake,
          class NH>
void run(std::string_view name, std::string_view ensemble, bool continuous) {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(24);
    const bool image = name != "shake";
    const double shift = name == "shake-cross" ? .45 : 0.;
    const double x[] = {image ? 23.5 : 6., image ? .372 : 6.872,
                        image ? 3.3 : 9.8};
    constexpr double y[] = {6., 6.3924, 8.1}, z[] = {6., 6.5232, 8.4};
    constexpr double vx[] = {.01, .04, -.02}, vy[] = {.02, -.06, .03},
                     vz[] = {-.03, -.02, .01};
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i == 1 ? 1 : 0;
        f.span(kAtom_mass)[i] = i == 1 ? 1.008 : 12.011;
        f.span(kAtom_x)[i] = x[i] + shift;
        f.span(kAtom_y)[i] = y[i];
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_vx)[i] = vx[i];
        f.span(kAtom_vy)[i] = vy[i];
        f.span(kAtom_vz)[i] = vz[i];
    }
    f.span(kAtom_image)(1, 0) = image ? 1 : 0;
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    f.add_bond(1, 2, 0);
    f.build_special_list();

    constexpr double dt = .1, cutoff = 8.5;
    Driver sim;
    sim.set_units("lj");
    sim.set_neighbor(Neighbor{cutoff, .3});
    sim.set_evaluator(Pair{.0104, 3.4, cutoff}.set_special_bonds(0, 1, 1));
    if (ensemble.empty())
        sim.set_integrator(Verlet{dt});
    else
        sim.set_integrator(NH{.01, 10, 0, ensemble == "/npt" ? 100. : 0., dt});
    Shake shake{dt, 1e-8, 500};
    shake.constrain_bond(0, 1.09);
    sim.set_observer(std::move(shake));
    // Demand the potential energy and configurational virial on CUDA.
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    // Reuse the Frame so setup runs once and the chains continue.
    const BigInt end = ensemble.empty() ? 10 : 100;
    const BigInt stride = continuous || ensemble.empty() ? end : 1;
    for (BigInt step = continuous ? end : 0; step <= end; step += stride) {
        const BigInt steps = step == 0 ? 0 : stride;
        if (sim.run(f, steps) != steps)
            throw std::runtime_error("SHAKE run stopped early");
        write_state(f, name, step, ensemble);
    }
}
} // namespace

int main(int argc, char** argv) try {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    const std::string_view backend = argc >= 2 ? argv[1] : "";
    const std::string_view mode = argc == 3 ? argv[2] : "";
    const bool chains = mode == "nh" || mode == "nh-continuous";
    if (argc != 2 && !chains)
        throw std::invalid_argument(
            "usage: shake_client cpu|cuda [nh|nh-continuous]");
    for (std::string_view name : {"shake", "shake-image", "shake-cross"}) {
        if (!chains && name == "shake-cross")
            continue;
        auto sample = [&](std::string_view ensemble) {
            if (backend == "cpu")
                run<ATV::cpu::md::MD, ATV::cpu::md::NeighborList<>,
                    ATV::cpu::PairLJCut, ATV::cpu::md::VelocityVerlet,
                    ATV::cpu::md::FixShake, ATV::cpu::md::NoseHooverNH>(
                    name, ensemble, mode == "nh-continuous");
#ifdef __CUDACC__
            else if (backend == "cuda")
                run<ATV::cuda::md::MD, ATV::cuda::NeighborList,
                    ATV::cuda::PairLJCut, ATV::cuda::md::VelocityVerlet,
                    ATV::cuda::md::FixShake, ATV::cuda::md::NoseHooverNH>(
                    name, ensemble, mode == "nh-continuous");
#endif
            else
                throw std::invalid_argument(
                    "Specify an available backend (cpu or cuda)");
        };
        if (chains) {
            sample("/nvt");
            sample("/npt");
        } else {
            sample("");
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
