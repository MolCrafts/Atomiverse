/// Public Evaluate and Verlet replay of tools/lammps_oracle/inputs/addforce.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef ADDFORCE_CUDA
#include "atomiverse/cuda/dynamics/fix_addforce.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif

namespace {
using namespace ATV;

void write_state(const cpu::Frame& f, std::string_view driver, bool lj,
                 std::string_view name, int step) {
    std::cout << R"({"driver":")" << driver << R"(","case":")"
              << (lj ? "lj/" : "zero/") << name << '/' << step << R"(","pe":)"
              << f.meta.get(kEnergy);
    const auto* tags = f.span(kAtom_tag).data();
    for (bool image : {false, true}) {
        std::cout << (image ? R"(,"image":[)" : R"(,"force":[)");
        for (TagInt tag = 1; tag <= 4; ++tag) {
            const std::size_t row =
                std::find(tags, tags + f.nlocal(), tag) - tags;
            if (row == f.nlocal())
                throw std::runtime_error("Missing atom");
            if (tag > 1)
                std::cout << ',';
            if (image) {
                const auto flags = f.span(kAtom_image);
                std::cout << int(flags(row, 0)) << ',' << int(flags(row, 1))
                          << ',' << int(flags(row, 2));
            } else {
                std::cout << f.span(kAtom_fx)[row] << ','
                          << f.span(kAtom_fy)[row] << ','
                          << f.span(kAtom_fz)[row];
            }
        }
        std::cout << ']';
    }
    std::cout << R"(,"virial":[)";
    for (int k = 0; k < 6; ++k)
        std::cout << (k ? "," : "") << f.meta.get(kStress)[k];
    std::cout << "]}\n";
}

template <class Evaluate, class MD, class Neighbor, class Pair, class Verlet,
          class Pull>
void replay(bool lj, std::string_view name, bool dynamics) {
    cpu::Frame f(4);
    f.box = cpu::Box::orthorhombic(16, 18, 20);
    constexpr double x[] = {15.99, 1.24, .01, 8}, y[] = {4, 4.5, 12, 9},
                     z[] = {5, 5.25, 15, 10};
    constexpr int images[][3] = {{2, -2, 1}, {0, 0, 0}, {-1, 1, -2}, {0, 0, 0}};
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1 + i % 2;
        f.span(kAtom_mass)[i] = 40;
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = y[i];
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_vx)[i] = i == 0 ? 20 : i == 2 ? -20 : 0;
        f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
        for (int k = 0; k < 3; ++k)
            f.span(kAtom_image)(i, k) = images[i][k];
    }
    auto configure = [lj](auto& sim) {
        sim.set_units("metal");
        // Each crossing moves farther than half the skin, forcing a rebuild.
        sim.set_neighbor(Neighbor{3., .01});
        sim.set_evaluator(Pair{lj ? .2 : 0., 1., 3.});
    };
    Pull pull{.5, -.25, .125, name == "empty" ? 3 : 1};
    if (!dynamics) {
        Evaluate sim;
        configure(sim);
        if (name != "control")
            sim.on(evaluate::Phase::evaluate).add(std::move(pull), 100);
        sim.build();
        sim.run(f);
        write_state(f, "evaluate", lj, name, 0);
        return;
    }
    MD sim;
    configure(sim);
    sim.set_integrator(Verlet{.001});
    if (name != "control")
        sim.on(md::Phase::post_force).add(std::move(pull), 100);
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    for (int step = 0; step <= (lj ? 0 : 2); ++step) {
        const int count = step ? 1 : 0;
        if (sim.run(f, count) != count)
            throw std::runtime_error("Incomplete Verlet run");
        write_state(f, "md", lj, name, step);
    }
}
} // namespace

int main() {
    using namespace ATV;
    log_init({.console = false});
    report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    for (bool lj : {false, true})
        for (auto name : {"control", "empty", "pull"})
            for (bool dynamics : {false, true})
#ifdef ADDFORCE_CUDA
                replay<ATV::cuda::Evaluate, ATV::cuda::md::MD,
                       ATV::cuda::NeighborList, ATV::cuda::PairLJCut,
                       ATV::cuda::md::VelocityVerlet,
                       ATV::cuda::md::FixAddForce>(lj, name, dynamics);
#else
                replay<cpu::Evaluate, cpu::md::MD, cpu::md::NeighborList<>,
                       cpu::PairLJCut, cpu::md::VelocityVerlet,
                       cpu::md::FixAddForce>(lj, name, dynamics);
#endif
}
