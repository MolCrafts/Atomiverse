/// @brief Complete SLLOD prefixes for comparison with the ID-sorted LAMMPS dump.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nvt_sllod.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/nvt_sllod.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif

namespace {
using namespace ATV;

struct Case {
    const char* name;
    double xy, dt, rate;
    int length;
    double x, y;
};

template <class Driver, class Neighbor, class Pair, class Integrator>
void run(const Case& c, BigInt steps, bool shifted, bool check) {
    cpu::Frame f(3);
    auto cell = Mat3::diagonal(10., 9., 8.);
    cell(0, 1) = c.xy;
    f.box = cpu::Box(cell);
    const double x[] = {c.x, 4.3, 3.12}, y[] = {c.y, .95, 1.27},
                 z[] = {3., 3.55, 3.21};
    const double vx[] = {.17, -.21, .32}, vy[] = {.6, -.31, .27},
                 vz[] = {-.23, .11, .18};
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = y[i];
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_vx)[i] = vx[i];
        f.span(kAtom_vy)[i] = vy[i];
        f.span(kAtom_vz)[i] = vz[i];
    }
    f.span(kAtom_image)(1, 1) = 1;
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    Integrator bath{1., .1, c.dt, c.rate, md::kFlowXY, c.length};
    std::optional<cpu::md::NeighborList<>> neighbors;
    Driver sim;
    sim.set_units("lj");
    if constexpr (std::is_same_v<Driver, cpu::md::MD>) {
        sim.set_neighbor_ref(neighbors.emplace(2.5, .3, 1, 0, check));
        sim.set_evaluator(Pair{1., 1., 2.5}.set_energy_shift(shifted));
    } else {
        sim.set_neighbor(Neighbor{2.5, .3});
        sim.set_evaluator(Pair{1., 1., 2.5});
    }
    sim.set_integrator_ref(bath);
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    if (sim.run(f, steps) != steps)
        throw std::runtime_error("short SLLOD run");
    const auto chain = bath.thermostat_chain();
    const auto& h = f.box.cell();
    std::cout << "{\"case\":\"" << c.name << "\",\"step\":" << steps
              << ",\"shift\":" << shifted << ",\"check\":" << check;
    if (neighbors)
        std::cout << ",\"rebuilds\":" << neighbors->n_rebuilds();
    std::cout << ",\"box\":[" << h(0, 0) << ',' << h(1, 1) << ',' << h(2, 2)
              << ',' << h(0, 1) << ',' << h(0, 2) << ',' << h(1, 2)
              << "],\"pe\":" << f.meta.get(kEnergy) << ",\"virial\":[";
    const auto& virial = f.meta.get(kStress);
    for (int i = 0; i < 6; i++)
        std::cout << (i ? "," : "") << virial[i];
    std::cout << "],\"chain\":[";
    for (int i = 0; i < c.length; i++)
        std::cout << (i ? "," : "") << chain.eta.at(i);
    for (double v : chain.eta_dot)
        std::cout << ',' << v;
    std::cout << "],\"atoms\":[";
    const auto* tags = f.span(kAtom_tag).data();
    for (int tag = 1; tag <= 3; tag++) {
        const auto i = std::find(tags, tags + 3, tag) - tags;
        if (i == 3)
            throw std::runtime_error("missing SLLOD tag");
        std::cout << (tag == 1 ? "[" : ",[") << tag;
        for (int d = 0; d < 3; ++d)
            std::cout << ',' << f.span(kAtom_image)(i, d);
        std::cout << ',' << f.span(kAtom_x)[i] << ',' << f.span(kAtom_y)[i]
                  << ',' << f.span(kAtom_z)[i] << ',' << f.span(kAtom_vx)[i]
                  << ',' << f.span(kAtom_vy)[i] << ',' << f.span(kAtom_vz)[i]
                  << ',' << f.span(kAtom_fx)[i] << ',' << f.span(kAtom_fy)[i]
                  << ',' << f.span(kAtom_fz)[i] << ']';
    }
    std::cout << "]}\n";
}
} // namespace
int main(int argc, char** argv) {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    const std::string_view backend = argc == 2 ? argv[1] : "";
    for (const Case& c :
         {Case{"forward", 4.955, .002, 1, 1, 8.55, 8.998},
          Case{"reverse", -4.955, .002, -1, 3, -1.36, 8.998},
          Case{"adjacent", 4.955, .002, 1, 1, 8.55, 8.997},
          Case{"tie", 5 - 18. / 512, 1. / 512, 1, 3, 8.55, 8.998},
          Case{"coincident", 4.955, .002, 1, 1, 8.55, 8.996}}) {
        for (int step = 0; step <= 7; ++step) {
            if (backend == "cpu") {
                for (bool shift : {false, true})
                    run<cpu::md::MD, cpu::md::NeighborList<>, cpu::PairLJCut,
                        cpu::md::NvtSllod>(c, step, shift, false);
                run<cpu::md::MD, cpu::md::NeighborList<>, cpu::PairLJCut,
                    cpu::md::NvtSllod>(c, step, true, true);
            }
#ifdef __CUDACC__
            else if (backend == "cuda")
                run<ATV::cuda::md::MD, ATV::cuda::NeighborList,
                    ATV::cuda::PairLJCut, ATV::cuda::md::NvtSllod>(c, step,
                                                                   true, true);
#endif
            else
                throw std::invalid_argument("specify cpu or cuda");
        }
    }
}
