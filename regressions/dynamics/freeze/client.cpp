/// @brief Frozen walls in reduced LJ units. See in.freeze for the atom IDs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/fix_freeze.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/fix_csvr.cuh"
#include "atomiverse/cuda/dynamics/fix_freeze.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif

namespace {
using namespace ATV;
constexpr int wall = 1;
constexpr double dt = .002;
constexpr double initial[][6] = {
    {5.75, 4.5, 5.25, 0, 0, 0},        {4.6, 4.1, 4.8, .13, -.07, .03},
    {4.2, 5.5, 4.1, -.08, .11, -.12},  {3, 3.75, 3.5, 0, 0, 0},
    {3.2, 4.2, 4.85, -.05, -.04, .09},
};

int row_of(const cpu::Frame& f, TagInt id) {
    const auto* tags = f.span(kAtom_tag).data();
    const auto row = std::find(tags, tags + f.nlocal(), id) - tags;
    if (row == f.nlocal())
        throw std::runtime_error("missing atom");
    return static_cast<int>(row);
}

void check_wall(const cpu::Frame& f) {
    for (TagInt id : {1, 4}) {
        const int i = row_of(f, id);
        const auto& ref = initial[id - 1];
        if (f.span(kAtom_x)[i] != ref[0] || f.span(kAtom_y)[i] != ref[1]
            || f.span(kAtom_z)[i] != ref[2] || f.span(kAtom_vx)[i] != 0
            || f.span(kAtom_vy)[i] != 0 || f.span(kAtom_vz)[i] != 0
            || f.span(kAtom_fx)[i] != 0 || f.span(kAtom_fy)[i] != 0
            || f.span(kAtom_fz)[i] != 0)
            throw std::runtime_error("wall projection failed");
    }
}

void write_state(const cpu::Frame& f, BigInt step, BigInt dof) {
    std::cout << "{\"freeze/" << step << "\":[";
    auto number = [](double value) {
        if (!std::isfinite(value))
            throw std::runtime_error("nonfinite freeze result");
        std::cout << value;
    };
    number(f.meta.get(kEnergy));
    std::cout << ',';
    number(f.meta.get(kKinetic));
    std::cout << ',';
    number(2 * f.meta.get(kKinetic) / dof);
    auto triples = [&](auto x, auto y, auto z) {
        for (TagInt id = 1; id <= 5; ++id) {
            const int row = row_of(f, id);
            for (auto key : {x, y, z}) {
                std::cout << ',';
                number(f.span(key)[row]);
            }
        }
    };
    triples(kAtom_x, kAtom_y, kAtom_z);
    triples(kAtom_vx, kAtom_vy, kAtom_vz);
    triples(kAtom_fx, kAtom_fy, kAtom_fz);
    for (double w : f.meta.get(kStress)) {
        std::cout << ',';
        number(w);
    }
    std::cout << "]}\n";
}

template <class Driver, class Neighbor, class Pair, class Verlet, class Freeze,
          class CSVR, class Langevin>
void run() {
    cpu::Frame f(5);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 5; ++i) {
        bool frozen = i == 0 || i == 3;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = frozen ? wall : 0;
        f.span(kAtom_mass)[i] = frozen ? 3.5 : 1.25;
        int j = 0;
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
            f.span(key)[i] = initial[i][j++];
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 5);
    auto configure = [](Driver& sim, int frozen_type = wall) {
        sim.set_units("lj");
        if constexpr (requires(Neighbor& n) { n.set_atom_sort(1); })
            sim.set_neighbor(
                Neighbor{2.5, .3, 1, 0, false}.set_atom_sort(1, 1.0));
        else
            sim.set_neighbor(Neighbor{2.5, .3});
        sim.set_evaluator(Pair{1., 1., 2.5});
        sim.set_integrator(Verlet{dt});
        sim.set_observer(Freeze{frozen_type});
        sim.set_thermo(1, {"pe", "ke", "temp", "press"});
    };

    // Inspect the published constraint counts without rescaling any velocities.
    CSVR all{1., 1., dt, 17};
    CSVR mobile{1., 1., dt, 18, {0}, md::TemperatureBias::None};
    Driver probe;
    configure(probe);
    probe.set_thermostat_ref(all);
    probe.set_thermostat_ref(mobile);
    probe.build();
    auto sample = f;
    probe.run(sample, 0);
    if (all.n_dof() != 6 || mobile.n_dof() != 6)
        throw std::runtime_error("incorrect frozen degrees of freedom");

    Driver sim;
    configure(sim);
    sim.build();
    BigInt previous = 0;
    for (BigInt step : {0, 1, 10, 100}) {
        const auto start = std::chrono::steady_clock::now();
        if (sim.run(f, step - previous) != step - previous)
            throw std::runtime_error("NVE stopped early");
        if (step == 100) {
            std::chrono::duration<double> elapsed =
                std::chrono::steady_clock::now() - start;
            std::cerr << "{\"steps\":90,\"t_s\":" << elapsed.count() << "}\n";
        }
        previous = step;
        check_wall(f);
        write_state(f, step, all.n_dof());
    }
    if constexpr (requires(Neighbor& n) { n.set_atom_sort(1); }) {
        if (f.span(kAtom_tag)[0] == 1)
            throw std::runtime_error("expected spatial reorder");
    }
    // Compare the same wall before projection, with and without setup noise.
    // A zero-step run leaves the input positions and velocities unchanged.
    constexpr int absent_type = 2;
    Driver bare;
    configure(bare, absent_type);
    bare.build();
    bare.run(sample, 0);
    auto noisy = sample;
    Driver kicks;
    configure(kicks, absent_type);
    kicks.set_thermostat(Langevin{1., 1., 1., dt, 19});
    kicks.build();
    kicks.run(noisy, 0);
    for (TagInt id : {1, 4}) {
        if (noisy.span(kAtom_fx)[row_of(noisy, id)]
            == sample.span(kAtom_fx)[row_of(sample, id)])
            throw std::runtime_error("missing Langevin wall kick");
    }
    Driver bath;
    configure(bath);
    bath.set_thermostat(Langevin{1., 1., 1., dt, 19});
    bath.build();
    bath.run(sample, 0);
    check_wall(sample);
    if (bath.run(sample, 1) != 1)
        throw std::runtime_error("Langevin stopped early");
    check_wall(sample);
}
} // namespace

int main(int argc, char** argv) try {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    const std::string_view backend = argc == 2 ? argv[1] : "";
    if (backend == "cpu")
        run<ATV::cpu::md::MD, ATV::cpu::md::NeighborList<>, ATV::cpu::PairLJCut,
            ATV::cpu::md::VelocityVerlet, ATV::cpu::md::FixFreeze,
            ATV::cpu::md::FixCSVR, ATV::cpu::md::FixLangevin>();
#ifdef __CUDACC__
    else if (backend == "cuda")
        run<ATV::cuda::md::MD, ATV::cuda::NeighborList, ATV::cuda::PairLJCut,
            ATV::cuda::md::VelocityVerlet, ATV::cuda::md::FixFreeze,
            ATV::cuda::md::FixCSVR, ATV::cuda::md::FixLangevin>();
#endif
    else
        throw std::invalid_argument(
            "Specify an available backend (cpu or cuda)");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
