/// @brief Public force-free CSVR ramps and strong-coupling sampling.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/fix_csvr.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif

namespace {
using namespace ATV;
// Measure the returned velocities independently of the thermostat cache.
double kinetic(const cpu::Frame& f, bool group) {
    double mass = 0, sum = 0, p[3] = {};
    for (int i = 0; i < f.nlocal(); ++i) {
        if (group && f.span(kAtom_type)[i] != 2)
            continue;
        const double m = f.span(kAtom_mass)[i];
        mass += m;
        int axis = 0;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
            const double v = f.span(key)[i];
            sum += m * v * v;
            p[axis++] += m * v;
        }
    }
    if (group)
        for (double momentum : p)
            sum -= momentum * momentum / mass;
    if (!(sum > 0) || !std::isfinite(sum))
        throw std::runtime_error("invalid kinetic energy");
    return sum / 2;
}

template <class Driver, class Neighbor, class Pair, class Verlet, class CSVR>
void ramps() {
    constexpr double pairs[][3] = {
        {1, .3, -.1}, {.2, 1, .5}, {-.4, .6, 1}, {.7, -.8, .9}};
    constexpr double drift[] = {.5, -.25, .125};
    for (bool group : {false, true})
        for (bool cooling : {false, true})
            for (int seed = 50001; seed <= 50512; ++seed) {
                cpu::Frame f(16);
                f.box = cpu::Box::cubic(16);
                for (int i = 0; i < 16; ++i) {
                    f.span(kAtom_tag)[i] = i + 1;
                    f.span(kAtom_type)[i] = 1 + i / 8;
                    f.span(kAtom_mass)[i] = 1 + i / 8;
                    f.span(kAtom_x)[i] = 2 + 4 * (i / 4);
                    f.span(kAtom_y)[i] = 4 + 8 * ((i / 2) % 2);
                    f.span(kAtom_z)[i] = 4 + 8 * (i % 2);
                    int axis = 0;
                    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
                        f.span(key)[i] =
                            (i % 2 ? -1 : 1) * pairs[(i / 2) % 4][axis]
                            + (group && i >= 8 ? drift[axis] : 0);
                        ++axis;
                    }
                }
                auto configure = [&](Driver& sim) {
                    sim.set_units("lj");
                    sim.set_neighbor(Neighbor{2.5, .3});
                    sim.set_evaluator(Pair{0., 1., 2.5});
                    sim.set_integrator(Verlet{.002});
                    CSVR bath(cooling ? 2. : .5, .01, .002, seed,
                              group ? std::vector<int>{2} : std::vector<int>{},
                              group ? md::TemperatureBias::Com
                                    : md::TemperatureBias::None);
                    bath.set_T_stop(cooling ? .5 : 2.).set_run_span(0, 16);
                    sim.set_thermostat(std::move(bath));
                    sim.build();
                };
                cpu::Frame whole = f;
                Driver split, single;
                configure(split);
                configure(single);
                const double initial = kinetic(f, group);
                if (split.run(f, 7) != 7 || split.run(f, 1) != 1)
                    throw std::runtime_error("short first half");
                const double middle = kinetic(f, group);
                if (split.run(f, 9) != 9 || single.run(whole, 17) != 17)
                    throw std::runtime_error("short ramp");
                const double final = kinetic(f, group);
                if (std::abs(final - kinetic(whole, group)) > 1e-9 * final)
                    throw std::runtime_error("split mismatch");
                std::cout << group << ' ' << cooling << ' ' << seed << ' '
                          << initial << ' ' << middle << ' ' << final << '\n';
            }
}

void strong() {
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(100.);
    constexpr double v[][3] = {
        {.3, -.2, .1}, {-.1, .4, -.3}, {1.2, .1, -.2}, {.3, -.3, .6}};
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1 + i / 2;
        f.span(kAtom_mass)[i] = 1 + i;
        f.span(kAtom_x)[i] = 10 + i * 10;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 10;
        f.span(kAtom_vx)[i] = v[i][0];
        f.span(kAtom_vy)[i] = v[i][1];
        f.span(kAtom_vz)[i] = v[i][2];
    }
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(cpu::md::NeighborList<>{2.5, .3});
    sim.set_evaluator(cpu::PairLJCut{0., 1., 2.5});
    sim.set_integrator(cpu::md::VelocityVerlet{1.});
    sim.set_thermostat(
        cpu::md::FixCSVR{.8, .1, 1., 99u, {2}, md::TemperatureBias::Com});
    sim.build();
    double first = 0, second = 0;
    for (int i = 0; i < 40000; ++i) {
        if (sim.run(f, 1) != 1)
            throw std::runtime_error("early stop");
        const double k = kinetic(f, true);
        first += k;
        second += k * k;
    }
    const double mean = first / 40000, variance = second / 40000 - mean * mean;
    std::cerr << "strong mean " << mean << " variance " << variance << '\n';
    if (std::abs(mean - 1.2) > .03 * 1.2
        || std::abs(variance - .96) > .08 * .96)
        throw std::runtime_error("strong coupling moments");
}
} // namespace
int main(int argc, char** argv) try {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    const std::string_view backend = argc == 2 ? argv[1] : "";
    if (backend == "strong")
        strong();
    else if (backend == "cpu")
        ramps<ATV::cpu::md::MD, ATV::cpu::md::NeighborList<>,
              ATV::cpu::PairLJCut, ATV::cpu::md::VelocityVerlet,
              ATV::cpu::md::FixCSVR>();
#ifdef __CUDACC__
    else if (backend == "cuda")
        ramps<ATV::cuda::md::MD, ATV::cuda::NeighborList, ATV::cuda::PairLJCut,
              ATV::cuda::md::VelocityVerlet, ATV::cuda::md::FixCSVR>();
#endif
    else
        throw std::invalid_argument(
            "Specify an available backend (cpu or cuda)");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
