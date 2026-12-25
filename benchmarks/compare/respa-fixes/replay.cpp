// Public rRESPA replay. See regressions/md/respa-fixes/REFERENCE.md.
#include <chrono>
#include <cstdio>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

namespace {

void sample(cpu::Frame& f, int step, bool ramp) {
    std::vector<int> rows(f.nlocal(), -1);
    for (int i = 0; i < f.nlocal(); ++i)
        rows.at(f.span(kAtom_tag)[i]) = i;
    std::printf("{\"step\":%d", step);
    if (!ramp) {
        std::printf(",\"energy\":%.17g,\"stress\":[", f.meta.get(kEnergy));
        for (int i = 0; i < 6; ++i)
            std::printf("%s%.17g", i ? "," : "", f.meta.get(kStress)[i]);
        std::printf("]");
    }
    auto vectors = [&](const char* key, auto x, auto y, auto z) {
        std::printf(",\"%s\":[", key);
        for (int i : rows) {
            if (i < 0)
                throw std::runtime_error("missing atom tag");
            std::printf("%s%.17g,%.17g,%.17g", i == rows.front() ? "" : ",",
                        f.span(x)[i], f.span(y)[i], f.span(z)[i]);
        }
        std::printf("]");
    };
    vectors("x", kAtom_x, kAtom_y, kAtom_z);
    vectors("v", kAtom_vx, kAtom_vy, kAtom_vz);
    vectors("f", kAtom_fx, kAtom_fy, kAtom_fz);
    std::puts("}");
}

void trajectory(const std::vector<int>& loops, bool drag, bool field, int seed,
                std::initializer_list<int> steps) {
    const bool timing = steps.size() == 0;
    const bool ramp = seed != 0;
    int cells = timing ? 12 : 1;
    cpu::Frame f(ramp ? 4096 : 4 * cells * cells * cells);
    f.box = cpu::Box::cubic(ramp ? 16 : 24 * cells);
    constexpr double atoms[][7] = {{6, 6, 6, .001, .002, -.003, .2},
                                   {7.2, 6.4, 6.5, .004, -.006, -.002, .3},
                                   {9.8, 8.1, 8.4, -.002, .003, .001, -.5},
                                   {8.6, 5.4, 10.2, .002, -.003, .004, .1}};
    for (int i = 0; i < f.nlocal(); ++i) {
        const auto& a = atoms[i % 4];
        int cell = i / 4;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = ramp ? 1 : (i % 4 < 2 ? 12 : 16);
        f.span(kAtom_charge)[i] = ramp ? 0 : a[6];
        f.span(kAtom_x)[i] = ramp ? .5 + i % 16 : a[0] + 24 * (cell % cells);
        f.span(kAtom_y)[i] =
            ramp ? .5 + i / 16 % 16 : a[1] + 24 * (cell / cells % cells);
        f.span(kAtom_z)[i] =
            ramp ? .5 + i / 256 : a[2] + 24 * (cell / cells / cells);
        f.span(kAtom_vx)[i] = ramp ? 0 : a[3];
        f.span(kAtom_vy)[i] = ramp ? 0 : a[4];
        f.span(kAtom_vz)[i] = ramp ? 0 : a[5];
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    backend::md::MD driver;
    driver.enable_profiling(ProfileLevel::off);
    driver.set_units(ramp ? "lj" : "real");
    driver.set_integrator(backend::md::VelocityVerlet{ramp ? .004 : .5});
    driver.set_respa(md::Respa(loops).set_level(md::RespaTerm::pair, 2));
    if (!ramp) {
        for (int i = 0; i < f.nlocal(); i += 4)
            f.add_bond(i, i + 1, 0);
        f.build_special_list();
        driver.set_neighbor(List{8., 1.});
        driver.set_evaluator(backend::BondHarmonic{{60.}, {1.25}});
        driver.set_evaluator(
            backend::PairLJCut{.15, 3.4, 8.}.set_special_bonds(0, 1, 1));
        if (!timing)
            driver.set_thermo(1, {"pe", "press"});
    }
    if (field) {
        const double scale =
            23.060549 / units::from_style("real").electric_field.scale();
        driver.set_evaluator(
            backend::md::FixEfield{.3 * scale, -.1 * scale, .2 * scale});
    }
    if (drag) {
        backend::md::FixLangevin thermostat{
            ramp ? 1. : 0., ramp ? 3. : 0., ramp ? 1. : 20., .5,
            static_cast<unsigned>(seed ? seed : 1327)};
        thermostat.set_run_span(0, 12);
        driver.set_thermostat(std::move(thermostat));
    }
    driver.build();
    if (timing) {
        driver.run(f, 10);
        auto start = std::chrono::steady_clock::now();
        driver.run(f, 100);
        std::printf("{\"atoms\":%d,\"steps_per_second\":%.9g}\n", f.nlocal(),
                    100
                        / std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - start)
                              .count());
        return;
    }
    int previous = 0;
    for (int step : steps) {
        if (driver.run(f, step - previous) != step - previous)
            throw std::runtime_error("early stop");
        sample(f, step, ramp);
        previous = step;
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "time") {
        trajectory({4}, true, true, 0, {});
        return 0;
    }
    const std::vector<int> schedules[] = {{4}, {2, 3}};
    const auto uninterrupted = {12};
    const auto chunked = {3, 7, 12};
    for (const auto& loops : schedules) {
        for (bool drag : {false, true})
            for (bool field : {false, true})
                for (auto steps : {std::initializer_list<int>{0, 1, 3, 7, 12},
                                   uninterrupted, chunked})
                    trajectory(loops, drag, field, 0, steps);
    }
    for (const auto& loops : schedules)
        for (int seed = 23456; seed < 23464; ++seed)
            for (auto steps : {std::initializer_list<int>{0, 1, 2, 12},
                               uninterrupted, chunked})
                trajectory(loops, true, false, seed, steps);
    for (const auto& loops : schedules)
        trajectory(loops, true, false, 23456,
                   {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
}
