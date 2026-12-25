/// Public MD replay of tools/lammps_oracle/inputs/efield/in.efield.
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef EFIELD_CUDA
#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/fix_oscillating_efield.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#else
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif

namespace {
using namespace ATV;
#ifdef EFIELD_CUDA
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

// LAMMPS with no fix nve holds coordinates fixed and supplies no MD clock.
class Stationary final : public backend::Integrator {
  public:
    std::string name() const override { return "stationary"; }
    void launch(const backend::LaunchContext&) override {}
};

void write_state(const cpu::Frame& f, std::string_view name, int step,
                 std::string_view observation) {
    std::cout << R"({"case":")" << name << '/' << step << R"(","field":)"
              << f.meta.get(kEnergy) << R"(,"observation":")" << observation
              << '"' << R"(,"pe":)" << f.meta.get(kEnergy);
    const auto* tags = f.span(kAtom_tag).data();
    for (auto key : {"force", "position", "image"}) {
        std::cout << ",\"" << key << "\":[";
        for (TagInt tag = 1; tag <= 3; ++tag) {
            const std::size_t row =
                std::find(tags, tags + f.nlocal(), tag) - tags;
            if (row == f.nlocal())
                throw std::runtime_error("Missing atom");
            if (tag > 1)
                std::cout << ',';
            if (std::string_view(key) == "force")
                std::cout << f.span(kAtom_fx)[row] << ','
                          << f.span(kAtom_fy)[row] << ','
                          << f.span(kAtom_fz)[row];
            else if (std::string_view(key) == "position")
                std::cout << f.span(kAtom_x)[row] << ',' << f.span(kAtom_y)[row]
                          << ',' << f.span(kAtom_z)[row];
            else {
                auto image = f.span(kAtom_image);
                std::cout << int(image(row, 0)) << ',' << int(image(row, 1))
                          << ',' << int(image(row, 2));
            }
        }
        std::cout << ']';
    }
    std::cout << R"(,"virial":[)";
    for (int k = 0; k < 6; ++k)
        std::cout << (k ? "," : "") << f.meta.get(kStress)[k];
    std::cout << "]}\n";
}

void replay(std::string_view name, bool continuous = false) {
    cpu::Frame f(3);
    f.box = cpu::Box::orthorhombic(16, 18, 20);
    if (name == "tilt") {
        auto h = f.box.cell();
        h(0, 1) = 1.;
        h(0, 2) = -.875;
        h(1, 2) = .5;
        f.box.set_cell(h);
    }
    constexpr int images[][3] = {{2, -2, 1}, {-1, 1, -2}, {0, 0, 0}};
    constexpr double x[] = {15.99, .01, 8}, y[] = {4, 12, 9}, z[] = {5, 15, 10};
    constexpr double vx[] = {20, -20, 0}, vy[] = {1, 2, 0}, vz[] = {-2, 1, 0};
    constexpr double charge[] = {1, -.5, 0};
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 40;
        f.span(kAtom_charge)[i] = charge[i];
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = y[i];
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_vx)[i] = vx[i];
        f.span(kAtom_vy)[i] = vy[i];
        f.span(kAtom_vz)[i] = vz[i];
        for (int k = 0; k < 3; ++k)
            f.span(kAtom_image)(i, k) = images[i][k];
    }
    const bool dc = name == "static" || name == "static-real" || name == "tilt";
    const double scale =
        name == "reverse" ? -1.
        : name.ends_with("real")
            ? 23.060549 / units::from_style("real").electric_field(1.)
            : 1.;
    backend::md::FixEfield fixed(.1 * scale, -.05 * scale, .2 * scale);
    backend::md::FixOscillatingEfield wave(
        .1 * scale, -.05 * scale, .2 * scale, name == "limit" ? .001 : .008,
        name == "change" ? .001 : .007, name == "limit" ? 0. : .37);
    backend::md::MD sim;
    sim.set_units(name.ends_with("real") ? "real" : "metal");
#ifndef EFIELD_CUDA
    sim.set_neighbor(backend::md::NeighborList<>{3., .01});
#endif
    if (name == "change") {
        // Keep a zero force source while replacing the only active field.
        sim.set_evaluator(backend::md::FixEfield{0., 0., 0.});
        sim.on(md::Phase::initial_integrate).add(Stationary{});
    } else
        sim.set_integrator(backend::md::VelocityVerlet{.001});
    if (dc)
        sim.set_evaluator_ref(fixed);
    else if (continuous || name == "reverse")
        sim.on(md::Phase::post_force).add_ref(wave, 100);
    else
        sim.set_evaluator_ref(wave);
    sim.build();
    int previous = 0;
    for (int step : {0, 1, 2, 4, 8, 17}) {
        if (continuous && step != 17)
            continue;
        if (sim.run(f, step - previous) != step - previous)
            throw std::runtime_error("Incomplete run");
        write_state(f, name, step, continuous ? "continuous" : "split");
        if (name == "tilt" || (step == 2 && name != "ac"))
            break;
        if (name == "change" && step == 1) {
            // Remount at the boundary so the first half-kick uses the new clock.
            sim.unfix(wave.name());
            wave.set_timestep(.002);
            sim.set_evaluator_ref(wave);
        }
        if (step == 1) {
            sim.run(f, 0);
            write_state(f, name == "change" ? "updated" : name, step, "repeat");
        }
        previous = step;
    }
}
void benchmark() {
    constexpr int n = 32768;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(128.);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 40;
        f.span(kAtom_charge)[i] = i % 2 ? -1. : 1.;
        f.span(kAtom_x)[i] = 2 + 4 * (i % 32);
        f.span(kAtom_y)[i] = 2 + 4 * ((i / 32) % 32);
        f.span(kAtom_z)[i] = 2 + 4 * (i / 1024);
    }
    backend::md::MD sim;
    sim.set_units("metal");
#ifndef EFIELD_CUDA
    sim.set_neighbor(backend::md::NeighborList<>{3., .5});
#endif
    sim.set_integrator(backend::md::VelocityVerlet{.001});
    sim.set_evaluator(
        backend::md::FixOscillatingEfield{.1, -.05, .2, .008, .001, .37});
    sim.build();
    sim.run(f, 20);
    const auto start = std::chrono::steady_clock::now();
    if (sim.run(f, 200) != 200)
        throw std::runtime_error("Incomplete benchmark");
    std::cout << R"({"atoms":32768,"steps":200,"seconds":)"
              << std::chrono::duration<double>(std::chrono::steady_clock::now()
                                               - start)
                     .count()
              << "}\n";
}
} // namespace

int main(int argc, char** argv) {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    if (argc == 2 && std::string_view(argv[1]) == "bench") {
        benchmark();
        return 0;
    }
    for (auto name : {"ac", "reverse", "limit", "change", "static", "tilt",
                      "real", "static-real"})
        replay(name);
    replay("ac", true);
}
