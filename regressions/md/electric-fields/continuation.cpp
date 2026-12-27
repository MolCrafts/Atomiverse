/// Moving schedule edits after three steps of the LAMMPS electric field deck.
#include "field_deck.h"
#include <cmath>
#include <iomanip>
#include <numbers>

#include "atomiverse/core/log.h"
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

using Wave = backend::md::FixOscillatingEfield;

void replay(std::string_view name, md::Phase phase, std::string_view mode) {
    cpu::Frame f(3);
    prepare_ions(f, name);
    Wave field(.1, -.05, .2, .008, .001, .37);
    backend::md::VelocityVerlet verlet(.001);
    backend::md::MD sim;
    sim.set_units("metal");
#ifndef EFIELD_CUDA
    sim.set_neighbor(backend::md::NeighborList<>{3., .01});
#endif
    sim.set_integrator_ref(verlet);
    // Keep the force stage populated even while remounting a post-force bias.
    sim.set_evaluator(backend::md::FixEfield{0., 0., 0.});
    auto mount = [&] {
        if (phase == md::Phase::force)
            sim.set_evaluator_ref(field);
        else
            sim.on(phase).add_ref(field, 100);
    };
    mount();
    sim.build();
    auto run = [&](int steps) {
        if (sim.run(f, steps) != steps)
            throw std::runtime_error("Incomplete run");
    };
    if (mode == "continuous") {
        run(4);
        write_state(f, name, 4, mode, true);
        return;
    }
    run(3);
    if (mode == "remount")
        sim.unfix(field.name());
    if (mode == "retry") {
        field.period = 0.;
        try {
            run(1);
            throw std::runtime_error("Accepted zero period");
        } catch (const std::invalid_argument&) {
            field.period = .008;
        }
    }
    const bool all = name == "combined";
    if (all || name == "x")
        field.Ex0 = -.15;
    if (all || name == "y")
        field.Ey0 = .12;
    if (all || name == "z")
        field.Ez0 = -.07;
    if (all || name == "phase")
        field.phase = -.21;
    if (all || name == "period")
        field.period = .013;
    if (all || name == "dt")
        verlet = backend::md::VelocityVerlet{.002};
    if (mode == "remount")
        mount();
    if (mode == "split") {
        for (auto observation : {"boundary", "repeat"}) {
            run(0);
            write_state(f, name, 3, observation, true);
        }
    }

    // Save the tag-1 state by value before drift can reorder rows.
    auto i = ion_row(f, 1);
    const double x = f.span(kAtom_x)[i], v = f.span(kAtom_vx)[i];
    run(1);
    const double h = verlet.timestep();
    if (field.dt != h)
        throw std::runtime_error("Stale field timestep");
    const double kick =
        .5 * h * units::from_style("metal").velocity_impulse.scale() / 40.;
    auto field_x = [&](int n) {
        return field.Ex0
               * std::cos(2 * std::numbers::pi * n * h / field.period
                          + field.phase);
    };
    const double half = v + kick * field_x(3);
    i = ion_row(f, 1);
    if (!(std::abs(f.span(kAtom_x)[i] - (x + h * half)) <= 1e-12
          && std::abs(f.span(kAtom_vx)[i] - (half + kick * field_x(4)))
                 <= 1e-12))
        throw std::runtime_error("Wrong first-kick position or velocity");
    write_state(f, name, 4, mode, true);
}
} // namespace

int main() {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    for (auto phase : {md::Phase::force, md::Phase::post_force}) {
        for (auto name :
             {"x", "y", "z", "period", "phase", "dt", "combined", "unchanged"})
            for (auto mode : {"direct", "split", "remount"})
                replay(name, phase, mode);
        replay("combined", phase, "retry");
        replay("unchanged", phase, "continuous");
    }
}
