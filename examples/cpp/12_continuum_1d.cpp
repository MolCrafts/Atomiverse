/// @file examples/cpp/12_continuum_1d.cpp
/// @brief A chain of atoms tied to an elastic bar, against the exact motion.
///
/// One concept: `cpu::ContinuumTie` couples molecular dynamics to a
/// finite-element solid held by the same Frame. The parameters make the
/// joined system a uniform chain,
///
///   atom 0 – atom 1 – … – atom N-1 ~ bar node – wall
///
/// with unit masses (half at the free end) and unit springs throughout, the
/// tie (~) being one of them. Its lowest mode, cos(q j), is flat at the
/// free end, zero at the wall and runs through the junction. Velocity Verlet
/// carries a mode of frequency ω exactly, at the frequency
/// 2/dt asin(ω dt / 2), so every position is known in closed form.
///
/// Exits nonzero if an atom or the bar leaves that solution.
///
/// Build:  -DATV_BUILD_EXAMPLES=ON, target `12_continuum_1d`
/// Units: reduced (LJ).

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

using namespace ATV;
namespace fem = cpu::fem;

namespace {

constexpr int kAtoms = 9;
constexpr double kOrigin = 10; // position of atom 0
constexpr double kEnd = kOrigin + kAtoms - 1;
constexpr double kBar = 2; // length of the bar
constexpr double kAmplitude = 0.01;

void insert(cpu::Block& block, std::initializer_list<const char*> keys,
            ColDType dtype) {
    for (const char* key : keys)
        block.insert(key, {.dtype = dtype});
}

/// The atoms, one segment from the last atom to the wall, and the tie.
cpu::Frame make_frame(double q) {
    cpu::Frame frame(kAtoms);
    frame.box = cpu::Box::cubic(40);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, kAtoms);
    for (int j = 0; j < kAtoms; ++j) {
        frame.span(kAtom_x)[j] = kOrigin + j + kAmplitude * std::cos(q * j);
        frame.span(kAtom_y)[j] = frame.span(kAtom_z)[j] = 20;
        frame.span(kAtom_mass)[j] = j == 0 ? 0.5 : 1;
        frame.span(kAtom_type)[j] = 0;
        if (j > 0)
            frame.add_bond(j - 1, j, 0);
    }

    frame.blocks.emplace("nodes", cpu::Block(2));
    auto& nodes = frame.block("nodes");
    insert(nodes, {"x", "y", "z", "ux", "ux_load", "vx", "fx"}, ColDType::Acc);
    insert(nodes, {"ux_held"}, ColDType::Int);
    const auto& ux = fem::AxialBar::kUnknowns[0];
    for (int n = 0; n < 2; ++n) {
        frame.span(fem::kNodePosition[0])[n] = kEnd + n * kBar;
        frame.span(fem::kNodePosition[1])[n] = 20;
        frame.span(fem::kNodePosition[2])[n] = 20;
        frame.span(ux.held)[n] = n;
    }
    frame.span(ux.value)[0] = kAmplitude * std::cos(q * kAtoms);

    frame.blocks.emplace("elements", cpu::Block(1));
    frame.block("elements")
        .insert("nodes", {.dtype = ColDType::Int, .cols = 2});
    frame.span(fem::kElementNodes)(0, 1) = 1;

    cpu::add_ties(frame, fem::LinearSegment{},
                  std::array<TagInt, 1>{kAtoms - 1},
                  std::array{Vec3(kEnd, 20, 20)});
    return frame;
}

} // namespace

int main() {
    const double q = std::numbers::pi / (2 * (kAtoms + 1));
    const double omega = 2 * std::sin(q / 2), dt = 0.1;
    const double verlet = 2 / dt * std::asin(omega * dt / 2);
    cpu::Frame frame = make_frame(q);

    // Node mass ρ L / 2 = 1 and bar stiffness EA / L = 1.
    cpu::ContinuumTie tie{/*stiffness=*/1};
    cpu::ElasticSolid solid{/*density=*/2 / kBar};
    solid.set_element(std::make_shared<fem::LinearSegment>());
    solid.set_weak_form(std::make_shared<fem::AxialBar>(kBar));

    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_evaluator(cpu::BondHarmonic{{0.5}, {1.0}}); // K (r - r0)²
    sim.set_integrator(cpu::md::VelocityVerlet{dt});
    for (auto phase : {md::Phase::initial_integrate, md::Phase::force,
                       md::Phase::final_integrate})
        sim.on(phase).add_ref(solid);
    sim.on(md::Phase::force).add_ref(tie);
    sim.enable_profiling(ProfileLevel::off);
    sim.build();

    constexpr int kSteps = 100, kSamples = 20;
    double error = 0;
    for (int sample = 1; sample <= kSamples; ++sample) {
        sim.run(frame, kSteps);
        const double now = kAmplitude * std::cos(verlet * dt * kSteps * sample);
        for (int i = 0; i < kAtoms; ++i) {
            const auto j = static_cast<double>(frame.span(kAtom_tag)[i]);
            error = std::max(error, std::abs(frame.span(kAtom_x)[i] - kOrigin
                                             - j - now * std::cos(q * j)));
        }
        const double end = frame.span(fem::AxialBar::kUnknowns[0].value)[0];
        error = std::max(error, std::abs(end - now * std::cos(q * kAtoms)));
    }
    std::cout << "largest error / amplitude over "
              << kSteps * kSamples * dt * omega / (2 * std::numbers::pi)
              << " periods: " << error / kAmplitude << '\n';
    return error < 1e-9 * kAmplitude ? 0 : 1;
}
