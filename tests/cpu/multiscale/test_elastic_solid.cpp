/// @file tests/cpu/multiscale/test_elastic_solid.cpp
/// @brief Unit tests of `cpu::ElasticSolid` (cpu/multiscale/elastic_solid.h):
///        accelerations against the gradient of the energy, one hand-solved
///        step, and refused input.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "solid_helpers.h"

using namespace ATV;
using namespace solid_test;
using cpu::ElasticSolid;

namespace {

constexpr double kDensity = 2;

/// EA / L = 4 and node mass ρ L / 2 = 2 on the mesh of `bar_with_atom`.
std::unique_ptr<ElasticSolid> bar(double timestep) {
    auto solid = std::make_unique<ElasticSolid>(kDensity);
    solid->set_element(std::make_shared<cpu::fem::LinearSegment>());
    solid->set_weak_form(std::make_shared<cpu::fem::AxialBar>(8));
    solid->set_timestep(timestep);
    return solid;
}

double energy(ElasticSolid& solid, cpu::Context& context, cpu::Frame& frame) {
    launch(solid, context, frame, Phase::force);
    return solid.last_energy();
}

} // namespace

TEST(ElasticSolid, SettersRejectUnusableParts) {
    EXPECT_THROW(ElasticSolid(0), std::invalid_argument);
    ElasticSolid solid(1);
    EXPECT_THROW(solid.set_element(nullptr), std::invalid_argument);
    EXPECT_THROW(solid.set_weak_form(nullptr), std::invalid_argument);
    EXPECT_THROW(solid.set_timestep(0), std::invalid_argument);
}

TEST(ElasticSolid, LaunchKicksNodesAlongMinusEnergyGradient) {
    auto frame = cube_with_atoms();
    constexpr double dt = 1e-3, h = 1e-4, pull = 0.7;
    ElasticSolid solid(kDensity);
    solid.set_element(std::make_shared<cpu::fem::QuadraticTetrahedron>());
    solid.set_weak_form(std::make_shared<cpu::fem::Elasticity>(10, 0.25));
    solid.set_timestep(dt);
    cpu::Context context;
    solid.build({context, frame});
    launch(solid, context, frame, Phase::force);
    // Ties may be evaluated after the solid within the same phase.
    frame.span(cpu::kNodeTieForce[1])[13] = pull;
    launch(solid, context, frame, Phase::final_integrate);
    // The mass is that of a mesh without atoms, checked in test_assembly.
    const auto mass = cpu::fem::lumped_mass(
        frame, cpu::fem::QuadraticTetrahedron{}, kDensity);
    for (const int n : {0, 5, 13, 26})
        for (int d = 0; d < 3; ++d) {
            auto& u = frame.span(cpu::fem::Elasticity::kUnknowns[d].value)[n];
            const double start = u;
            u = start + h;
            const double up = energy(solid, context, frame);
            u = start - h;
            const double down = energy(solid, context, frame);
            u = start;
            const double tied = n == 13 && d == 1 ? pull : 0;
            EXPECT_NEAR(frame.span(cpu::kNodeVelocity[d])[n] * mass[n]
                            / (0.5 * dt),
                        tied - (up - down) / (2 * h), 1e-8);
        }
}

TEST(ElasticSolid, LaunchTakesOneVerletStepOfABar) {
    // The free node is loaded with 0.5 and pulled by the ties with 0.3.
    constexpr double dt = 0.1;
    auto frame = bar_with_atom();
    frame.span(cpu::fem::AxialBar::kUnknowns[0].load)[0] = 0.5;
    frame.span(cpu::kNodeTieForce[0])[0] = 0.3;
    const auto solid = bar(dt);
    cpu::Context context;
    solid->build({context, frame});
    EXPECT_EQ(energy(*solid, context, frame), 0);
    launch(*solid, context, frame, Phase::initial_integrate);
    const double v = 0.05 * (0.3 + 0.5) / 2, u = dt * v;
    const auto velocity = frame.span(cpu::kNodeVelocity[0]);
    const auto value = frame.span(cpu::fem::AxialBar::kUnknowns[0].value);
    EXPECT_NEAR(velocity[0], v, 1e-15);
    EXPECT_NEAR(value[0], u, 1e-15);
    EXPECT_NEAR(energy(*solid, context, frame), 2 * u * u - 0.5 * u, 1e-15);
    launch(*solid, context, frame, Phase::final_integrate);
    const double after = v + 0.05 * (0.3 - 4 * u + 0.5) / 2;
    EXPECT_NEAR(velocity[0], after, 1e-15);
    EXPECT_NEAR(solid->last_kinetic_energy(), 0.5 * 2 * after * after, 1e-15);
    EXPECT_EQ(value[1], 0); // held
}

TEST(ElasticSolid, BuildRequiresEveryPart) {
    ElasticSolid bare(1);
    expect_rejects<std::logic_error>("set_element", bare, bar_with_atom());
    bare.set_element(std::make_shared<cpu::fem::LinearSegment>());
    bare.set_weak_form(std::make_shared<cpu::fem::AxialBar>(1));
    expect_rejects<std::logic_error>("integrator", bare, bar_with_atom());
}

TEST(ElasticSolid, BuildRejectsUnstableTimestep) {
    // The free node oscillates with ω² = 4 / 2, so the limit is 2 / ω.
    const double limit = std::sqrt(2.0);
    expect_rejects<std::invalid_argument>("unstable", *bar(1.001 * limit),
                                          bar_with_atom());
    auto frame = bar_with_atom();
    cpu::Context context;
    EXPECT_NO_THROW(bar(0.999 * limit)->build({context, frame}));
}

TEST(ElasticSolid, BuildRejectsOtherUnknowns) {
    ElasticSolid solid(1);
    solid.set_element(std::make_shared<cpu::fem::LinearSegment>());
    solid.set_weak_form(std::make_shared<cpu::fem::Conduction>(1));
    solid.set_timestep(0.1);
    expect_rejects<std::invalid_argument>("not a displacement", solid,
                                          bar_with_atom());
}
