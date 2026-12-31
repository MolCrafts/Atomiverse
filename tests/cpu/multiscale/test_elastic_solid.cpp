/// @file tests/cpu/multiscale/test_elastic_solid.cpp
/// @brief Unit tests of `cpu::ElasticSolid` (cpu/multiscale/elastic_solid.h):
///        accelerations against the gradient of the energy, the stress against
///        its strain derivative, one hand-solved step, and refused input.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "solid_helpers.h"

using namespace ATV;
using namespace solid_test;
using cpu::ElasticSolid;

namespace
{

constexpr double kDensity = 2;

/// EA / L = 4 and node mass ρ L / 2 = 2 on the mesh of `bar_with_atom`.
std::unique_ptr<ElasticSolid> bar(double timestep)
{
    auto solid = std::make_unique<ElasticSolid>(kDensity);
    solid->set_element(std::make_shared<cpu::fem::LinearSegment>());
    solid->set_weak_form(std::make_shared<cpu::fem::AxialBar>(8));
    solid->set_timestep(timestep);
    return solid;
}

double energy(ElasticSolid& solid, cpu::Context& context, cpu::Frame& frame)
{
    launch(solid, context, frame, Phase::force);
    return solid.last_energy();
}

} // namespace

TEST(ElasticSolid, SettersRejectUnusableParts)
{
    EXPECT_THROW(ElasticSolid(0), std::invalid_argument);
    ElasticSolid solid(1);
    EXPECT_THROW(solid.set_element(nullptr), std::invalid_argument);
    EXPECT_THROW(solid.set_weak_form(nullptr), std::invalid_argument);
    EXPECT_THROW(solid.set_timestep(0), std::invalid_argument);
}

TEST(ElasticSolid, LaunchKicksNodesAlongMinusEnergyGradient)
{
    auto frame = cube_with_atoms();
    constexpr double dt = 1e-3;
    constexpr double h = 1e-4;
    constexpr double pull = 0.7;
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
    const auto mass = cpu::fem::lumped_mass(frame, cpu::fem::QuadraticTetrahedron{}, kDensity);
    for (const int n : {0, 5, 13, 26})
    {
        for (int d = 0; d < 3; ++d)
        {
            auto& u = frame.span(cpu::fem::Elasticity::kUnknowns[d].value)[n];
            const double start = u;
            u = start + h;
            const double up = energy(solid, context, frame);
            u = start - h;
            const double down = energy(solid, context, frame);
            u = start;
            const double tied = n == 13 && d == 1 ? pull : 0;
            EXPECT_NEAR(frame.span(cpu::kNodeVelocity[d])[n] * mass[n] / (0.5 * dt), tied - (up - down) / (2 * h),
                        1e-8);
        }
    }
}

TEST(ElasticSolid, LaunchTakesOneVerletStepOfABar)
{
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
    const double v = 0.05 * (0.3 + 0.5) / 2;
    const double u = dt * v;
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

TEST(ElasticSolid, LaunchStressIsMinusTheStrainDerivative)
{
    // The solid follows a strained box itself. The loads are not part of the
    // stress, and one node is held.
    auto start = cube_with_atoms();
    start.span(cpu::fem::Elasticity::kUnknowns[0].held)[3] = 1;
    for (int n = 0; n < start.block("nodes").rows(); ++n)
    {
        for (int d = 0; d < 3; ++d)
            start.span(cpu::kNodeVelocity[d])[n] = 0.3 * std::cos(n - d);
    }
    const auto mass = cpu::fem::lumped_mass(start, cpu::fem::QuadraticTetrahedron{}, kDensity);
    cpu::Context context;
    context.exec.initializing_forces = true;
    const auto energy_after = [&](const Mat3& map, cpu::Frame& frame) {
        ElasticSolid solid(kDensity);
        solid.set_element(std::make_shared<cpu::fem::QuadraticTetrahedron>());
        solid.set_weak_form(std::make_shared<cpu::fem::Elasticity>(10, 0.25));
        solid.set_timestep(1e-3);
        solid.build({context, frame});
        frame.box.set_cell(map * frame.box.cell());
        double total = energy(solid, context, frame);
        for (std::size_t n = 0; n < mass.size(); ++n)
        {
            for (int d = 0; d < 3; ++d)
            {
                const auto& unknown = cpu::fem::Elasticity::kUnknowns[d];
                const double v = frame.span(cpu::kNodeVelocity[d])[n];
                total += 0.5 * mass[n] * v * v + frame.span(unknown.load)[n] * frame.span(unknown.value)[n];
            }
        }
        return total;
    };
    auto frame = start;
    energy_after(strain(0, 0), frame);
    const auto stress = frame.meta.get(kStress);
    constexpr double h = 1e-5;
    for (int k = 0; k < 6; ++k)
    {
        auto up = start;
        auto down = start;
        EXPECT_NEAR(stress[k], -(energy_after(strain(k, h), up) - energy_after(strain(k, -h), down)) / (2 * h), 1e-7)
            << k;
    }
}

TEST(ElasticSolid, LaunchIsReversibleWhileTheBoxMoves)
{
    // A step symmetric in time, run backwards, ends where it began.
    auto frame = cube_with_atoms();
    ElasticSolid solid(kDensity);
    solid.set_element(std::make_shared<cpu::fem::QuadraticTetrahedron>());
    solid.set_weak_form(std::make_shared<cpu::fem::Elasticity>(10, 0.25));
    solid.set_timestep(0.02);
    cpu::Context context;
    solid.build({context, frame});
    launch(solid, context, frame, Phase::force);
    const auto start = frame;
    const auto reverse = [&] {
        for (int d = 0; d < 3; ++d)
        {
            for (int n = 0; n < frame.block("nodes").rows(); ++n)
                frame.span(cpu::kNodeVelocity[d])[n] *= -1;
        }
    };
    const Mat3 cell = start.box.cell();
    for (const Mat3& next : {strain(3, 0.1) * cell, cell})
    {
        frame.box.set_cell(next);
        for (const auto phase : {Phase::initial_integrate, Phase::force, Phase::final_integrate, Phase::end_of_step})
            launch(solid, context, frame, phase);
        reverse();
    }
    for (int d = 0; d < 3; ++d)
    {
        const auto& key = cpu::fem::Elasticity::kUnknowns[d].value;
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
        {
            EXPECT_NEAR(frame.span(key)[n], start.span(key)[n], 1e-13);
            EXPECT_NEAR(frame.span(cpu::kNodeVelocity[d])[n], 0, 1e-12);
        }
    }
}

TEST(ElasticSolid, LaunchCarriesARigidDirectionWithTheBox)
{
    // A bar along x moves sideways as a whole.
    auto frame = bar_with_atom();
    frame.span(cpu::fem::kNodePosition[1])[0] = 4;
    frame.span(cpu::fem::kNodePosition[1])[1] = 4;
    const auto solid = bar(0.1);
    cpu::Context context;
    solid->build({context, frame});
    frame.box.scale_isotropic(1.25);
    launch(*solid, context, frame, Phase::end_of_step);
    const auto stretch = frame.span(cpu::fem::AxialBar::kUnknowns[0].value);
    for (int n = 0; n < 2; ++n)
    {
        EXPECT_NEAR(frame.span(cpu::fem::kNodePosition[1])[n], 5, 1e-14);
        EXPECT_EQ(frame.span(cpu::fem::kNodePosition[0])[n], 2 * n);
        EXPECT_NEAR(stretch[n], 0.5 * n, 1e-14); // the held end follows too
    }
}

TEST(ElasticSolid, InvalidateInputsKeepsTheNodesAsGiven)
{
    auto frame = bar_with_atom();
    const auto solid = bar(0.1);
    cpu::Context context;
    solid->build({context, frame});
    frame.box.scale_isotropic(1.25);
    solid->invalidate_inputs(InputChange::Cell, {context, frame});
    launch(*solid, context, frame, Phase::force);
    EXPECT_EQ(frame.span(cpu::fem::AxialBar::kUnknowns[0].value)[1], 0);
}

TEST(ElasticSolid, BuildRequiresEveryPart)
{
    ElasticSolid bare(1);
    expect_rejects<std::logic_error>("set_element", bare, bar_with_atom());
    bare.set_element(std::make_shared<cpu::fem::LinearSegment>());
    bare.set_weak_form(std::make_shared<cpu::fem::AxialBar>(1));
    expect_rejects<std::logic_error>("integrator", bare, bar_with_atom());
}

TEST(ElasticSolid, BuildKeepsTheProjectionExclusiveUntilDestroy)
{
    constexpr double dt = 0.01;
    const auto element = std::make_shared<cpu::fem::LinearTetrahedron>();
    auto frame = fem_test::cube(*element, cpu::fem::Elasticity::kUnknowns, 1);
    add_tied_atoms(frame, *element, {{0, 0, 0}});
    frame.span(kAtom_vx)[0] = 0.75;
    auto other = frame;
    other.span(kAtom_mass)[0] = 2;
    cpu::Context context;
    cpu::Context other_context;
    ElasticSolid solid(kDensity, cpu::SolidCoupling::MassProjection);
    solid.set_element(element);
    solid.set_weak_form(std::make_shared<cpu::fem::Elasticity>(10, 0.25));
    solid.set_timestep(dt);
    solid.build({context, frame});

    const auto stiffer = std::make_shared<cpu::fem::Elasticity>(20, 0.25);
    EXPECT_THROW(solid.build({other_context, other}), std::logic_error);
    EXPECT_THROW(solid.set_timestep(2 * dt), std::logic_error);
    EXPECT_NO_THROW(solid.set_timestep(dt));
    EXPECT_THROW(solid.set_weak_form(stiffer), std::logic_error);
    EXPECT_THROW(solid.set_element(std::make_shared<cpu::fem::LinearSegment>()), std::logic_error);

    // All six tetrahedra meet at the origin. Its mass is ρ / 4 = 0.5,
    // so the unit-mass atom and the corner share a speed of 0.75 / 1.5.
    solid.initialize_forces({context, frame, slot_of(Phase::pre_force), 0});
    EXPECT_NEAR(frame.span(kAtom_vx)[0], 0.5, 1e-14);
    launch(solid, context, frame, Phase::initial_integrate);
    EXPECT_NEAR(frame.span(cpu::fem::Elasticity::kUnknowns[0].value)[0], 0.5 * dt, 1e-14);

    solid.destroy({context, frame});
    solid.set_timestep(2 * dt);
    solid.set_weak_form(stiffer);
    solid.set_element(element);
    EXPECT_NO_THROW(solid.build({other_context, other}));
}

TEST(ElasticSolid, BuildRejectsUnstableTimestep)
{
    // The free node oscillates with ω² = 4 / 2, so the limit is 2 / ω.
    const double limit = std::numbers::sqrt2;
    expect_rejects<std::invalid_argument>("unstable", *bar(1.001 * limit), bar_with_atom());
    auto frame = bar_with_atom();
    cpu::Context context;
    EXPECT_NO_THROW(bar(0.999 * limit)->build({context, frame}));
}

TEST(ElasticSolid, BuildRejectsOtherUnknowns)
{
    ElasticSolid solid(1);
    solid.set_element(std::make_shared<cpu::fem::LinearSegment>());
    solid.set_weak_form(std::make_shared<cpu::fem::Conduction>(1));
    solid.set_timestep(0.1);
    expect_rejects<std::invalid_argument>("not a displacement", solid, bar_with_atom());
}
