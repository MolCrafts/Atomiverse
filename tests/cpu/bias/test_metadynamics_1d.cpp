/// @file tests/cpu/bias/test_metadynamics_1d.cpp
/// @brief Unit tests of `cpu::bias::Metadynamics1D` (cpu/bias/metadynamics_1d.h).

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
using namespace ATV;

TEST(Metadynamics1D, LaunchDepositsHillsAndAddsBiasEnergy)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 2;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1;
    f.box = cpu::Box::cubic(20);
    cpu::Context ctx;
    auto cv = std::make_unique<cpu::bias::DistanceCV>(1, 2);
    cpu::bias::Metadynamics1D meta(std::move(cv), 0.1, 0.2, 300.0, 10.0, 1);
    meta.build({ctx, f});
    for (int i = 0; i < 5; ++i)
    {
        f.meta.get(kEnergy) = 0;
        meta.launch({ctx, f, 0, i});
    }
    EXPECT_EQ(meta.n_hills(), 4);
    EXPECT_GT(meta.last_bias_energy(), 0.0);
}

TEST(Metadynamics1D, LaunchEvaluatesExistingHillsWithoutDepositingDuringForceInitialization)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[1] = 2.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20);
    cpu::Context ctx;
    cpu::bias::Metadynamics1D meta(std::make_unique<cpu::bias::DistanceCV>(1, 2), 0.1, 0.2, 300.0, 1.0, 2);
    meta.build({ctx, f});
    const auto evaluate = [&](bool setup) {
        ctx.exec.initializing_forces = setup;
        f.meta.get(kEnergy) = 0;
        for (int i = 0; i < 2; ++i)
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        meta.launch({ctx, f, 0, 0});
    };
    for (int i = 0; i < 3; ++i)
    {
        evaluate(true);
        EXPECT_EQ(meta.n_hills(), 0);
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    }
    // Setup does not count toward the two-launch deposition cadence.
    for (int i = 0; i < 4; ++i)
    {
        evaluate(false);
        EXPECT_EQ(meta.n_hills(), i < 2 ? 0 : 1);
    }
    f.span(kAtom_x)[1] = 2.1;
    const double expected_energy = 0.1 * std::exp(-0.125);
    for (int i = 0; i < 3; ++i)
    {
        evaluate(true); // Production counter is exactly at a deposition boundary.
        EXPECT_EQ(meta.n_hills(), 1);
        EXPECT_NEAR(f.meta.get(kEnergy), expected_energy, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[1], 2.5 * expected_energy, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0], -2.5 * expected_energy, 1e-13);
    }
    evaluate(false);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 2.5 * expected_energy, 1e-13);
    EXPECT_EQ(meta.n_hills(), 2);
    EXPECT_NEAR(f.meta.get(kEnergy), expected_energy + 0.1, 1e-13);
}

TEST(Metadynamics1D, ConstructorRejectsInvalidParameters)
{
    using cpu::bias::DistanceCV;
    using cpu::bias::Metadynamics1D;
    EXPECT_THROW(Metadynamics1D(nullptr, .1, .2, 300), std::invalid_argument);
    EXPECT_THROW(Metadynamics1D(std::make_unique<DistanceCV>(1, 2), 0, .2, 300), std::invalid_argument);
    EXPECT_THROW(Metadynamics1D(std::make_unique<DistanceCV>(1, 2), .1, 0, 300), std::invalid_argument);
    EXPECT_THROW(Metadynamics1D(std::make_unique<DistanceCV>(1, 2), .1, .2, 0), std::invalid_argument);
    EXPECT_THROW(Metadynamics1D(std::make_unique<DistanceCV>(1, 2), .1, .2, 300, .9), std::invalid_argument);
    EXPECT_THROW(Metadynamics1D(std::make_unique<DistanceCV>(1, 2), .1, .2, 300, 1, 0), std::invalid_argument);
    EXPECT_THROW(Metadynamics1D(std::make_unique<DistanceCV>(1, 2), INFINITY, .2, 300), std::invalid_argument);
}

TEST(Metadynamics1D, LaunchEnergyOnlyTrialsPreserveClockAndForces)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_x)[1] = 2;
    f.box = cpu::Box::cubic(20);
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::bias::Metadynamics1D meta(std::make_unique<cpu::bias::DistanceCV>(1, 2), .1, .2, 300, 10, 2);
    meta.build({ctx, f});
    for (int i = 0; i < 4; ++i)
        meta.launch({ctx, f, 0, i});
    f.span(kAtom_x)[1] = 2.1;
    f.span(kAtom_fx)[1] = 17;
    ctx.exec.trial_evaluation = true;
    f.meta.get(kEnergy) = 0;
    f.meta.get(kStress)[0] = 9;
    meta.launch({ctx, f, 0, 4, false, true});
    const double old = .1 * std::exp(-.125);
    const double stress = 9 + 2.1 * 2.5 * old;
    EXPECT_NEAR(f.meta.get(kStress)[0], stress, 1e-13);
    EXPECT_NEAR(f.meta.get(kEnergy), old, 1e-13);
    EXPECT_EQ(meta.n_hills(), 1);
    ctx.exec.trial_evaluation = false;
    meta.launch({ctx, f, 0, 4, false, false});
    EXPECT_NEAR(f.meta.get(kStress)[0], stress, 1e-13);
    EXPECT_EQ(meta.n_hills(), 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 17);
    const double kB = 1.380649e-23 / 1.602176634e-19;
    EXPECT_NEAR(meta.last_bias_energy(), old + .1 * std::exp(-old / (9 * kB * 300)), 1e-12);
}

TEST(Metadynamics1D, BuildClearsHistoryAndDiagnostics)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_x)[1] = 2;
    f.box = cpu::Box::cubic(20);
    cpu::Context ctx;
    cpu::bias::Metadynamics1D meta(std::make_unique<cpu::bias::DistanceCV>(1, 2), .1, .2, 300, 1, 1);
    meta.build({ctx, f});
    meta.launch({ctx, f, 0, 0});
    meta.launch({ctx, f, 0, 1});
    ASSERT_EQ(meta.n_hills(), 1);
    meta.build({ctx, f});
    EXPECT_EQ(meta.n_hills(), 0);
    EXPECT_DOUBLE_EQ(meta.last_cv(), 0);
    EXPECT_DOUBLE_EQ(meta.last_bias_energy(), 0);
    meta.launch({ctx, f, 0, 0});
    EXPECT_EQ(meta.n_hills(), 0);
}

TEST(Metadynamics1D, BuildRejectsMultipleRanks)
{
    cpu::Context ctx;
    ctx.mpi_size = 2;
    cpu::Frame f(2);
    cpu::bias::Metadynamics1D meta(std::make_unique<cpu::bias::DistanceCV>(1, 2), .1, .2, 300);
    EXPECT_THROW(meta.build({ctx, f}), std::invalid_argument);
}

TEST(Metadynamics1D, ConstructorRejectsPeriodicDistance)
{
    EXPECT_THROW(cpu::bias::Metadynamics1D(std::make_unique<cpu::bias::DistanceCV>(1, 2), .1, .25, 300, 10, 1, true),
                 std::invalid_argument);
}

TEST(Metadynamics1D, LaunchWrapsFrozenHillsForIndependentForceAndStressRequests)
{
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_tag)[i] = i + 1;
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_x)[2] = f.span(kAtom_x)[3] = 1;
    f.span(kAtom_y)[3] = -1;
    f.span(kAtom_z)[3] = .25;
    cpu::Context ctx;
    cpu::bias::Metadynamics1D bias(std::make_unique<cpu::bias::DihedralCV>(1, 2, 3, 4), .1, .25, 300, 1, 1, true);
    ASSERT_TRUE(bias.periodic());
    bias.build({ctx, f});
    bias.launch({ctx, f, 0, 0});
    bias.launch({ctx, f, 0, 1});
    ctx.exec.trial_evaluation = true;
    f.span(kAtom_z)[3] = -.25;
    // Reflecting the endpoint across trans advances its azimuth by 2 atan(1/4).
    // ds/dz_i = -1 and the yz moment per unit slope multiplier is -1/17.
    const double delta = 2 * std::atan(.25);
    const double g = .1 * std::exp(-8 * delta * delta);
    const double scale = 16 * delta * g;
    for (bool force : {false, true})
    {
        f.span(kAtom_fz)[0] = 0;
        f.meta.get(kStress)[5] = 0;
        bias.launch({ctx, f, 0, 2, force, !force});
        EXPECT_EQ(bias.n_hills(), 1);
        EXPECT_NEAR(bias.last_bias_energy(), g, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fz)[0], force ? -scale : 0, 1e-13);
        EXPECT_NEAR(f.meta.get(kStress)[5], force ? 0 : -scale / 17, 1e-13);
    }
}
