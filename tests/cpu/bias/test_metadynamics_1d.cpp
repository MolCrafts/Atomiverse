/// @file tests/cpu/bias/test_metadynamics_1d.cpp
/// @brief Unit tests of `cpu::bias::Metadynamics1D` (cpu/bias/metadynamics_1d.h).

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include <algorithm>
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

TEST(Metadynamics1D, BuildRejectsRmsdWithoutAngstromCoordinates)
{
    cpu::Frame f(1);
    cpu::Context ctx;
    cpu::bias::Metadynamics1D meta(std::make_unique<cpu::bias::RmsdCV>(f), .1, .25, 300);
    for (const auto* style : {"si", "lj"})
    {
        ctx.units = units::from_style(style);
        EXPECT_THROW(meta.build({ctx, f}), std::invalid_argument);
    }
}

TEST(Metadynamics1D, LaunchAddsSelectedRmsdForcesAndVirialAfterReordering)
{
    // Four centered tetrahedra and their common centroid give 17 selected
    // sites (vector batches plus a tail), sum |q|² = 112 and sum q = 0.
    constexpr int n = 17;
    constexpr double q[][3] = {{1, 0, 0}, {0, 2, 0}, {0, 0, 3}, {-1, -2, -3}, {0, 0, 0}};
    cpu::Frame f(n + 1);
    for (int i = 0; i <= n; ++i)
    {
        f.span(kAtom_tag)[i] = i;
        const auto& p = q[i == 0 || i == n ? 4 : (i - 1) % 4];
        f.span(kAtom_x)[i] = p[0];
        f.span(kAtom_y)[i] = p[1];
        f.span(kAtom_z)[i] = p[2];
    }
    cpu::Frame ref(f);
    ref.set_nlocal(n);
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::bias::Metadynamics1D meta(std::make_unique<cpu::bias::RmsdCV>(ref), .1, .25, 300, 1, 1);
    meta.build({ctx, f});
    meta.launch({ctx, f, 0, 0});
    meta.launch({ctx, f, 0, 1});
    ASSERT_EQ(meta.n_hills(), 1);
    ctx.exec.trial_evaluation = true;
    EXPECT_THROW((void)meta.history(), std::invalid_argument);
    constexpr double dilation = 1.125;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        for (int i = 0; i < n; ++i)
            f.span(key)[i] *= dilation;
    }
    // For one hill centered at zero, F_i = V (x_i - q_i) / (N sigma²).
    const double v = .1 * std::exp(-14. / n);
    const double factor = 2 * v / n;
    constexpr double moments[] = {8, 32, 72, 8, 12, 24};
    for (bool reorder : {false, true})
    {
        if (reorder)
        {
            std::swap(f.span(kAtom_tag)[1], f.span(kAtom_tag)[n]);
            std::swap(f.span(kAtom_x)[1], f.span(kAtom_x)[n]);
            f.clear_tag_index();
        }
        for (bool force : {false, true})
        {
            for (bool stress : {false, true})
            {
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                    std::fill_n(f.span(key).data(), n + 1, 5.);
                f.meta.get(kEnergy) = 2;
                auto& w = f.meta.get(kStress);
                w.fill(10);
                meta.launch({ctx, f, 0, 2, force, stress});
                EXPECT_EQ(meta.n_hills(), 1);
                EXPECT_NEAR(f.meta.get(kEnergy), 2 + v, 1e-13);
                for (int i = 0; i <= n; ++i)
                {
                    const auto tag = f.span(kAtom_tag)[i];
                    const auto& p = q[tag == 0 || tag == n ? 4 : (tag - 1) % 4];
                    EXPECT_NEAR(f.span(kAtom_fx)[i], 5 + (force ? factor * p[0] : 0), 1e-13);
                    EXPECT_NEAR(f.span(kAtom_fy)[i], 5 + (force ? factor * p[1] : 0), 1e-13);
                    EXPECT_NEAR(f.span(kAtom_fz)[i], 5 + (force ? factor * p[2] : 0), 1e-13);
                }
                for (int j = 0; j < 6; ++j)
                    EXPECT_NEAR(w[j], 10 + (stress ? dilation * factor * moments[j] : 0), 1e-13);
            }
        }
    }
}

TEST(Metadynamics1D, LaunchUsesZeroRmsdGradientAtRigidFitWithOffCenterHill)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 0;
    f.span(kAtom_tag)[1] = 1;
    f.span(kAtom_x)[1] = 2;
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::bias::Metadynamics1D meta(std::make_unique<cpu::bias::RmsdCV>(f), .1, .25, 300, 1, 1);
    meta.build({ctx, f});
    f.span(kAtom_x)[1] = 2.5;
    meta.launch({ctx, f, 0, 0});
    meta.launch({ctx, f, 0, 1});
    ctx.exec.initializing_forces = true;
    f.span(kAtom_x)[1] = 2;
    meta.launch({ctx, f, 0, 2});
    EXPECT_EQ(meta.last_cv(), 0);
    EXPECT_NEAR(meta.last_bias_energy(), .1 * std::exp(-.5), 1e-14);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], 0);
    EXPECT_EQ(f.meta.get(kStress)[0], 0);
}

TEST(MetadynamicsHistory1D, ConstructorRejectsInconsistentHills)
{
    using cpu::bias::MetadynamicsHistory1D;
    auto snapshot = [](std::vector<double> centers, std::vector<double> heights, BigInt calls) {
        return MetadynamicsHistory1D(std::move(centers), std::move(heights), .2, .1, 300, 10, 3, calls, "distance",
                                     {1, 2}, "metal");
    };
    EXPECT_THROW(snapshot({}, {}, -1), std::invalid_argument);
    EXPECT_THROW(snapshot({}, {}, 4), std::invalid_argument);
    EXPECT_THROW(snapshot({2}, {.1}, 3), std::invalid_argument);
    EXPECT_THROW(snapshot({2}, {}, 4), std::invalid_argument);
    EXPECT_THROW(snapshot({NAN}, {.1}, 4), std::invalid_argument);
    for (const double h : std::vector<double>{-.01, .11, INFINITY, NAN})
        EXPECT_THROW(snapshot({2}, {h}, 4), std::invalid_argument);
    // An exponentially tempered height can underflow to zero.
    EXPECT_NO_THROW(snapshot({2, 2}, {.1, 0}, 7));
}

TEST(Metadynamics1D, HistoryOwnsHillsAndClockAcrossRebuilds)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_x)[1] = 2;
    f.box = cpu::Box::cubic(20);
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::bias::Metadynamics1D bias(std::make_unique<cpu::bias::DistanceCV>(1, 2), .1, .2, 300, 1, 1);
    EXPECT_THROW((void)bias.history(), std::logic_error);
    bias.build({ctx, f});
    bias.launch({ctx, f, 0, 0});
    bias.launch({ctx, f, 0, 1});
    const auto saved = bias.history();
    bias.launch({ctx, f, 0, 2});
    EXPECT_EQ(bias.n_hills(), 2);
    bias.build({ctx, f});
    EXPECT_EQ(bias.history().production_calls(), 0);
    EXPECT_EQ(saved.production_calls(), 2);
    EXPECT_EQ(saved.centers(), std::vector<double>{2});
    EXPECT_EQ(saved.heights(), std::vector<double>{.1});
    EXPECT_EQ(saved.widths(), std::vector<double>{.2});
    EXPECT_THROW(bias.set_history(saved), std::logic_error);
}

TEST(Metadynamics1D, SetHistoryResumesEmptyClockOnlyOnce)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_x)[1] = 2;
    f.box = cpu::Box::cubic(20);
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::bias::Metadynamics1D bias(std::make_unique<cpu::bias::DistanceCV>(1, 2), .1, .2, 300, 10, 3);
    const cpu::bias::MetadynamicsHistory1D saved({}, {}, .2, .1, 300, 10, 3, 2, "distance", {1, 2}, "metal");
    bias.set_history(saved);
    EXPECT_THROW(bias.set_history(saved), std::logic_error);
    EXPECT_THROW((void)bias.history(), std::logic_error);
    bias.build({ctx, f});
    ctx.exec.initializing_forces = true;
    bias.launch({ctx, f, 0, 0});
    ctx.exec.initializing_forces = false;
    ctx.exec.trial_evaluation = true;
    bias.launch({ctx, f, 0, 0});
    ctx.exec.trial_evaluation = false;
    EXPECT_EQ(bias.history().phase(), 2);
    EXPECT_EQ(bias.history().sigma(), .2);
    bias.launch({ctx, f, 0, 0});
    EXPECT_EQ(bias.n_hills(), 0);
    bias.launch({ctx, f, 0, 1});
    EXPECT_EQ(bias.n_hills(), 1);
    EXPECT_DOUBLE_EQ(bias.last_bias_energy(), .1);
    bias.build({ctx, f});
    EXPECT_EQ(bias.n_hills(), 0);
    EXPECT_EQ(bias.history().production_calls(), 0);
}

TEST(Metadynamics1D, BuildPreservesPendingHillsOnReferenceOrTagMismatch)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 3;
    f.span(kAtom_x)[1] = 2;
    cpu::Context ctx;
    const units::ReducedReference ref{"A", 1e-26, 1e-10, 1e-21};
    cpu::bias::Metadynamics1D bias(std::make_unique<cpu::bias::DistanceCV>(1, 2), .1, .2, 300, 10, 3);
    bias.set_history({{2}, {.1}, .2, .1, 300, 10, 3, 4, "distance", {1, 2}, "lj", ref});
    ctx.units = units::from_style("lj");
    EXPECT_THROW(bias.build({ctx, f}), std::invalid_argument);
    ctx.units.bind_reference({"B", ref.mass_kg, ref.length_m, ref.energy_j});
    EXPECT_THROW(bias.build({ctx, f}), std::invalid_argument);
    ctx.units.bind_reference({"A", ref.mass_kg, ref.length_m, 2e-21});
    EXPECT_THROW(bias.build({ctx, f}), std::invalid_argument);
    ctx.units.bind_reference(ref);
    EXPECT_THROW(bias.build({ctx, f}), std::runtime_error);
    f.span(kAtom_tag)[1] = 2;
    bias.build({ctx, f});
    EXPECT_EQ(bias.history().reference(), ref);
    EXPECT_EQ(bias.history().production_calls(), 4);
    EXPECT_EQ(bias.n_hills(), 1);
}
