/// @file tests/cpu/bias/test_metadynamics.cpp
/// @brief Unit tests of the multi-CV well-tempered `cpu::bias::Metadynamics`
///        (cpu/bias/metadynamics.h).
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/metadynamics.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

cpu::Frame make_dimer(int count = 3)
{
    cpu::Frame f(count);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 2.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_x)[2] = 0;
    f.span(kAtom_y)[2] = 2.0;
    f.span(kAtom_z)[2] = 0;
    for (int i = 0; i < count; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(20);
    return f;
}

} // namespace

TEST(Metadynamics, LaunchDepositsHillsAndAppliesForcesForTwoCvs)
{
    auto f = make_dimer();
    cpu::Context ctx;
    std::vector<std::unique_ptr<cpu::bias::CollectiveVariable>> cvs;
    cvs.push_back(std::make_unique<cpu::bias::DistanceCV>(1, 2));
    cvs.push_back(std::make_unique<cpu::bias::DistanceCV>(1, 3));
    cpu::bias::Metadynamics meta(std::move(cvs), /*height=*/0.1, {0.2, 0.2}, 300.0, 10.0, /*pace=*/1);
    meta.build({ctx, f});
    for (int i = 0; i < 6; ++i)
    {
        // Move slightly so hills are not all at the same s (∇V=0 at centres).
        f.span(kAtom_x)[1] = 2.0 + 0.05 * i;
        f.span(kAtom_y)[2] = 2.0 - 0.03 * i;
        f.meta.get(kEnergy) = 0;
        for (int a = 0; a < 3; ++a)
            f.span(kAtom_fx)[a] = f.span(kAtom_fy)[a] = f.span(kAtom_fz)[a] = 0;
        cpu::LaunchContext lc{ctx, f, 0, i};
        lc.forces_requested = true;
        meta.launch(lc);
    }
    EXPECT_EQ(meta.ndim(), 2);
    EXPECT_EQ(meta.n_hills(), 5u);
    EXPECT_EQ(meta.last_cv().size(), 2u);
    EXPECT_GT(meta.last_bias_energy(), 0.0);
    // Move off the last hill centre so ∇V is nonzero, re-evaluate once more.
    f.span(kAtom_x)[1] += 0.4;
    f.span(kAtom_y)[2] += 0.4;
    f.meta.get(kEnergy) = 0;
    for (int a = 0; a < 3; ++a)
        f.span(kAtom_fx)[a] = f.span(kAtom_fy)[a] = f.span(kAtom_fz)[a] = 0;
    cpu::LaunchContext lc2{ctx, f, 0, 100};
    lc2.forces_requested = true;
    meta.launch(lc2);
    double f2 = 0;
    for (int a = 0; a < 3; ++a)
    {
        f2 += f.span(kAtom_fx)[a] * f.span(kAtom_fx)[a] + f.span(kAtom_fy)[a] * f.span(kAtom_fy)[a] +
              f.span(kAtom_fz)[a] * f.span(kAtom_fz)[a];
    }
    EXPECT_TRUE(std::isfinite(f2));
    EXPECT_GT(f2, 0.0);
}

TEST(Metadynamics, LaunchMatchesMetadynamics1DForSingleCv)
{
    auto f = make_dimer();
    cpu::Context ctx;
    // Shared trajectory of launches
    std::vector<std::unique_ptr<cpu::bias::CollectiveVariable>> cvs;
    cvs.push_back(std::make_unique<cpu::bias::DistanceCV>(1, 2));
    cpu::bias::Metadynamics meta_n(std::move(cvs), 0.15, {0.25}, 300.0, 8.0, 1);
    cpu::bias::Metadynamics1D meta1(std::make_unique<cpu::bias::DistanceCV>(1, 2), 0.15, 0.25, 300.0, 8.0, 1);
    meta_n.build({ctx, f});
    meta1.build({ctx, f});
    for (int i = 0; i < 5; ++i)
    {
        f.span(kAtom_x)[1] = 1.5 + 0.1 * i;
        f.meta.get(kEnergy) = 0;
        meta_n.launch({ctx, f, 0, i});
        const double un = meta_n.last_bias_energy();
        f.meta.get(kEnergy) = 0;
        meta1.launch({ctx, f, 0, i});
        const double u1 = meta1.last_bias_energy();
        EXPECT_NEAR(un, u1, 1e-12) << "step " << i;
        EXPECT_EQ(meta_n.n_hills(), meta1.n_hills());
    }
}

TEST(Metadynamics, LaunchEvaluatesExistingHillsWithoutDepositingDuringForceInitialization)
{
    auto f = make_dimer();
    cpu::Context ctx;
    std::vector<std::unique_ptr<cpu::bias::CollectiveVariable>> cvs;
    cvs.push_back(std::make_unique<cpu::bias::DistanceCV>(1, 2));
    cvs.push_back(std::make_unique<cpu::bias::DistanceCV>(1, 3));
    cpu::bias::Metadynamics meta(std::move(cvs), 0.1, {0.2, 0.2}, 300.0, 1.0, 2);
    meta.build({ctx, f});
    const auto evaluate = [&](bool setup) {
        ctx.exec.initializing_forces = setup;
        f.meta.get(kEnergy) = 0;
        for (int i = 0; i < 3; ++i)
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        meta.launch({ctx, f, 0, 0});
    };
    for (int i = 0; i < 3; ++i)
    {
        evaluate(true);
        EXPECT_EQ(meta.n_hills(), 0);
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    }
    for (int i = 0; i < 4; ++i)
    {
        evaluate(false);
        EXPECT_EQ(meta.n_hills(), i < 2 ? 0 : 1);
    }
    f.span(kAtom_x)[1] = 2.1;
    f.span(kAtom_y)[2] = 1.9;
    const double expected_energy = 0.1 * std::exp(-0.25);
    for (int i = 0; i < 3; ++i)
    {
        evaluate(true);
        EXPECT_EQ(meta.n_hills(), 1);
        EXPECT_NEAR(f.meta.get(kEnergy), expected_energy, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[1], 2.5 * expected_energy, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fy)[2], -2.5 * expected_energy, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0], -2.5 * expected_energy, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fy)[0], 2.5 * expected_energy, 1e-13);
    }
    evaluate(false);
    EXPECT_EQ(meta.n_hills(), 2);
    EXPECT_NEAR(f.meta.get(kEnergy), expected_energy + 0.1, 1e-13);
}

namespace
{
using cpu::bias::DistanceCV;
using cpu::bias::Metadynamics;
using Coordinates = std::vector<std::unique_ptr<cpu::bias::CollectiveVariable>>;

TEST(Metadynamics, ConstructorRejectsMissingCoordinatesAndInvalidScales)
{
    EXPECT_THROW(Metadynamics({}, 1, {}, 1), std::invalid_argument);
    EXPECT_THROW(Metadynamics(Coordinates(1), 1, {1}, 1), std::invalid_argument);
    auto distance = [] {
        Coordinates cvs;
        cvs.push_back(std::make_unique<DistanceCV>(1, 2));
        return cvs;
    };
    EXPECT_THROW(Metadynamics(distance(), 1, {1, 2}, 1), std::invalid_argument);
    EXPECT_THROW(Metadynamics(distance(), 1, {1}, 1, 1, 0), std::invalid_argument);
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(Metadynamics(distance(), bad, {1}, 1), std::invalid_argument);
        EXPECT_THROW(Metadynamics(distance(), 1, {bad}, 1), std::invalid_argument);
        EXPECT_THROW(Metadynamics(distance(), 1, {1}, bad), std::invalid_argument);
        EXPECT_THROW(Metadynamics(distance(), 1, {1}, 1, bad), std::invalid_argument);
    }
}

TEST(Metadynamics, BuildRequiresExclusiveSingleRankVerletAndResetsAfterRelease)
{
    auto f = make_dimer();
    cpu::Context ctx;
    Coordinates cvs;
    cvs.push_back(std::make_unique<DistanceCV>(1, 2));
    Metadynamics bias(std::move(cvs), 1, {1}, 1, 1, 1);
    ctx.mpi_size = 2;
    EXPECT_THROW(bias.build({ctx, f}), std::invalid_argument);
    ctx.mpi_size = 1;
    const md::Respa schedule({2});
    ctx.md.respa = &schedule;
    EXPECT_THROW(bias.build({ctx, f}), std::invalid_argument);
    ctx.md.respa = nullptr;
    bias.build({ctx, f});
    bias.launch({ctx, f});
    bias.launch({ctx, f});
    cpu::Context other;
    EXPECT_THROW(bias.build({other, f}), std::runtime_error);
    bias.destroy({ctx, f});
    ASSERT_EQ(bias.n_hills(), 1u);
    bias.build({other, f});
    EXPECT_EQ(bias.n_hills(), 0u);
    EXPECT_TRUE(bias.centers().empty());
    EXPECT_DOUBLE_EQ(bias.last_bias_energy(), 0);
    EXPECT_DOUBLE_EQ(bias.last_cv()[0], 0);
    bias.launch({other, f});
    EXPECT_EQ(bias.n_hills(), 0u);
}

TEST(Metadynamics, LaunchAddsJointGaussianToRequestedOutputsWithoutAdvancingTrials)
{
    auto f = make_dimer();
    cpu::Context ctx;
    Coordinates cvs;
    cvs.push_back(std::make_unique<DistanceCV>(1, 2));
    cvs.push_back(std::make_unique<DistanceCV>(1, 3));
    Metadynamics bias(std::move(cvs), 0.1, {0.5, 0.25}, 1, 1, 1);
    bias.build({ctx, f});
    bias.launch({ctx, f});
    bias.launch({ctx, f});
    ctx.exec.trial_evaluation = true;
    f.span(kAtom_x)[1] = 2.25;
    f.span(kAtom_y)[2] = 1.75;
    // Barducci et al. PRL 100 020603, Gaussian at (2,2). z=(1/2,-1), -grad V = (G,-4G).
    const double g = 0.1 * std::exp(-0.625);
    f.meta.get(kEnergy) = 1;
    f.span(kAtom_fx)[1] = 7;
    f.meta.get(kStress)[0] = 3;
    f.meta.get(kStress)[1] = 2;
    bias.launch({ctx, f, 0, 0, false, false});
    EXPECT_NEAR(f.meta.get(kEnergy), 1 + g, 1e-13);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 3);
    bias.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 7);
    EXPECT_NEAR(f.meta.get(kStress)[0], 3 + 2.25 * g, 1e-13);
    EXPECT_NEAR(f.meta.get(kStress)[1], 2 - 7 * g, 1e-13);
    bias.launch({ctx, f, 0, 0, true, false});
    EXPECT_NEAR(f.span(kAtom_fx)[1], 7 + g, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fy)[2], -4 * g, 1e-13);
    EXPECT_NEAR(f.meta.get(kStress)[0], 3 + 2.25 * g, 1e-13);
    EXPECT_EQ(bias.n_hills(), 1u);
    ctx.exec.trial_evaluation = false;
    bias.launch({ctx, f});
    EXPECT_EQ(bias.n_hills(), 2u);
    EXPECT_NEAR(bias.last_bias_energy(), g + 0.1, 1e-13);
}

TEST(Metadynamics, LaunchSharesPositionsAcrossRmsdFitsAndVirials)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_x)[1] = 2;
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    Coordinates cvs;
    for (int i = 0; i < 64; ++i)
        cvs.push_back(std::make_unique<cpu::bias::RmsdCV>(f));
    Metadynamics bias(std::move(cvs), 1, std::vector<double>(64, 1), 300, 1, 1);
    bias.build({ctx, f});
    f.begin_resolution_window(cpu::kResolveBudgetPerLaunch);
    bias.launch({ctx, f});
    EXPECT_NO_THROW(f.end_resolution_window("metadynamics"));
    bias.launch({ctx, f});
    ctx.exec.trial_evaluation = true;
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.rebuild_tag_index(0, f.nlocal());
    f.span(kAtom_x)[0] = 2.25;
    f.span(kAtom_x)[1] = 0;
    f.begin_resolution_window(cpu::kResolveBudgetPerLaunch);
    bias.launch({ctx, f, 0, 0, true, true});
    EXPECT_NO_THROW(f.end_resolution_window("metadynamics"));

    // Each dimer RMSD is half the extension. The joint Gaussian has 64*(1/8)^2 = 1
    // in the exponent before the factor -1/2, and F = 64*(1/8)*G/2.
    const double g = std::exp(-0.5);
    EXPECT_NEAR(bias.last_bias_energy(), g, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 4 * g, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -4 * g, 1e-13);
    EXPECT_NEAR(f.meta.get(kStress)[0], 9 * g, 1e-13);
}

TEST(Metadynamics, LaunchHandlesNarrowWidthsAndRejectsNonfiniteCustomCoordinates)
{
    struct Axial : DistanceCV
    {
        using DistanceCV::DistanceCV;
        double evaluate(const cpu::Frame& f, double* grad) const override
        {
            if (grad)
            {
                std::fill_n(grad, 3 * f.nlocal(), 0.);
                grad[3] = 1;
                grad[0] = -1;
            }
            return f.span(kAtom_x)[1] - f.span(kAtom_x)[0];
        }
    };
    auto f = make_dimer(20);
    cpu::Context ctx;
    Coordinates cvs;
    cvs.push_back(std::make_unique<DistanceCV>(1, 3));
    cvs.push_back(std::make_unique<Axial>(1, 2));
    Metadynamics bias(std::move(cvs), 1, {std::numeric_limits<double>::denorm_min(), 0.5}, 1, 1, 2);
    bias.build({ctx, f});
    bias.launch({ctx, f});
    bias.launch({ctx, f});
    f.span(kAtom_x)[1] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(bias.launch({ctx, f}), std::runtime_error);
    EXPECT_EQ(bias.n_hills(), 0u);
    f.span(kAtom_x)[1] = 2;
    bias.launch({ctx, f});
    ASSERT_EQ(bias.n_hills(), 1u);
    EXPECT_DOUBLE_EQ(bias.last_bias_energy(), 1);
    f.span(kAtom_x)[1] = 2.25;
    f.meta.get(kStress)[0] = 0;
    f.begin_resolution_window(cpu::kResolveBudgetPerLaunch);
    bias.launch({ctx, f, 0, 0, true, true});
    EXPECT_NO_THROW(f.end_resolution_window("metadynamics"));
    EXPECT_NEAR(f.span(kAtom_fx)[1], std::exp(-0.125), 1e-13);
    EXPECT_NEAR(f.meta.get(kStress)[0], 2.25 * std::exp(-0.125), 1e-13);
    f.span(kAtom_y)[2] = 3;
    ctx.exec.initializing_forces = true;
    bias.launch({ctx, f});
    EXPECT_DOUBLE_EQ(bias.last_bias_energy(), 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], 0);
}
} // namespace
