/// @file tests/cpu/bias/test_harmonic_bias.cpp
/// @brief Unit tests of `cpu::bias::HarmonicBias` (cpu/bias/harmonic_bias.h),
///        driven through a `DistanceCV`.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"

#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

using namespace ATV;

TEST(HarmonicBias, ConstructorRejectsInvalidWindows)
{
    using cpu::bias::DistanceCV;
    using cpu::bias::HarmonicBias;
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(HarmonicBias(nullptr, 1, 0, 2), std::invalid_argument);
    EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), 1, std::nullopt, std::nullopt),
                 std::invalid_argument);
    EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), 1, 2, 2), std::invalid_argument);
    EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), 1, 2, 1), std::invalid_argument);
    for (double value : {nan, inf, -inf})
    {
        EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), value, 0), std::invalid_argument);
        EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), 1, value), std::invalid_argument);
        EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), 1, value, std::nullopt), std::invalid_argument);
        EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), 1, std::nullopt, value), std::invalid_argument);
    }
}

TEST(HarmonicBias, LaunchRejectsUndefinedCoordinateEvenInsideAnOpenWindow)
{
    struct Undefined : cpu::bias::DistanceCV
    {
        using DistanceCV::DistanceCV;
        double evaluate(const cpu::Frame& /*frame*/, double* /*grad*/) const override
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
    };
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    cpu::Context ctx;
    cpu::bias::HarmonicBias bias(std::make_unique<Undefined>(1, 2), 2, 1, std::nullopt);
    bias.build({ctx, f});
    EXPECT_THROW(bias.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(HarmonicBias, LaunchClearsViolationAtBothWallsAndPreservesOtherContributions)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[0] = 7;
    f.span(kAtom_tag)[1] = 3;
    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::DistanceCV>(7, 3), 2, 2, 4);
    cpu::Context ctx;
    bias.build({ctx, f});
    cpu::LaunchContext launch{ctx, f, 0, 0};
    // Along +x, F_1 = -k d, W_xx = x F_1. The other evaluator
    // has already contributed E = 4, F_1 = 6 and W_xx = 9.
    for (const auto& [x, d] : {std::pair{1, -1}, {2, 0}, {5, 1}, {4, 0}, {3, 0}})
    {
        f.span(kAtom_x)[1] = x;
        for (bool force : {false, true})
        {
            launch.forces_requested = force;
            launch.stress_requested = !force;
            f.span(kAtom_fx)[1] = 6;
            f.meta.get(kEnergy) = 4;
            f.meta.get(kStress)[0] = 9;
            bias.launch(launch);
            EXPECT_DOUBLE_EQ(bias.last_cv(), x);
            EXPECT_DOUBLE_EQ(bias.last_bias_energy(), d * d);
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 4 + d * d);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], force ? 6 - 2 * d : 6);
            EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], force ? 9 : 9 - 2 * d * x);
        }
    }
}

TEST(HarmonicWindows, ConstructorRequiresTaggedTupleWindows)
{
    using namespace cpu::bias;
    EXPECT_THROW(HarmonicWindows(std::vector<std::shared_ptr<HarmonicBias>>{}), std::invalid_argument);
    EXPECT_THROW(HarmonicWindows({nullptr}), std::invalid_argument);
    cpu::Frame reference(1);
    reference.span(kAtom_tag)[0] = 1;
    auto rmsd = std::make_shared<HarmonicBias>(std::make_unique<RmsdCV>(reference), 2, 1);
    EXPECT_THROW(HarmonicWindows({rmsd}), std::invalid_argument);
    auto contacts = std::make_shared<HarmonicBias>(CoordinationCV(2.5, 7.5), 2, 1);
    EXPECT_THROW(HarmonicWindows({contacts}), std::invalid_argument);
}

TEST(HarmonicWindows, ConstructorRejectsOverriddenLaunch)
{
    using namespace cpu::bias;
    struct Custom : HarmonicBias
    {
        using HarmonicBias::HarmonicBias;
        void launch(const cpu::LaunchContext& /*ctx*/) override {}
    };
    auto custom = std::make_shared<Custom>(std::make_unique<DistanceCV>(1, 2), 2, 1);
    EXPECT_THROW(HarmonicWindows({custom}), std::invalid_argument);
}

TEST(HarmonicWindows, WindowsPreservesOrderAndRepeatedEntries)
{
    using namespace cpu::bias;
    auto first = std::make_shared<HarmonicBias>(std::make_unique<DistanceCV>(1, 2), 2, 1);
    auto second = std::make_shared<HarmonicBias>(std::make_unique<DistanceCV>(2, 3), 2, 4);
    const HarmonicWindows group({first, second, first});
    ASSERT_EQ(group.windows().size(), 3U);
    EXPECT_EQ(group.windows()[0], first);
    EXPECT_EQ(group.windows()[1], second);
    EXPECT_EQ(group.windows()[2], first);
}

TEST(HarmonicWindows, LaunchResolvesTheUnionAfterReordering)
{
    using namespace cpu::bias;
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_tag)[i] = i + 1;
    f.span(kAtom_x)[1] = 2;
    f.span(kAtom_x)[2] = 5;
    auto left = std::make_shared<HarmonicBias>(std::make_unique<DistanceCV>(1, 2), 2, 3, std::nullopt);
    auto right = std::make_shared<HarmonicBias>(std::make_unique<DistanceCV>(2, 3), 2, 1, 4);
    HarmonicWindows batch({left, right});
    cpu::Context ctx;
    batch.build({ctx, f});
    f.set_nghost(0);
    batch.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(left->last_cv(), 2);
    EXPECT_DOUBLE_EQ(right->last_cv(), 3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 2);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.clear_tag_index();
    batch.launch({ctx, f, 0, 0});
    // The first pair reverses and the second is now 1 beyond the upper wall.
    EXPECT_DOUBLE_EQ(right->last_cv(), 5);
    EXPECT_DOUBLE_EQ(right->last_bias_energy(), 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -2);
    f.span(kAtom_tag)[3] = 1;
    f.clear_tag_index();
    EXPECT_THROW(batch.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_tag)[3] = 4;
    f.span(kAtom_tag)[2] = 4;
    f.clear_tag_index();
    EXPECT_THROW(batch.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(HarmonicBias, LaunchAddsEnergyAndForce)
{
    cpu::Frame f(64);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 2.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
    }
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;

    auto cv = std::make_unique<cpu::bias::DistanceCV>(1, 2);
    const double k = 2.0;
    const double center = 3.0;
    cpu::bias::HarmonicBias bias(std::move(cv), k, center);
    cpu::Context ctx;
    bias.build({ctx, f});
    f.begin_resolution_window(cpu::kResolveBudgetPerLaunch);
    bias.launch({ctx, f, 0, 0});
    EXPECT_NO_THROW(f.end_resolution_window("harmonic_bias"));

    // ξ=2, d=-1, U=0.5*k*1=1
    EXPECT_NEAR(bias.last_cv(), 2.0, 1e-12);
    EXPECT_NEAR(f.meta.get(kEnergy), 1.0, 1e-12);
    // F = −k d ∇ξ; d=ξ−ξ0=−1 → −k d = +2; ∇ξ_0=−1 → fx0=−2; ∇ξ_1=+1 → fx1=+2.
    EXPECT_NEAR(f.span(kAtom_fx)[0], -2.0, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 2.0, 1e-12);
}

TEST(HarmonicBias, LaunchReusesColumnsUntilStorageChanges)
{
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_tag)[2] = 3;
    f.span(kAtom_y)[2] = 1;
    f.span(kAtom_x)[1] = 2;
    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::DistanceCV>(1, 2), 2, 3);
    cpu::Context ctx;
    cpu::bias::HarmonicBias angle(std::make_unique<cpu::bias::AngleCV>(2, 1, 3), 2, units::pi / 2 - 0.5);
    bias.build({ctx, f});
    angle.build({ctx, f});
    bias.launch({ctx, f, 0, 0});
    // Switching tuple extent must retain the resolved input and output spans.
    f.begin_resolution_window(0);
    angle.launch({ctx, f, 0, 0});
    bias.launch({ctx, f, 0, 0});
    EXPECT_NO_THROW(f.end_resolution_window("harmonic_bias"));

    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 1);
    auto& atoms = f.block("atoms");
    atoms = cpu::Block(atoms);
    f.span(kAtom_x)[1] = 4;
    f.span(kAtom_fx)[1] = 0;
    bias.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(bias.last_cv(), 4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -2);
}

TEST(HarmonicBias, LaunchSkipsForceWhenForcesNotRequested)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_x)[1] = 2.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;

    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::DistanceCV>(1, 2), 2.0, 3.0);
    cpu::Context ctx;
    bias.build({ctx, f});
    cpu::LaunchContext lctx{ctx, f, 0, 0};
    lctx.forces_requested = false;
    bias.launch(lctx);
    EXPECT_NEAR(f.meta.get(kEnergy), 1.0, 1e-12);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0.0);
    EXPECT_EQ(f.span(kAtom_fx)[1], 0.0);
}

TEST(HarmonicBias, LaunchGatesStressIndependentlyAndAccumulatesOnlyBias)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_tag)[0] = 7;
    f.span(kAtom_tag)[1] = 3;
    f.span(kAtom_x)[0] = 9;
    f.span(kAtom_x)[1] = 1;
    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::DistanceCV>(7, 3), 2, 3);
    cpu::Context ctx;
    bias.build({ctx, f});
    cpu::LaunchContext launch{ctx, f, 0, 0};
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            launch.forces_requested = force;
            launch.stress_requested = stress;
            f.span(kAtom_fx)[0] = 5;
            f.span(kAtom_fx)[1] = 6;
            f.meta.get(kEnergy) = 4;
            f.meta.get(kStress)[0] = 9;
            bias.launch(launch);
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 5);
            EXPECT_DOUBLE_EQ(bias.last_bias_energy(), 1);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], force ? 3 : 5);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], force ? 8 : 6);
            EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], stress ? 13 : 9);
        }
    }
}

TEST(HarmonicBias, LaunchUsesOverriddenDenseGradientWithoutInferringStress)
{
    struct Custom : cpu::bias::DistanceCV
    {
        using DistanceCV::DistanceCV;
        double evaluate(const cpu::Frame& f, double* grad) const override
        {
            if (grad)
                std::fill_n(grad, 3 * f.nlocal(), 1.);
            return 2;
        }
    };
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 7;
    f.span(kAtom_tag)[1] = 3;
    f.span(kAtom_x)[0] = 1;
    f.span(kAtom_fx)[0] = 0;
    f.meta.get(kStress)[0] = 4;
    cpu::bias::HarmonicBias bias(std::make_unique<Custom>(7, 3), 2, 3);
    cpu::Context ctx;
    bias.build({ctx, f});
    bias.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 4);
}

TEST(HarmonicBias, LaunchProjectsRightAngleGradientAndShear)
{
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 3; ++i)
        f.span(kAtom_tag)[i] = i + 1;
    f.span(kAtom_x)[0] = 1;
    f.span(kAtom_y)[2] = 1;
    cpu::Context ctx;
    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::AngleCV>(1, 2, 3), 2, units::pi / 2 - 0.5);
    bias.build({ctx, f});
    bias.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(bias.last_bias_energy(), 0.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[1], -1);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 1);
}

TEST(HarmonicBias, LaunchUsesPrincipalTorsionAndUnwrappedSpringDisplacement)
{
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_tag)[i] = i + 1;
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_x)[2] = f.span(kAtom_x)[3] = 1;
    f.span(kAtom_y)[3] = -1;
    constexpr double h = 1e-4;
    f.span(kAtom_z)[3] = -h;
    cpu::Context ctx;
    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::DihedralCV>(1, 2, 3, 4), 2, 3.1);
    bias.build({ctx, f});
    bias.launch({ctx, f, 0, 0});
    const double phi = -units::pi + std::atan(h);
    const double d = phi - 3.1;
    EXPECT_NEAR(bias.last_cv(), phi, 1e-12);
    EXPECT_NEAR(bias.last_bias_energy(), d * d, 1e-12);
    const double shear = 2 * d * h * h / (1 + h * h);
    EXPECT_NEAR(f.meta.get(kStress)[5], shear, 1e-9 * std::abs(shear));
    cpu::bias::DihedralCV cv(1, 2, 3, 4);
    cv.build(f);
    double grad[12];
    cv.evaluate(f, grad);
    for (int i = 0; i < 4; ++i)
    {
        const double* g = grad + 3 * static_cast<std::ptrdiff_t>(i);
        EXPECT_NEAR(f.span(kAtom_fx)[i], -2 * d * g[0], 1e-12);
        EXPECT_NEAR(f.span(kAtom_fy)[i], -2 * d * g[1], 1e-12);
        EXPECT_NEAR(f.span(kAtom_fz)[i], -2 * d * g[2], 1e-12);
    }
}

TEST(HarmonicBias, BuildRejectsDistributedRmsd)
{
    cpu::Frame f(1);
    cpu::Context ctx;
    ctx.mpi_size = 2;
    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::RmsdCV>(f), 1, 0);
    EXPECT_THROW(bias.build({ctx, f}), std::invalid_argument);
}

TEST(HarmonicBias, LaunchAddsSelectedRmsdVirialIndependentlyOfForce)
{
    cpu::Frame ref(2);
    ref.span(kAtom_tag)[0] = 7;
    ref.span(kAtom_tag)[1] = 4;
    // Coincident reference, current separation (2,-4,4), RMSD 3.
    cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::RmsdCV>(ref), 3, 1);
    cpu::Frame f(3);
    f.span(kAtom_tag)[0] = 4;
    f.span(kAtom_tag)[1] = 9;
    f.span(kAtom_tag)[2] = 7;
    f.span(kAtom_x)[0] = 102;
    f.span(kAtom_y)[0] = 96;
    f.span(kAtom_z)[0] = 104;
    f.span(kAtom_x)[2] = f.span(kAtom_y)[2] = f.span(kAtom_z)[2] = 100;
    cpu::Context ctx;
    bias.build({ctx, f});
    // F on tag 4 is (-1,2,-2).
    constexpr double w[] = {-2, -8, -8, 4, -4, 8};
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            for (auto col : {f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)})
                std::fill_n(col.data(), 3, 5.);
            f.meta.get(kEnergy) = 2;
            auto& v = f.meta.get(kStress);
            std::fill_n(v.begin(), 6, 10.);
            bias.launch({ctx, f, 0, 0, force, stress});
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 8);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], force ? 4 : 5);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], force ? 3 : 5);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[1], 5);
            for (int i = 0; i < 6; ++i)
                EXPECT_DOUBLE_EQ(v[i], 10 + (stress ? w[i] : 0));
        }
    }
}

TEST(HarmonicBias, ConstructorOwnsCoordinationParameters)
{
    const cpu::bias::HarmonicBias window(cpu::bias::CoordinationCV(2., 7.5), 2.5, 1.25);
    const auto* cv = std::get<const cpu::bias::CoordinationCV*>(window.cv());
    ASSERT_NE(cv, nullptr);
    EXPECT_DOUBLE_EQ(cv->switch_distance(), 2.);
    EXPECT_DOUBLE_EQ(cv->cutoff(), 7.5);
    EXPECT_DOUBLE_EQ(window.k(), 2.5);
    EXPECT_DOUBLE_EQ(window.center(), 1.25);
    EXPECT_EQ(window.lower(), window.center());
    EXPECT_EQ(window.upper(), window.center());
}

TEST(HarmonicBias, CenterRequiresPointWindow)
{
    using namespace cpu::bias;
    const HarmonicBias interval(std::make_unique<DistanceCV>(1, 2), 2, 1, 3);
    const HarmonicBias wall(std::make_unique<DistanceCV>(1, 2), 2, std::nullopt, 3);
    EXPECT_THROW((void)interval.center(), std::domain_error);
    EXPECT_THROW((void)wall.center(), std::domain_error);
}

TEST(HarmonicBias, ConstructorRequiresFiniteCoordinationWindow)
{
    const cpu::bias::CoordinationCV cv(2.5, 7.5);
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(cpu::bias::HarmonicBias(cv, 0, 0), std::invalid_argument);
    EXPECT_THROW(cpu::bias::HarmonicBias(cv, inf, 0), std::invalid_argument);
    EXPECT_THROW(cpu::bias::HarmonicBias(cv, 1, inf), std::invalid_argument);
}

TEST(HarmonicBias, BuildRequiresLocalCoordination)
{
    cpu::bias::HarmonicBias bias(cpu::bias::CoordinationCV(2.5, 7.5), 2.5, 1.25);
    ASSERT_NE(bias.as_neighbor_consumer(), nullptr);
    EXPECT_DOUBLE_EQ(bias.as_neighbor_consumer()->neighbor_cutoff(), 7.5);
    EXPECT_TRUE(bias.requires_full_frame());
    EXPECT_EQ(bias.declare_ghosts().size(), 3U);
    cpu::Frame frame(2);
    cpu::Context ctx;
    ctx.mpi_size = 2;
    EXPECT_THROW(bias.build({ctx, frame}), std::invalid_argument);
}

TEST(HarmonicBias, LaunchRejectsMalformedCoordinationMasks)
{
    for (int width : {1, 2})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(30);
        const unsigned flags = width == 1 ? kColNone : kColMigrate;
        f.block("atoms").insert(cpu::kAtomGroupMask.key,
                                {ColDType::Int, width, ColGroup::Core, 0, flags, kDynamicFieldId});
        // The first two integers look valid when read as a flat array.
        auto mask = f.span(cpu::kAtomGroupMask);
        mask(0, 0) = 1;
        mask.data()[1] = 2;
        f.span(kAtom_x)[1] = 5;
        cpu::Context ctx;
        cpu::NeighborList<> list(7.5, .6);
        list.build({ctx, f});
        list.launch({ctx, f, 0, 0});
        cpu::bias::HarmonicBias bias(cpu::bias::CoordinationCV(2.5, 7.5), 2, 1);
        bias.build({ctx, f});
        EXPECT_THROW(bias.launch({ctx, f, 0, 0}), std::invalid_argument) << "width " << width;
    }
}

TEST(HarmonicBias, LaunchContractsCoordinationOutputsIndependentlyAcrossRebuilds)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(30);
    f.block("atoms").insert(cpu::kAtomGroupMask.key,
                            {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 2; ++i)
    {
        f.span(cpu::kAtomGroupMask)[i] = i + 1;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
    }
    cpu::Context ctx;
    cpu::NeighborList<> list(7.5, .6);
    list.build({ctx, f});
    // At t=1/2, C=1/2, dC/dr=-15/(8*5). With k=2, center=1,
    // the force equals the gradient and xx is r times that gradient.
    cpu::bias::HarmonicBias bias(cpu::bias::CoordinationCV(2.5, 7.5), 2, 1);
    bias.build({ctx, f});
    cpu::LaunchContext pass{ctx, f, 0, 0};
    f.span(kAtom_x)[1] = 1;
    for (double r : {10., 5., 10.})
    {
        f.span(kAtom_x)[0] = 1 + r;
        const auto version = ctx.md.pair_list->version;
        list.launch(pass);
        EXPECT_GT(ctx.md.pair_list->version, version);
        const double contact = r == 5 ? .5 : 0.;
        const double gradient = r == 5 ? -.375 : 0.;
        for (bool forces : {false, true})
        {
            for (bool stress : {false, true})
            {
                pass.forces_requested = forces;
                pass.stress_requested = stress;
                f.meta.get(kEnergy) = 2;
                f.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
                f.span(kAtom_fx)[0] = 3;
                f.span(kAtom_fx)[1] = 4;
                bias.launch(pass);
                EXPECT_NEAR(bias.last_cv(), contact, 1e-10);
                EXPECT_NEAR(f.meta.get(kEnergy), 2 + (contact - 1) * (contact - 1), 1e-10);
                EXPECT_NEAR(f.span(kAtom_fx)[0], 3 + (forces ? gradient : 0), 1e-10);
                EXPECT_NEAR(f.span(kAtom_fx)[1], 4 - (forces ? gradient : 0), 1e-10);
                EXPECT_NEAR(f.meta.get(kStress)[0], 1 + (stress ? r * gradient : 0), 1e-10);
                EXPECT_DOUBLE_EQ(f.meta.get(kStress)[1], 2);
            }
        }
    }
}

#ifdef _OPENMP
TEST(HarmonicBias, LaunchCombinesCoordinationGradientsInChunkOrder)
{
    // One active pair per two rows, separated by 5 A, with 15 A to
    // the next pair. The exact total at the midpoint is N/4.
    constexpr int n = 2048;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(340);
    f.block("atoms").insert(cpu::kAtomGroupMask.key,
                            {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < n; ++i)
    {
        f.span(cpu::kAtomGroupMask)[i] = 1 + i % 2;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = 10 + 20 * ((i / 2) % 16) + 5 * (i % 2);
        f.span(kAtom_y)[i] = 10 + 20 * ((i / 32) % 16);
        const int layer = i / 512;
        f.span(kAtom_z)[i] = 10 + 20 * layer;
    }
    cpu::Context ctx;
    cpu::NeighborList<> list(7.5, .6);
    list.build({ctx, f});
    list.launch({ctx, f, 0, 0});
    const int previous = omp_get_max_threads();
    for (int threads : {1, 2})
    {
        omp_set_num_threads(threads);
        cpu::bias::HarmonicBias bias(cpu::bias::CoordinationCV(2.5, 7.5), 2, n / 4. + .5);
        bias.build({ctx, f});
        std::fill_n(f.span(kAtom_fx).data(), n, 0.);
        f.meta.get(kStress) = {};
        bias.launch({ctx, f, 0, 0});
        EXPECT_NEAR(bias.last_cv(), n / 4., 1e-10);
        EXPECT_NEAR(f.meta.get(kStress)[0], -5 * .375 * (n / 2.), 1e-10);
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(f.span(kAtom_fx)[i], (i % 2 == 0 ? .375 : -.375), 1e-10);
    }
    omp_set_num_threads(previous);
}
#endif

TEST(HarmonicBias, ConstructorRestrictsPeriodicWindowsToFiniteDihedralCenters)
{
    using namespace cpu::bias;
    struct Custom : DihedralCV
    {
        using DihedralCV::DihedralCV;
    };
    EXPECT_THROW(HarmonicBias(std::make_unique<DistanceCV>(1, 2), 2, 0, true), std::invalid_argument);
    EXPECT_THROW(HarmonicBias(std::make_unique<Custom>(1, 2, 3, 4), 2, 0, true), std::invalid_argument);
    EXPECT_THROW(HarmonicBias(std::make_unique<DihedralCV>(1, 2, 3, 4), 2, INFINITY, true), std::invalid_argument);
}

TEST(HarmonicBias, LaunchChoosesPositiveHalfTurnAtAntipode)
{
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_tag)[i] = i + 1;
    f.span(kAtom_y)[0] = f.span(kAtom_y)[3] = 1;
    f.span(kAtom_x)[2] = f.span(kAtom_x)[3] = 1;
    cpu::Context ctx;
    // The endpoint azimuths give s = atan2(z_4, 1) and ds/dz_1 = -1.
    const auto check = [&](double z, double center) {
        SCOPED_TRACE(center);
        f.span(kAtom_z)[3] = z;
        f.span(kAtom_fz)[0] = 0;
        cpu::bias::HarmonicBias bias(std::make_unique<cpu::bias::DihedralCV>(1, 2, 3, 4), 2, center, true);
        ASSERT_TRUE(bias.periodic());
        bias.build({ctx, f});
        bias.launch({ctx, f, 0, 0});
        EXPECT_DOUBLE_EQ(bias.last_cv(), z * units::pi / 4);
        EXPECT_DOUBLE_EQ(bias.last_bias_energy(), units::pi * units::pi);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[0], 2 * units::pi);
    };
    for (double center : {units::pi, -units::pi, 3 * units::pi, -3 * units::pi})
        check(0, center);
    for (double center : {-3 * units::pi / 4, 5 * units::pi / 4})
    {
        check(1, center);
        check(-1, -center);
    }
}
