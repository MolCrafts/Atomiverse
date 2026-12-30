#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/angle_gaussian.h"
#include "cpu/potentials/energy_term_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;

struct AngleGaussian : testing::Test
{
    cpu::Context ctx;
    cpu::Frame frame = atv_test::potentials::make_pe_fragment();

    void SetUp() override
    {
        ctx.units = units::UnitSystem::lj();
        // Unit legs along x and y give Fy(i) = Fx(k) = Wxy = dU/dtheta.
        frame.span(kAtom_x)[0] = 1;
        frame.span(kAtom_x)[1] = frame.span(kAtom_x)[2] = 0;
        frame.span(kAtom_y)[2] = 1;
        frame.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleGaussian, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleGaussian({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleGaussian({1, 2}, {{{1, 1, 0}}}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleGaussian({1}, {{}}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleGaussian({1}, {{{1, 1, NAN}}}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleGaussian({1}, {{{1, 1e-200, 0}}}), std::invalid_argument);
    for (double bad : {0., -1., static_cast<double>(NAN), static_cast<double>(INFINITY)})
    {
        EXPECT_THROW(cpu::AngleGaussian({bad}, {{{1, 1, 0}}}), std::invalid_argument);
        EXPECT_THROW(cpu::AngleGaussian({1}, {{{bad, 1, 0}}}), std::invalid_argument);
        EXPECT_THROW(cpu::AngleGaussian({1}, {{{1, bad, 0}}}), std::invalid_argument);
    }
}

TEST_F(AngleGaussian, LaunchSinglePeakRetainsNormalizationAndHonorsRequests)
{
    // At d=1/2 and w=1, U/T=1/2 + log(sqrt(pi/2)/A), U'/T=2 for any area.
    for (double area : {0.25, 2.})
    {
        cpu::AngleGaussian angle({3}, {{{area, 1, std::numbers::pi / 2 - 0.5}}});
        angle.build({ctx, frame});
        for (bool force : {false, true})
        {
            for (bool virial : {false, true})
            {
                frame.meta.get(kEnergy) = 1;
                frame.meta.get(kEnergyAngle) = 0;
                frame.meta.get(kStress).fill(0);
                frame.span(kAtom_fy)[0] = frame.span(kAtom_fx)[2] = 0;
                angle.launch({ctx, frame, 0, 0, force, virial});
                const double energy = 3 * (0.5 + std::log(std::sqrt(std::numbers::pi / 2) / area));
                EXPECT_NEAR(frame.meta.get(kEnergyAngle), energy, 1e-14);
                EXPECT_NEAR(frame.meta.get(kEnergy), 1 + energy, 1e-14);
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], force ? 6 : 0);
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], force ? 6 : 0);
                EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], virial ? 6 : 0);
            }
        }
        angle.destroy({ctx, frame});
    }
}

TEST_F(AngleGaussian, LaunchRetainsDominantPeakInDeepTail)
{
    // Even the largest density underflows. Its exponent is -2048 and
    // the other two contributions are less than exp(-6000) relative to it.
    constexpr double center = std::numbers::pi / 2 - 1;
    cpu::AngleGaussian angle({1}, {{{1, 1. / 64, center}, {1, 1. / 32, center}, {1, 1. / 128, center}}});
    angle.build({ctx, frame});
    angle.launch({ctx, frame, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), 2048 + std::log(std::sqrt(std::numbers::pi / 2) / 32));
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 4096);
}

TEST_F(AngleGaussian, LaunchFloorsOnlyForceDenominator)
{
    // At theta=atan(y) the projected force is 4 theta sin(theta) / 0.001.
    constexpr double y = 1. / 4096;
    frame.span(kAtom_x)[2] = 1;
    frame.span(kAtom_y)[2] = y;
    cpu::AngleGaussian angle({1}, {{{1, 1, 0}}});
    angle.build({ctx, frame});
    angle.launch({ctx, frame, 0, 0, true, true});
    const double theta = std::atan(y);
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 2 * theta * theta + 0.5 * std::log(std::numbers::pi / 2), 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 4000 * theta * std::sin(theta), 1e-12);
}

TEST_F(AngleGaussian, LaunchFoldedAngleProjectsToZero)
{
    frame.span(kAtom_x)[2] = 2;
    frame.span(kAtom_y)[2] = 0;
    cpu::AngleGaussian angle({1}, {{{1, 1, 1}}});
    angle.build({ctx, frame});
    angle.launch({ctx, frame, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), 2 + 0.5 * std::log(std::numbers::pi / 2));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(frame.span(key)[i], 0);
    }
    for (double value : frame.meta.get(kStress))
        EXPECT_EQ(value, 0);
}

TEST_F(AngleGaussian, LaunchRejectsCoincidentMinimumImages)
{
    frame.span(kAtom_y)[2] = 40;
    cpu::AngleGaussian angle({1}, {{{1, 1, 0}}});
    angle.build({ctx, frame});
    EXPECT_THROW(angle.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(AngleGaussian, LaunchRejectsNonrepresentableEnergy)
{
    cpu::AngleGaussian angle({std::numeric_limits<double>::max()}, {{{1, 1, 0}}});
    angle.build({ctx, frame});
    EXPECT_THROW(angle.launch({ctx, frame, 0, 0}), std::overflow_error);
}

TEST_F(AngleGaussian, BuildRebindsReferenceTemperature)
{
    cpu::AngleGaussian angle({300}, {{{1, 1, std::numbers::pi / 2 - 0.5}}});
    for (const auto* style : {"lj", "metal"})
    {
        ctx.units = units::from_style(style);
        frame.meta.get(kStress).fill(0);
        angle.build({ctx, frame});
        angle.launch({ctx, frame, 0, 0, false, true});
        EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 600 * ctx.units.boltzmann_constant());
        angle.destroy({ctx, frame});
    }
}
} // namespace
