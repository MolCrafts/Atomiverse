#include "atomiverse/cpu/potentials/improper_inversion_harmonic.h"
#include "support/reference.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;

class ImproperInversionHarmonic : public ::testing::Test
{
  protected:
    cpu::Frame frame{4};
    cpu::Context runtime;
    cpu::ImproperInversionHarmonic term{{3.75}, {17 * std::numbers::pi / 180}};

    void SetUp() override
    {
        // LAMMPS 22 Jul 2025 Update 4, units lj, periodic 12-cube, zero pair,
        // inversion/harmonic 3.75 17, IDs 1 2 3 4. Row 1 of the Python pin
        // table contains pe, eimp, forces by ID, pressure NULL improper times V.
        frame.box = cpu::Box::cubic(12);
        constexpr double xyz[4][3] = {
            {11.75, 0.25, 11.625}, {1, 0.625, 11.375}, {11.25, 1.375, 0.125}, {0, 11.375, 0.375}};
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
        }
        frame.rebuild_tag_index(0, 4);
        frame.add_improper(0, 1, 2, 3, 0);
        term.build({runtime, frame});
    }
    void TearDown() override { term.destroy({runtime, frame}); }
};

TEST_F(ImproperInversionHarmonic, ConstructorRejectsInvalidTables)
{
    using Term = cpu::ImproperInversionHarmonic;
    EXPECT_THROW(Term({}, {}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(Term({std::numeric_limits<double>::infinity()}, {0}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
}

TEST_F(ImproperInversionHarmonic, LaunchMatchesAsymmetricInversion)
{
    term.launch({runtime, frame});
    atv_test::Reference in("improper_inversion_harmonic");
    std::array<double, 20> pin{};
    std::array<double, 20> flat{};
    in(flat, pin);
    EXPECT_NEAR(frame.meta.get(kEnergy), pin[0], 1e-12);
    EXPECT_NEAR(frame.meta.get(kEnergyImproper), pin[1], 1e-12);
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(frame.span(kAtom_fx)[i], pin[2 + 3 * i], 1e-12);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], pin[3 + 3 * i], 1e-12);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], pin[4 + 3 * i], 1e-12);
    }
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(frame.meta.get(kStress)[i], pin[14 + i], 1e-12);
}

TEST_F(ImproperInversionHarmonic, LaunchStressOnlyPreservesForces)
{
    frame.span(kAtom_fx)[0] = 7;
    term.launch({runtime, frame, 0, 0, false, true});
    EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
    EXPECT_NEAR(frame.meta.get(kStress)[3], -1.5865201290255326, 1e-12);
}

TEST_F(ImproperInversionHarmonic, LaunchEnergyOnlyResolvesReorderedRows)
{
    term.launch({runtime, frame, 0, 0, false, false});
    const TagInt order[]{2, 0, 3, 1};
    ASSERT_TRUE(frame.restore_import_order(order, 4));
    term.launch({runtime, frame, 0, 0, false, false});
    EXPECT_NEAR(frame.meta.get(kEnergy), 2 * 2.459084800959136, 1e-12);
    EXPECT_EQ(frame.meta.get(kStress)[0], 0);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 0);
}

TEST_F(ImproperInversionHarmonic, LaunchAtPlaneUsesZeroSlope)
{
    // All three elevations are zero. The constant penalty is K omega0².
    for (int i = 0; i < 4; ++i)
        frame.span(kAtom_z)[i] = 0;
    term.launch({runtime, frame});
    const double target = 17 * std::numbers::pi / 180;
    EXPECT_NEAR(frame.meta.get(kEnergy), 3.75 * target * target, 1e-12);
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(frame.span(kAtom_fx)[i], 0);
        EXPECT_EQ(frame.span(kAtom_fy)[i], 0);
        EXPECT_EQ(frame.span(kAtom_fz)[i], 0);
    }
}

TEST_F(ImproperInversionHarmonic, LaunchRejectsMissingType)
{
    frame.span(kAtom_improper_type)(1, 0) = 1;
    EXPECT_THROW(term.launch({runtime, frame}), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchRetriesMissingPartner)
{
    auto partner = frame.span(kAtom_improper_atom);
    partner(1, 0) = 5;
    EXPECT_THROW(term.launch({runtime, frame}), std::runtime_error);
    partner(1, 0) = 0;
    term.launch({runtime, frame});
    EXPECT_NEAR(frame.meta.get(kEnergy), 2.459084800959136, 1e-12);
}

TEST_F(ImproperInversionHarmonic, LaunchRejectsInvalidCount)
{
    frame.span(kAtom_num_improper)[1] = static_cast<int>(frame.meta.get(kImproperPerAtom)) + 1;
    EXPECT_THROW(term.launch({runtime, frame}), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchRejectsUndefinedPlane)
{
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        frame.span(key)[2] = frame.span(key)[1];
    EXPECT_THROW(term.launch({runtime, frame}), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchResolvesSmallElevations)
{
    // Three unit-radius spokes 120 degrees apart, each at height h above
    // the centre. The plane through two spokes tilts by atan(2h) away
    // from the third, so each elevation is atan(h) + atan(2h).
    constexpr double h = 0x1p-17;
    constexpr double y = std::numbers::sqrt3 / 2;
    const double xyz[4][3] = {{0, 0, 0}, {1, 0, h}, {-0.5, y, h}, {-0.5, -y, h}};
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    term.launch({runtime, frame, 0, 0, true, false});
    const double delta = std::atan(h) + std::atan(2 * h) - 17 * std::numbers::pi / 180;
    const double slope = 1 / (1 + h * h) + 2 / (1 + 4 * h * h);
    EXPECT_NEAR(frame.meta.get(kEnergy), 3.75 * delta * delta, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 7.5 * delta * slope, 1e-12);
    EXPECT_EQ(frame.meta.get(kStress)[2], 0);
}
} // namespace
