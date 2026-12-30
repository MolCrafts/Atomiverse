#include "atomiverse/cpu/potentials/bond_table.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
namespace
{
struct BondTable : testing::Test
{
    cpu::Frame f{3};
    cpu::Context ctx;
    cpu::BondTable bond{{{1, 2, 3}, {1, 1.25, 3}}, {{1, 4, 9}, {1, 1.5625, 9}}, {{4, 3, 1}, {-2, -2.5, -6}}, 3};
    void SetUp() override
    {
        f.box = cpu::Box::cubic(16);
        f.rebuild_tag_index(0, 3);
        f.add_bond(0, 1, 0);
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }
    void TearDown() override { bond.destroy({ctx, f}); }
};
TEST_F(BondTable, ConstructorRejectsInvalidSamples)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& x : {std::vector<double>{1, 1}, {2, 1}, {-1, 1}, {1, nan}, {1}})
    {
        EXPECT_THROW(cpu::BondTable({x}, {{1, 2}}, {{1, 2}}, 3), std::invalid_argument);
    }
    EXPECT_THROW(cpu::BondTable({{1, 2}}, {{1, 2}}, {{1, 2}}, 2), std::invalid_argument);
    EXPECT_THROW(cpu::BondTable({{1, 2}}, {{1, nan}}, {{1, 2}}, 3), std::invalid_argument);
    EXPECT_THROW(cpu::BondTable({{1, 2}}, {{1, 2}}, {{1, 2}}, 3, {std::array{nan, 1.}}), std::invalid_argument);
}
TEST_F(BondTable, LaunchAccumulatesIndependentForcesAndResampledPeriodicVirial)
{
    f.add_bond(1, 2, 1);
    f.span(kAtom_x)[0] = 14.5;
    f.span(kAtom_x)[2] = 2;
    bond.launch({ctx, f, 0, 0, true, true});
    // Linear interpolation of type zero gives E=2.5 and outward F=3.5.
    // Type one resamples the quadratic at r=2 between irregular knots.
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 6.5);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyBond), 6.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -3.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 7.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -4);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -2.75);
}
TEST_F(BondTable, LaunchExtrapolatesOnlyWithinOpenEndCells)
{
    for (auto [r, e] : {std::pair{0.5, -0.5}, {1., 1.}, {3., 9.}, {3.5, 12.5}})
    {
        f.meta.get(kEnergy) = 0;
        f.span(kAtom_x)[0] = r;
        bond.launch({ctx, f, 0, 0});
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), e);
    }
    for (double r : {0., 4., std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_x)[0] = r;
        EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    }

    // The reciprocal of 49/64 rounds down.
    cpu::BondTable table{{{1.5, 2.265625, 3.03125}}, {{1, 4, 9}}, {{4, 3, 1}}, 3};
    table.build({ctx, f});
    for (double limit : {0.734375, 3.796875})
    {
        f.span(kAtom_x)[0] = limit;
        EXPECT_THROW(table.launch({ctx, f, 0, 0}), std::runtime_error);
        f.span(kAtom_x)[0] = std::nextafter(limit, 2.);
        EXPECT_NO_THROW(table.launch({ctx, f, 0, 0}));
    }
    table.destroy({ctx, f});
}
TEST_F(BondTable, LaunchRejectsMissingTypesAndPartners)
{
    f.span(kAtom_bond_type)(0, 0) = 2;
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_bond_type)(0, 0) = 0;
    f.span(kAtom_bond_atom)(0, 0) = 123;
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
}
TEST_F(BondTable, ConstructorRejectsUnknownLookupAndUnrepresentableSplines)
{
    EXPECT_THROW(cpu::BondTable({{1, 2}}, {{1, 2}}, {{1, 2}}, 3, {}, "cubic"), std::invalid_argument);
    const double huge = std::numeric_limits<double>::max();
    EXPECT_THROW(cpu::BondTable({{1, 2}}, {{-huge, huge}}, {{0, 0}}, 3, {}, "spline"), std::invalid_argument);
    // The first step rounds up, then the middle two lookup radii coincide.
    const double ulp = std::numeric_limits<double>::epsilon();
    EXPECT_THROW(cpu::BondTable({{1, 1 + 2 * ulp}}, {{0, 0}}, {{0, 0}}, 4, {}, "spline"), std::invalid_argument);
}
TEST_F(BondTable, LaunchRejectsInvalidBondCounts)
{
    const int slots = static_cast<int>(f.meta.get(kBondPerAtom));
    for (int count : {-1, slots + 1})
    {
        f.span(kAtom_num_bond)[0] = count;
        EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    }
}
TEST_F(BondTable, LaunchReproducesIndependentCubicsAcrossEndCells)
{
    // Clamped splines reproduce cubics. E = r³, F = -3r² + (r-1)(r-2)(r-3).
    // E' = -F at the endpoints and r=2. F' = -6r + 3(r-2)² - 1.
    cpu::BondTable table{{{1, 1.5, 3}}, {{1, 3.375, 27}}, {{-3, -6.375, -27}}, 5, {std::array{-4., -16.}}, "spline"};
    table.build({ctx, f});
    for (double r : {0.75, 1., 1.375, 2.25, 3., 3.25})
    {
        f.span(kAtom_x)[0] = r;
        const double force = -3 * r * r + (r - 1) * (r - 2) * (r - 3);
        for (bool scatter : {false, true})
        {
            for (bool stress : {false, true})
            {
                f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = 0;
                f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
                f.meta.get(kStress)[0] = 0;
                table.launch({ctx, f, 0, 0, scatter, stress});
                EXPECT_NEAR(f.meta.get(kEnergy), r * r * r, 1e-12);
                EXPECT_NEAR(f.meta.get(kEnergyBond), r * r * r, 1e-12);
                EXPECT_NEAR(f.span(kAtom_fx)[0], scatter ? force : 0., 1e-12);
                EXPECT_NEAR(f.span(kAtom_fx)[1], scatter ? -force : 0., 1e-12);
                EXPECT_NEAR(f.meta.get(kStress)[0], stress ? r * force : 0., 1e-12);
            }
        }
    }
    table.destroy({ctx, f});
}
TEST_F(BondTable, LaunchRejectsSplineDistancesOutsideOpenEnvelope)
{
    cpu::BondTable table{{{1, 3}}, {{1, 9}}, {{-2, -6}}, 5, {}, "spline"};
    table.build({ctx, f});
    for (double r : {0., 0.5, 3.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_x)[0] = r;
        EXPECT_THROW(table.launch({ctx, f, 0, 0}), std::runtime_error);
    }
    table.destroy({ctx, f});
}
} // namespace
