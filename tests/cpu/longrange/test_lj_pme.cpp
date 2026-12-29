#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/lj_pme.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using namespace ATV::longrange;

TEST(PairLJPME, ConstructorRejectsInconsistentSplit)
{
    const std::vector<LJTypeCoeff> rows = {{0, 0, 1., 1.}};
    EXPECT_THROW(cpu::PairLJPME(rows, 3., 0., {8, 8, 8}), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJPME(rows, 3., .5, {4, 8, 8}), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJPME(rows, 3., .5, {8, 8, 8}, 8), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJPME({{0, 0, 1., 1., 4.}}, 3., .5, {8, 8, 8}), std::invalid_argument);
}

TEST(PairLJPME, BuildRejectsMissingDiagonalAndShortBox)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .5, {8, 8, 8});
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = 1;
    EXPECT_THROW(pair.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_type)[0] = 0;
    f.box = cpu::Box::cubic(6);
    EXPECT_THROW(pair.build({ctx, f}), std::invalid_argument);
}

TEST(PairLJPME, LaunchPreservesUnrequestedFieldsForIndefiniteCrossMatrix)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_x)[i] = i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_fx)[i] = 42;
    }
    f.meta.get(kStress)[0] = 13;
    // B = [[4,8],[8,4]]. At small alpha all nonzero modes underflow.
    cpu::PairLJPME pair({{0, 0, 1., 1.}, {1, 1, 1., 1.}, {0, 1, 2., 1.}}, 3., .01, {8, 8, 8}, 5, LJMix::geometric,
                        LJPart::reciprocal);
    pair.build({ctx, f});
    f.meta.get(kEnergy) = f.meta.get(kEnergyPair) = 0;
    pair.launch({ctx, f, 0, 0, false, false});
    const double expected = 8e-12 / 12 - std::pow(units::pi, 1.5) * 24e-6 / 6000;
    EXPECT_NEAR(f.meta.get(kEnergy), expected, 1e-21);
    EXPECT_EQ(f.meta.get(kEnergyPair), f.meta.get(kEnergy));
    EXPECT_EQ(f.span(kAtom_fx)[0], 42);
    EXPECT_EQ(f.meta.get(kStress)[0], 13);
}

TEST(PairLJPME, RespaTermSchedulesStandaloneMeshAtKspaceLevel)
{
    for (auto part : {LJPart::real, LJPart::full, LJPart::reciprocal})
    {
        cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .5, {8, 8, 8}, 5, LJMix::geometric, part);
        EXPECT_EQ(pair.respa_term(), part == LJPart::reciprocal ? md::RespaTerm::kspace : md::RespaTerm::pair);
    }
}

TEST(PairLJPME, LaunchRejectsNonfiniteMeshCoordinates)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0;
    cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .5, {8, 8, 8}, 5, LJMix::geometric, LJPart::reciprocal);
    pair.build({ctx, f});
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        f.span(kAtom_y)[0] = value;
        EXPECT_THROW(pair.launch({ctx, f, 0, 0, false, false}), std::invalid_argument);
    }
}

TEST(PairLJPME, BuildRejectsShortFaceEvenWithLongEdges)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_type)[0] = 0;
    auto cell = cpu::Box::cubic(7).cell();
    cell(0, 1) = 5;
    f.box.set_cell(cell);
    // |a|=|c|=7 and |b|=sqrt(74), but the x face height is 49/sqrt(74).
    for (auto part : {LJPart::real, LJPart::reciprocal, LJPart::full})
    {
        cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .5, {9, 9, 9}, 5, LJMix::geometric, part);
        EXPECT_THROW(pair.build({ctx, f}), std::invalid_argument);
    }
}

TEST(PairLJPME, LaunchRefreshesAtFixedVolumeForShearAndReplacement)
{
    cpu::Context ctx;
    cpu::Frame first(1);
    cpu::Frame second(1);
    auto cell = cpu::Box::cubic(10).cell();
    const auto shear = [&](cpu::Frame& f, double tilt) {
        cell(0, 1) = tilt;
        f.box.set_cell(cell);
        f.span(kAtom_type)[0] = 0;
        f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0;
    };
    shear(first, 2);
    shear(second, -2);
    ASSERT_EQ(first.box.revision(), second.box.revision());
    // Reflection of x reverses Wxy exactly on an odd mesh. An atom at
    // the origin has unchanged assignment, so only the kernel can do this.
    cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .4, {15, 15, 15}, 5, LJMix::geometric, LJPart::reciprocal);
    pair.build({ctx, first});
    const auto xy = [&](cpu::Frame& f) {
        f.meta.get(kStress)[3] = 0;
        pair.launch({ctx, f, 0, 0, false, true});
        return f.meta.get(kStress)[3];
    };
    const double initial = xy(first);
    ASSERT_GT(std::abs(initial), 1e-10);
    EXPECT_NEAR(xy(second), -initial, 1e-15);
    shear(second, 2);
    EXPECT_NEAR(xy(second), initial, 1e-15);
    shear(second, -2);
    EXPECT_NEAR(xy(second), -initial, 1e-15);
}

TEST(PairLJPME, LaunchRevalidatesRevisedCellBeforeCachingIt)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = 0;
    cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .5, {9, 9, 9}, 5, LJMix::geometric, LJPart::reciprocal);
    pair.build({ctx, f});
    f.box = cpu::Box(f.box.cell(), {true, true, false});
    EXPECT_THROW(pair.launch({ctx, f}), std::invalid_argument);
    EXPECT_THROW(pair.launch({ctx, f}), std::invalid_argument);
}

TEST(PairLJPME, LaunchIncludesOnlyZeroModeInLongWavelengthVirial)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    auto cell = cpu::Box::cubic(10).cell();
    cell(0, 1) = 2;
    f.box.set_cell(cell);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0;
    f.span(kAtom_fx)[0] = 42;
    f.meta.get(kEnergy) = 0;
    f.meta.get(kStress) = {};
    // For alpha=.01 the first nonzero mode has b² >= 100π².
    cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .01, {9, 9, 9}, 5, LJMix::geometric, LJPart::reciprocal);
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, false, true});
    const double zero = -std::pow(units::pi, 1.5) * 4e-6 / 6000;
    for (int d = 0; d < 6; ++d)
        EXPECT_NEAR(f.meta.get(kStress)[d], d < 3 ? zero : 0., 1e-21);
    EXPECT_NEAR(f.meta.get(kEnergy) - zero, 4e-12 / 12, 1e-21);
    EXPECT_EQ(f.span(kAtom_fx)[0], 42);
}
