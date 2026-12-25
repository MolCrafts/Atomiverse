#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/lj_pme.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using namespace ATV::longrange;

TEST(PairLJPME, ConstructorRejectsInconsistentSplit) {
    const std::vector<LJTypeCoeff> rows = {{0, 0, 1., 1.}};
    EXPECT_THROW(cpu::PairLJPME(rows, 3., 0., {8, 8, 8}),
                 std::invalid_argument);
    EXPECT_THROW(cpu::PairLJPME(rows, 3., .5, {4, 8, 8}),
                 std::invalid_argument);
    EXPECT_THROW(cpu::PairLJPME(rows, 3., .5, {8, 8, 8}, 8),
                 std::invalid_argument);
    EXPECT_THROW(cpu::PairLJPME({{0, 0, 1., 1., 4.}}, 3., .5, {8, 8, 8}),
                 std::invalid_argument);
}

TEST(PairLJPME, BuildRejectsMissingDiagonalAndShortBox) {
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

TEST(PairLJPME, LaunchPreservesUnrequestedFieldsForIndefiniteCrossMatrix) {
    cpu::Context ctx;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_x)[i] = i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_fx)[i] = 42;
    }
    f.meta.get(kStress)[0] = 13;
    // B = [[4,8],[8,4]]. At small alpha all nonzero modes underflow.
    cpu::PairLJPME pair({{0, 0, 1., 1.}, {1, 1, 1., 1.}, {0, 1, 2., 1.}}, 3.,
                        .01, {8, 8, 8}, 5, LJMix::geometric,
                        LJPart::reciprocal);
    pair.build({ctx, f});
    f.meta.get(kEnergy) = f.meta.get(kEnergyPair) = 0;
    pair.launch({ctx, f, 0, 0, false, false});
    const double expected =
        8e-12 / 12 - std::pow(units::pi, 1.5) * 24e-6 / 6000;
    EXPECT_NEAR(f.meta.get(kEnergy), expected, 1e-21);
    EXPECT_EQ(f.meta.get(kEnergyPair), f.meta.get(kEnergy));
    EXPECT_EQ(f.span(kAtom_fx)[0], 42);
    EXPECT_EQ(f.meta.get(kStress)[0], 13);
}

TEST(PairLJPME, RespaTermSchedulesStandaloneMeshAtKspaceLevel) {
    for (auto part : {LJPart::real, LJPart::full, LJPart::reciprocal}) {
        cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .5, {8, 8, 8}, 5,
                            LJMix::geometric, part);
        EXPECT_EQ(pair.respa_term(), part == LJPart::reciprocal
                                         ? md::RespaTerm::kspace
                                         : md::RespaTerm::pair);
    }
}

TEST(PairLJPME, LaunchRejectsNonfiniteMeshCoordinates) {
    cpu::Context ctx;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0;
    cpu::PairLJPME pair({{0, 0, 1., 1.}}, 3., .5, {8, 8, 8}, 5,
                        LJMix::geometric, LJPart::reciprocal);
    pair.build({ctx, f});
    for (double value : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
        f.span(kAtom_y)[0] = value;
        EXPECT_THROW(pair.launch({ctx, f, 0, 0, false, false}),
                     std::invalid_argument);
    }
}
