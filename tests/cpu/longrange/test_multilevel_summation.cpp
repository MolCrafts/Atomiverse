#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/longrange/multilevel_summation.h"
#include "cpu/longrange/periodic_rocksalt.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;

TEST(MultilevelSummation, ConstructorRejectsInvalidSplit)
{
    constexpr std::array mesh{8, 8, 8};
    for (double a : {0., -1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        EXPECT_THROW(cpu::MultilevelSummation(a, mesh), std::invalid_argument);
    for (int p : {2, 5, 12})
        EXPECT_THROW(cpu::MultilevelSummation(10., mesh, p), std::invalid_argument);
    for (int n : {-1, 0, 3, 12, 1 << 30})
        EXPECT_THROW(cpu::MultilevelSummation(10., {8, n, 8}), std::invalid_argument);
}

TEST(MultilevelSummation, BuildRequiresOpenBox)
{
    cpu::Context ctx;
    cpu::Frame frame(2);
    frame.span(kAtom_charge)[0] = 1.;
    frame.span(kAtom_charge)[1] = -1.;
    cpu::MultilevelSummation term(10., {8, 8, 8}, 4);
    EXPECT_THROW(term.build({ctx, frame}), std::invalid_argument);
    frame.box = cpu::Box::cubic(32.);
    EXPECT_THROW(term.build({ctx, frame}), std::invalid_argument);
}

TEST(MultilevelSummation, LaunchEnergyOnlyPreservesForceAndVirial)
{
    // LAMMPS 2025.7.22.4.0 run 0 pe, metal, f f f, coul/msm 10,
    // table 0, msm 1e-5 mesh 8^3 order 4 cutoff/adjust no pressure/scalar no,
    // dielectric 14.399645/14.399645478487878. Coordinates and charges below.
    cpu::Context ctx;
    ctx.units = units::from_style(units::Style::metal);
    cpu::Frame frame(2);
    frame.box = cpu::Box(Mat3::diagonal(32., 32., 32.), {false, false, false});
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[i] = i == 0 ? 12.25 : 18.75;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 16.;
        frame.span(kAtom_charge)[i] = i == 0 ? 1. : -1.;
        frame.span(kAtom_fx)[i] = 5.;
    }
    cpu::PairList pairs;
    test::build_dense_halflist(frame, pairs);
    pairs.cutoff = 10.;
    ctx.md.pair_list = &pairs;
    cpu::MultilevelSummation term(10., {8, 8, 8}, 4);
    term.build({ctx, frame});
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyPair) = 0.;
    frame.meta.get(kStress)[0] = 7.;
    term.launch({ctx, frame, 0, 0, false, false});
    constexpr double reference = -2.204275834630455;
    EXPECT_NEAR(frame.meta.get(kEnergy), reference, 1.e-8 * std::abs(reference));
    EXPECT_EQ(frame.meta.get(kEnergyPair), frame.meta.get(kEnergy));
    EXPECT_EQ(frame.span(kAtom_fx)[0], 5.);
    EXPECT_EQ(frame.meta.get(kStress)[0], 7.);
}
