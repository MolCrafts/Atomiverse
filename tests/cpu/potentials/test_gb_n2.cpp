#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/gb_n2.h"
#include "support/reference.h"
#include <gtest/gtest.h>
#include <limits>

using ATV::cpu::GbN2;

TEST(GbN2, ConstructorRejectsIncompleteParametersAndInconsistentCutoff)
{
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(GbN2({}, {}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {1}, {std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {1}, {1}, GbN2::Mode::NoCutoff, std::nullopt, 0), std::invalid_argument);
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {1}, {1}, GbN2::Mode::CutoffPeriodic), std::invalid_argument);
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {1}, {1}, GbN2::Mode::NoCutoff, 5), std::invalid_argument);
}

TEST(GbN2, BuildRejectsExtrapolation)
{
    using namespace ATV;
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame frame(1);
    for (double radius : {0.999, 2.001})
    {
        GbN2 gb({radius}, {-0.7}, {1}, {1}, {1});
        EXPECT_THROW(gb.build({ctx, frame}), std::invalid_argument);
    }
}

TEST(GbN2, LaunchAddsOpenSolventEnergyAndNeutralScreeningForces)
{
    using namespace ATV;
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::PairList list;
    list.cutoff = 12;
    list.inum = list.total_pairs = 3;
    list.ilist = {0, 1, 2};
    list.firstneigh = {0, 2, 3};
    list.numneigh = {2, 1, 0};
    list.neighbors = {1, 2, 2};
    ctx.md.pair_list = &list;
    cpu::Frame f(3);
    f.box = cpu::Box(Mat3::diagonal(25, 25, 25), {false, false, false});
    GbN2 gb({1.17, 1.775, 1.8}, {1.425952, 1.058554, -0.703469}, {0.78844, 0.733756, 0.867814},
            {0.798699, 0.506378, 0.876635}, {0.437334, 0.205844, 0.387882});
    // OpenMM 8.6.1.dev-b399af4 Reference GBSAGBn2Force, NoCutoff, ACE,
    // kappa=0, eps=1/78.5, coupling 138.93545764498222 kJ nm/mol/e².
    // Same xyz, q and type parameters as the Python pins.
    std::array<double, 22> polar{};
    std::array<double, 22> total{};
    atv_test::Reference pins("gb_n2");
    pins(polar, total);
    ASSERT_EQ(total[2], 1);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_x)[i] = 8 + 10 * total[3 + 3 * i];
        f.span(kAtom_y)[i] = 8 + 10 * total[4 + 3 * i];
        f.span(kAtom_z)[i] = 8 + 10 * total[5 + 3 * i];
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.span(kAtom_charge)[0] = 0.34;
    f.span(kAtom_charge)[1] = -0.51;
    f.span(kAtom_charge)[2] = 0;
    f.meta.get(kEnergy) = 1.;
    gb.build({ctx, f});
    gb.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy) - 1., total[12] / 4.184, 1e-8 * std::abs(total[12] / 4.184));
    EXPECT_NEAR(gb.polar_energy(), polar[12] / 4.184, 1e-8 * std::abs(polar[12] / 4.184));
    size_t column = 13;
    for (int i = 0; i < 3; ++i)
    {
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            const double force = total[column++] / 41.84;
            EXPECT_NEAR(f.span(key)[i], force, 1e-8 * std::abs(force));
        }
    }

    // The run dielectric divides only the polar energy, leaving ACE unchanged.
    ctx.units.dielectric = 2;
    gb.build({ctx, f});
    gb.launch({ctx, f, 0, 0});
    EXPECT_NEAR(gb.polar_energy(), polar[12] / 8.368, 1e-8 * std::abs(polar[12] / 8.368));
    const double ace = (total[12] - polar[12]) / 4.184;
    EXPECT_NEAR(gb.ace_energy(), ace, 1e-8 * std::abs(ace));
}
