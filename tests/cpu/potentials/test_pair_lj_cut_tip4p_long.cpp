#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_tip4p_long.h"
#include <gtest/gtest.h>
using namespace ATV;
TEST(PairLJCutTip4pLong, ConstructorRejectsInvalidSplitting) {
    EXPECT_THROW(
        (cpu::PairLJCutTip4pLong{1, 2, .15, .9572, 1.8, 1, 3, 5, 6, 0}),
        std::invalid_argument);
}
TEST(PairLJCutTip4pLong, LaunchRetainsExcludedScreenedCorrection) {
    cpu::Frame f(2);
    f.box = cpu::Box(Mat3::diagonal(10, 10, 10));
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 2;
        f.span(kAtom_charge)[i] = 1;
        f.span(kAtom_x)[i] = i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.rebuild_tag_index(0, 2);
    f.add_bond(1, 2, 0);
    f.build_special_list();
    f.meta.get(kEnergy) = 0;
    cpu::md::PairList pairs;
    pairs.inum = 1;
    pairs.ilist.push_back(0);
    pairs.numneigh.push_back(1);
    pairs.firstneigh.push_back(0);
    pairs.neighbors.push_back(1);
    pairs.total_pairs = 1;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJCutTip4pLong pair{1, 2, .15, .9572, 1.8,       0,        3,
                                 3, 4, 1,   true,  {1, 1, 1}, {0, 0, 0}};
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, true, false});
    // Table-free polynomial approximates erf to 1.5e-7.
    const double c = ctx.units.coulomb_constant();
    EXPECT_NEAR(f.meta.get(kEnergy) / c, -std::erf(1.), 1.5e-7);
    EXPECT_NEAR(f.span(kAtom_fx)[0] / c,
                std::erf(1.) - 2 * std::exp(-1.) / std::sqrt(units::pi),
                1.6e-7);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -f.span(kAtom_fx)[0]);
}
