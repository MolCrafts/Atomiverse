#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/stages/rohf_occupation_stage.h"
#include "cpu/driver/driver_test_helpers.h"
#include "cpu/scf/stages/scf_stage_test_helpers.h"

using namespace ATV;
using namespace ATV::cpu::scf;

TEST(RohfOccupationStage, LaunchProtectsCoreAndPermutesCommonEigenpairsAtCrossing)
{
    const int n = 6;
    const int alpha = 3;
    const int beta = 1;
    RealMatrix f = xt::eye<double>(n);
    f(0, 0) = 10;
    f(1, 1) = 3;
    f(4, 4) = -1;
    RealMatrix ca = xt::eye<double>({6, 5});
    RealMatrix cb = ca;
    RealVector ea = {0, 1, 2, 3, 4};
    RealVector eb = ea;
    RohfOccupationStage stage(n, alpha, beta, f, ca, cb, ea, eb);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    stage.build(cpu::BuildContext{rt, fr});
    stage.launch(atv_test::scf::at_stage(rt, fr, ATV::scf::Phase::diagonalize));
    // Column 2 wins the tie with 3. Column 4 has the lowest alpha score.
    const int order[] = {0, 2, 4, 1, 3};
    for (int j = 0; j < 5; ++j)
    {
        EXPECT_EQ(ea(j), order[j]);
        EXPECT_EQ(eb(j), order[j]);
        for (int i = 0; i < n; ++i)
        {
            EXPECT_EQ(ca(i, j), i == order[j]);
            EXPECT_EQ(cb(i, j), i == order[j]);
        }
    }
}
