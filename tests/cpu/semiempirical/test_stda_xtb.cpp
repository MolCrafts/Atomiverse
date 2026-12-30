#include "../../../src/cpu/semiempirical/stda_xtb_internal.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <gtest/gtest.h>

namespace ATV::cpu::semiempirical::internal::stda
{
TEST(StdaXtb, ConstructorPreservesSelectionParameters)
{
    const auto frame = atv_test::semiempirical::make_h2();
    const StdaXtb standard(frame, 12.);
    EXPECT_DOUBLE_EQ(standard.energy_cutoff_ev(), 12.);
    EXPECT_EQ(standard.pt_threshold_ha(), 1e-4);
    const StdaXtb custom(frame, 18.5, 0.);
    EXPECT_DOUBLE_EQ(custom.energy_cutoff_ev(), 18.5);
    EXPECT_EQ(custom.pt_threshold_ha(), 0.);
}

TEST(StdaXtb, DampingHalvesAtOneTenthEv)
{
    EXPECT_NEAR(damping(0) * units::kHartreeInEv, .5, 1e-14);
    EXPECT_NEAR(damping(.1 * units::kEvInHartree) * units::kHartreeInEv, .25, 1e-14);
}

TEST(StdaXtb, PromoteExcludesThePromotedTermFromLowering)
{
    // E = .25 Ha. With d = (.2,.3,.4) only the second state clears
    // 1e-4 Ha. The third contributes |.001|²/(.4-.2+1e-10).
    const double primary[] = {.2};
    double lowering[] = {0.};
    double strong[] = {.01};
    double weak[] = {.001};
    EXPECT_TRUE(promote(.3, primary, strong, 1e-4, lowering));
    EXPECT_EQ(lowering[0], 0.);
    EXPECT_FALSE(promote(.4, primary, weak, 1e-4, lowering));
    EXPECT_NEAR(lowering[0], 1e-6 / (.2 + 1e-10), 1e-17);
}
} // namespace ATV::cpu::semiempirical::internal::stda
