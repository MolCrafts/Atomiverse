#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/driver/stress_target.h"
#include <gtest/gtest.h>

using namespace ATV;

TEST(StressTarget, ResidualConvertsAllVoigtComponentsToStylePressure)
{
    // W/V in an 8-unit volume. Metal uses the exact SI electron volt
    // and 1 bar = 1e5 Pa, hence 1602176.634 bar per eV/Å³.
    const MetaF64x6 virial{8, -16, 24, -32, 40, -48};
    const cpu::StressTarget goal(cpu::StressTarget::Components{0.5, 1, -2, -3, 4, 5});
    const auto lj = goal.residual(virial, 8, units::from_style("lj").pressure.scale());
    EXPECT_EQ(lj.errors, (MetaF64x6{0.5, -3, 5, -1, 1, -11}));
    EXPECT_EQ(lj.peak, 11);
    const auto metal = goal.residual(virial, 8, units::from_style("metal").pressure.scale());
    const MetaF64x6 pressures{0.5, 1, -2, -3, 4, 5};
    for (std::size_t i = 0; i < 6; ++i)
        EXPECT_NEAR(metal.errors[i], virial[i] / 8 * 1602176.634 - pressures[i], 1e-8);
    EXPECT_NEAR(metal.peak, 6 * 1602176.634 + 5, 1e-8);
}

TEST(StressTarget, ResidualReportsUnselectedReactionsWithoutCountingThem)
{
    const cpu::StressTarget goal(cpu::StressTarget::Components{1, std::nullopt, 0, std::nullopt, -1, std::nullopt});
    const auto r = goal.residual({2, -200, 4, 800, -1, 200}, 2, 1);
    EXPECT_EQ(r.errors, (MetaF64x6{0, -100, 2, 400, 0.5, 100}));
    EXPECT_EQ(r.peak, 2);
}
