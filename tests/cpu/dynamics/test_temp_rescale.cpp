#include "atomiverse/cpu/dynamics/temp_rescale.h"
#include "thermostat_dof_helpers.h"

#include <limits>

namespace
{
using namespace ATV;
using cpu::md::TempRescale;
using namespace atv_test::dynamics;
constexpr int kEnd = slot_of(md::Phase::end_of_step);

TEST(TempRescale, ConstructorRejectsInvalidParameters)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(TempRescale(0, 1, 1, 0, 1), std::invalid_argument);
    for (double bad : {-1., nan, inf})
    {
        EXPECT_THROW(TempRescale(1, bad, 1, 0, 1), std::invalid_argument);
        EXPECT_THROW(TempRescale(1, 1, bad, 0, 1), std::invalid_argument);
        EXPECT_THROW(TempRescale(1, 1, 1, bad, 1), std::invalid_argument);
        EXPECT_THROW(TempRescale(1, 1, 1, 0, bad), std::invalid_argument);
    }
    EXPECT_THROW(TempRescale(1, 1, 1, 0, 0), std::invalid_argument);
}

TEST(TempRescale, DefaultBindingsFollowKineticReduction)
{
    const TempRescale bath(2, 1, 1, 0, 1);
    const auto bindings = bath.default_bindings();
    ASSERT_EQ(bindings.size(), 1U);
    EXPECT_EQ(bindings.front().phase, kEnd);
    EXPECT_EQ(bindings.front().order, -49);
}

TEST(TempRescale, SetRunSpanRejectsEmptySpan)
{
    TempRescale bath(2, 3, 0, 0, .5);
    EXPECT_THROW(bath.set_run_span(3, 3), std::invalid_argument);
}

TEST(TempRescale, InitializeForcesPublishesSumWithoutRescaling)
{
    auto f = two_movers(1, 1);
    f.meta.get(kEnergy) = 3;
    f.meta.get(kKinetic) = 1;
    f.meta.get(kThermostatEnergy) = -2;
    auto ctx = make_ctx(2);
    ctx.units = units::from_style("lj");
    TempRescale bath(1, 4, 4, 0, 1);
    bath.initialize_forces({ctx, f, kEnd, 0});
    EXPECT_DOUBLE_EQ(f.meta.get(kConserved), 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kKinetic), 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), -2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 1);
}

TEST(TempRescale, LaunchUsesLiveDofAndExcludesGhosts)
{
    auto f = two_movers(1, 1);
    f.grow(3);
    f.set_nghost(1);
    f.span(kAtom_vx)[2] = 7;
    f.meta.get(kKinetic) = 1;
    f.meta.get(kStressKinetic)[0] = 2;
    auto ctx = make_ctx(3);
    ctx.units = units::from_style("lj");
    TempRescale bath(2, 13, 1, 0, .5);
    bath.set_run_span(0, 4);
    bath.build({ctx, f});
    ctx.md.n_dof_global = 2;
    // Step 2 target 7, T = 1, T' = 4. Both atoms translate at speed 2.
    bath.launch({ctx, f, kEnd, 1});
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[1], 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[2], 7);
    EXPECT_DOUBLE_EQ(f.meta.get(kKinetic), 4);
    EXPECT_DOUBLE_EQ(f.meta.get(kStressKinetic)[0], 8);
    EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), -3);
    EXPECT_DOUBLE_EQ(f.meta.get(kConserved), 1);
}

TEST(TempRescale, LaunchAccumulatesCoolingAtRampEnd)
{
    auto f = two_movers(1, 2);
    f.meta.get(kKinetic) = 4;
    f.meta.get(kThermostatEnergy) = -3;
    auto ctx = make_ctx(2);
    ctx.units = units::from_style("lj");
    TempRescale bath(2, 8, 0, 0, .75);
    EXPECT_THROW(bath.launch({ctx, f, kEnd, 3}), std::logic_error);
    bath.set_run_span(0, 4);
    bath.launch({ctx, f, kEnd, 3});
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), 0);
}

TEST(TempRescale, LaunchSkipsOffCadenceAndInclusiveWindow)
{
    auto ctx = make_ctx(2);
    ctx.units = units::from_style("lj");
    for (double window : {0., .5, .6})
    {
        auto f = two_movers(1, 1);
        f.meta.get(kKinetic) = 1;
        f.meta.get(kEnergy) = 2;
        TempRescale bath(2, 1.5, 1.5, window, .5);
        bath.launch({ctx, f, kEnd, window == 0 ? 0 : 1});
        EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 1);
        EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), 0);
        EXPECT_DOUBLE_EQ(f.meta.get(kConserved), 3);
    }
}

TEST(TempRescale, LaunchRejectsZeroTemperatureOnlyWithDof)
{
    auto ctx = make_ctx(0);
    auto f = two_movers(1, 0);
    TempRescale bath(1, 0, 0, 1, 1);
    EXPECT_NO_THROW(bath.launch({ctx, f, kEnd, 0}));
    ctx.md.n_dof_global = 2;
    EXPECT_THROW(bath.launch({ctx, f, kEnd, 0}), std::runtime_error);
}

TEST(TempRescale, LaunchRejectsNegativeResultBeforeWriting)
{
    auto ctx = make_ctx(2);
    ctx.units = units::from_style("lj");
    auto f = two_movers(1, 1);
    f.meta.get(kKinetic) = 1;
    TempRescale bath(1, 0, 0, 0, 2);
    EXPECT_THROW(bath.launch({ctx, f, kEnd, 0}), std::runtime_error);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kKinetic), 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), 0);
}
} // namespace
