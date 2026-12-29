/// @file tests/cpu/dynamics/test_barostat.cpp
/// @brief Unit tests of `cpu::md::Barostat` (cpu/dynamics/barostat.h).
///
/// The published-timestep check is shared with the other timestep consumers
/// in `timestep_helpers.h`.

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/barostat.h"

#include "cpu/dynamics/timestep_helpers.h"

TEST(Barostat, RequiresSystemStressIsTrue)
{
    ATV::cpu::md::Barostat baro(/*P_target=*/0.0, 1000.0, /*dt=*/1.0);
    EXPECT_TRUE(baro.requires_system_stress());
}

TEST(Barostat, SettersRejectOutOfRangeValues)
{
    using ATV::cpu::md::Barostat;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Barostat(nan, 100, 1), std::invalid_argument);
    EXPECT_THROW(Barostat(0, 0, 1), std::invalid_argument);
    EXPECT_THROW(Barostat(0, 100, 0), std::invalid_argument);
    Barostat baro(0, 100, 1);
    EXPECT_THROW(baro.set_P_target(nan), std::invalid_argument);
    EXPECT_THROW(baro.set_bulk_modulus(0), std::invalid_argument);
}

TEST(Barostat, SetTimestepReplacesConstructorTimestep)
{
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return ATV::cpu::md::Barostat(0, 100, dt); }, ATV::md::Phase::end_of_step);
}

TEST(Barostat, LaunchRemapsOwnedAndGhostPositionsAtFinalPressure)
{
    using namespace ATV;
    for (double target : {0., 1., 2., -100., 100.})
    {
        SCOPED_TRACE(target);
        cpu::Context ctx;
        cpu::Frame frame(2);
        frame.set_nlocal(1);
        frame.set_nghost(1);
        frame.box = cpu::Box::cubic(2);
        frame.meta.get(kStress) = {4, 5, 6, 7, 8, 9};
        frame.meta.get(kStressKinetic) = {2, 3, 4, 5, 6, 7};
        for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        {
            frame.span(key)[0] = 1;
            frame.span(key)[1] = -1;
        }
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            frame.span(key)[0] = 3;
            frame.span(key)[1] = -3;
        }
        cpu::md::Barostat barostat(target, 2, 0.5, 5);
        barostat.launch({ctx, frame, slot_of(ATV::md::Phase::end_of_step), 1});
        // trace = 24 and V = 8 give P = 1. Include both safety limits.
        const double ratio = target == -100 ? 2 : target == 100 ? 0.5 : 1 + (1 - target) / 20;
        EXPECT_NEAR(frame.box.volume(), 8 * ratio, 1e-13);
        for (int i : {0, 1})
        {
            const int sign = i ? -1 : 1;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                EXPECT_EQ(frame.span(key)[i], StorageReal(sign * std::cbrt(ratio)));
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                EXPECT_EQ(frame.span(key)[i], sign);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_EQ(frame.span(key)[i], 3 * sign);
        }
    }
}
