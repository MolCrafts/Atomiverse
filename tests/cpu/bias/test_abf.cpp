/// @file tests/cpu/bias/test_abf.cpp
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/abf.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace
{
using namespace ATV;
using cpu::bias::DistanceCV;

class ABF : public ::testing::Test
{
  protected:
    cpu::Frame frame{2};
    cpu::Context runtime;
    cpu::bias::ABF bias{DistanceCV{1, 2}, 2, 5, 3, 1.5, 4};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(24);
        frame.span(kAtom_tag)[0] = 1;
        frame.span(kAtom_tag)[1] = 2;
        frame.span(kAtom_x)[0] = 3;
        bias.build({runtime, frame});
    }
};

TEST_F(ABF, LaunchProjectsForceDifferenceAndRampsAfterHalfTheSamples)
{
    // U = 2(r-2)^2 at r=3. Radial force -4 plus 2 kBT/r = -3.
    // Common x force 6 and transverse y forces must drop out.
    for (double b : {0., 0., 1.5, 3., 3.})
    {
        frame.span(kAtom_fx)[0] = 2;
        frame.span(kAtom_fx)[1] = 10;
        frame.span(kAtom_fy)[0] = 9;
        frame.span(kAtom_fy)[1] = -9;
        bias.launch({runtime, frame, 0, 0});
        EXPECT_DOUBLE_EQ(bias.last_bias_force(), b);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2 + b);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 10 - b);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 9);
    }
    EXPECT_EQ(bias.counts(), (std::vector<BigInt>{0, 5, 0}));
    EXPECT_EQ(bias.mean_forces(), (std::vector<double>{0, -3, 0}));
}
} // namespace
