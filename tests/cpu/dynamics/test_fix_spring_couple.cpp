#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/frame/frame.h"
#include <gtest/gtest.h>
using namespace ATV;
using cpu::md::FixSpringCouple;
TEST(FixSpringCouple, ConstructorRejectsInvalidParameters) {
    EXPECT_THROW((FixSpringCouple{1, 1, 1, {}}), std::invalid_argument);
    EXPECT_THROW((FixSpringCouple{1, 1, 3, {}}), std::invalid_argument);
    EXPECT_THROW((FixSpringCouple{1, 1, 2, {}, -1}), std::invalid_argument);
    EXPECT_THROW((FixSpringCouple{0, 1, 2, {}}), std::invalid_argument);
}
TEST(FixSpringCouple, BuildRequiresGroupMask) {
    cpu::Context ctx;
    cpu::Frame f(2);
    FixSpringCouple spring(1, 1, 2, {0, 0, 0});
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
}
