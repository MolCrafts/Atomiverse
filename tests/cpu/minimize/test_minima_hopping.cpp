#include "atomiverse/cpu/minimize/minima_hopping.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include <gtest/gtest.h>

namespace ATV::cpu::minimizer {
TEST(MinimaHopping, ConstructorRejectsInvalidScalesAndBudgets) {
    Minimize local;
    EXPECT_THROW(MinimaHopping(local, NAN, 1, 1), std::invalid_argument);
    EXPECT_THROW(MinimaHopping(local, .1, 0, 1), std::invalid_argument);
    EXPECT_THROW(MinimaHopping(local, .1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(MinimaHopping(local, .1, 1, 1, 1, 10, 10, 0, 1),
                 std::invalid_argument);
    EXPECT_THROW(MinimaHopping(local, .1, 1, 1, 1, 10, 10, 0, 2, 2, 1),
                 std::invalid_argument);
}
TEST(MinimaHopping, RunRejectsMismatchedSchedule) {
    Minimize local;
    Frame frame(2);
    MinimaHopping search(local, .1, 1, 1);
    EXPECT_THROW(search.run(frame, 2, std::span<const Frame>(&frame, 1)),
                 std::invalid_argument);
}
} // namespace ATV::cpu::minimizer
