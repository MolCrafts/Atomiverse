#include "atomiverse/cpu/path/rpmd.h"
#include <gtest/gtest.h>
using ATV::cpu::path::Rpmd;
TEST(Rpmd, ConstructorRejectsInvalidSpringOrTime) {
    EXPECT_THROW(Rpmd(1, 1, 1), std::invalid_argument);
    EXPECT_THROW(Rpmd(2, 0, 1), std::invalid_argument);
    EXPECT_THROW(Rpmd(2, 1, 0), std::invalid_argument);
}
