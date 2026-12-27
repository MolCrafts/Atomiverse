#include "atomiverse/cpu/path/rpmd.h"
#include <gtest/gtest.h>
using ATV::cpu::path::Rpmd;
TEST(Rpmd, ConstructorRejectsInvalidSpringOrTime) {
    EXPECT_THROW(Rpmd(1, 1, 1), std::invalid_argument);
    EXPECT_THROW(Rpmd(2, 0, 1), std::invalid_argument);
    EXPECT_THROW(Rpmd(2, 1, 0), std::invalid_argument);
}

TEST(Rpmd, InitializeRequiresOneFramePerBead) {
    Rpmd ring(3, 1, .1);
    EXPECT_THROW(ring.initialize({}), std::invalid_argument);
}
TEST(Rpmd, RunRejectsInvalidMassAndGeometry) {
    ATV::cpu::Frame frame(1);
    Rpmd ring(2, 1, .1);
    frame.span(ATV::kAtom_mass)[0] = 0;
    EXPECT_THROW(ring.run(frame, 0), std::invalid_argument);
    frame.span(ATV::kAtom_mass)[0] = 1;
    frame.span(ATV::kAtom_x)[0] = NAN;
    EXPECT_THROW(ring.run(frame, 0), std::invalid_argument);
}
TEST(Rpmd, SetEvaluatorRejectsIncompatibleTrap) {
    Rpmd ring(2, 1, .1, 1);
    EXPECT_THROW(ring.set_evaluator({1}, {1}), std::invalid_argument);
}
