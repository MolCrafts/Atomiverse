#include "atomiverse/cpu/path/rpmd.h"
#include <gtest/gtest.h>
#include <numbers>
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

TEST(Rpmd, RunCountsBothExplicitPeriodicLinks) {
    using namespace ATV;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(8.);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_mass)[0] = 2;
    auto other = f;
    other.span(kAtom_image)[0] = 1;
    Rpmd ring(2, 1, .001);
    ring.set_evaluator(1., 1., 2.5, false);
    ring.initialize({f, other});
    ring.run(f, 0);
    const double omega = 4 * std::numbers::pi;
    EXPECT_NEAR(ring.spring(), 2 * omega * omega * 64, 1e-9);
    EXPECT_EQ(ring.bead(1).span(kAtom_image)[0], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 4.);
}

TEST(Rpmd, SetSlowEvaluatorRejectsInvalidGroups) {
    Rpmd ring(4, 1, .1);
    EXPECT_THROW(ring.set_slow_evaluator({1}, {0}, 2), std::invalid_argument);
    EXPECT_THROW(ring.set_slow_evaluator({-1}, {0}, 1), std::invalid_argument);
    EXPECT_THROW(Rpmd(4, 1, .1, 1).set_slow_evaluator({1}, {0}, 1),
                 std::invalid_argument);
    ring.set_slow_evaluator({1}, {0}, 3);
    EXPECT_THROW(ring.set_slow_evaluator({1}, {0}, 1), std::invalid_argument);
    EXPECT_THROW(ring.set_evaluator(1, 1, 2, true), std::invalid_argument);
}
