#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/path/pimd.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;
using ATV::cuda::path::Pimd;
TEST(Pimd, ConstructorRejectsInvalidParameters) {
    EXPECT_THROW(Pimd(1), std::invalid_argument);
    EXPECT_THROW(Pimd(2, NAN), std::invalid_argument);
    EXPECT_THROW(Pimd(2, 1, INFINITY), std::invalid_argument);
    EXPECT_THROW(Pimd(2, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(Pimd(2, 1, 1, 1, 1, -1), std::invalid_argument);
}
TEST(Pimd, RunRejectsInvalidInputAndChangedPolymer) {
    cpu::Frame f(2), other(2);
    Pimd d;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 2;
    EXPECT_THROW(d.run(f, 1), std::invalid_argument);
    f.span(kAtom_mass)[1] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_vz)[0] = NAN;
    EXPECT_THROW(d.run(f, 1), std::invalid_argument);
    f.span(kAtom_vz)[0] = 0;
    EXPECT_THROW(d.run(f, 0), std::invalid_argument);
    EXPECT_THROW(Pimd(2, 1, 1e308).run(f, 2), std::invalid_argument);
    d.run(f, 1);
    other.span(kAtom_mass)[0] = other.span(kAtom_mass)[1] = 1;
    other.span(kAtom_tag)[0] = 1;
    other.span(kAtom_tag)[1] = 2;
    EXPECT_THROW(d.run(other, 1), std::invalid_argument);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    EXPECT_THROW(d.run(f, 1), std::invalid_argument);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.span(kAtom_vx)[0] = 1;
    EXPECT_THROW(d.run(f, 1), std::invalid_argument);
    f.span(kAtom_vx)[0] = 0;
    d.units = units::from_style(units::Style::metal);
    EXPECT_THROW(d.run(f, 1), std::invalid_argument);
}
TEST(Pimd, RunContinuesFreeCentroid) {
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_vx)[0] = .25;
    Pimd d(2, .75, .007, 3);
    d.run(f, 1);
    d.run(f, 1);
    EXPECT_NEAR(f.span(kAtom_x)[0], .0105, 1e-12);
    cpu::Frame wide(1);
    wide.span(kAtom_mass)[0] = 1;
    wide.span(kAtom_vx)[0] = .25;
    Pimd(2, .75, 0x1p-32, BigInt{1} << 32).run(wide, 1);
    EXPECT_NEAR(wide.span(kAtom_x)[0], .25, 1e-12);
    EXPECT_NEAR(d.spring_constant(), 44.41321980490211, 1e-12);
    EXPECT_GT(d.mean_bead_spread(), 0.);
    EXPECT_EQ(d.mean_bead_spread(), d.radius_of_gyration_sq());
}
} // namespace
