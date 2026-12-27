/// @file tests/cpu/path/test_string_method.cpp
/// @brief Unit tests of `cpu::path::StringMethod` (cpu/path/string_method.h).
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/string_method.h"

using namespace ATV;

namespace {

cpu::Frame at(double x, double y) {
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = x;
    f.span(kAtom_y)[0] = y;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(100.0);
    return f;
}

} // namespace

TEST(StringMethod, RunReparameterizesImagesToEqualArcLength) {
    cpu::path::StringMethod sm(/*n_images*/ 5, /*step*/ 1e-9, /*max_iter*/ 1,
                               /*f_tol*/ 1e30);
    sm.use_muller_brown();
    // Endpoints of a straight line
    sm.run(at(0, 0), at(4, 0));
    // Arc lengths between consecutive images should be nearly equal
    std::vector<double> s;
    for (int i = 1; i < sm.n_images; ++i) {
        cpu::Frame a(1), b(1);
        sm.image(i - 1, a);
        sm.image(i, b);
        const double dx = b.span(kAtom_x)[0] - a.span(kAtom_x)[0];
        const double dy = b.span(kAtom_y)[0] - a.span(kAtom_y)[0];
        s.push_back(std::hypot(dx, dy));
    }
    const double mean = (s[0] + s[1] + s[2] + s[3]) / 4.0;
    for (double d : s)
        EXPECT_NEAR(d, mean, 1e-6 * mean + 1e-9);
}

TEST(StringMethod, ConstructorRejectsInvalidControls) {
    using cpu::path::StringMethod;
    EXPECT_THROW(StringMethod(2), std::invalid_argument);
    EXPECT_THROW(StringMethod(3, INFINITY), std::invalid_argument);
    EXPECT_THROW(StringMethod(3, 1, 0), std::invalid_argument);
    EXPECT_THROW(StringMethod(3, 1, 1, NAN), std::invalid_argument);
}

TEST(StringMethod, RunRejectsInvalidEndpointsAndOutputs) {
    cpu::path::StringMethod sm;
    sm.use_muller_brown();
    EXPECT_THROW(sm.run(cpu::Frame(), cpu::Frame()), std::invalid_argument);
    EXPECT_THROW(sm.run(cpu::Frame(2), at(1, 0)), std::invalid_argument);
    EXPECT_THROW(sm.run(cpu::Frame(2), cpu::Frame(2)), std::invalid_argument);
    EXPECT_THROW(sm.run(at(NAN, 0), at(1, 0)), std::invalid_argument);
    sm.set_force_fn([](cpu::Frame& f) { f.meta.get(kEnergy) = 0; });
    EXPECT_THROW(sm.run(at(0, 0), at(1, 0)), std::invalid_argument);
    EXPECT_THROW(sm.max_energy(), std::runtime_error);
}

TEST(StringMethod, RunCountsUpdatesAndReevaluatesRedistributedImages) {
    cpu::path::StringMethod sm(3, 0.25, 2, 0.1);
    sm.set_force_fn([](cpu::Frame& f) {
        f.meta.get(kEnergy) = -f.span(kAtom_y)[0];
        f.span(kAtom_fx)[0] = f.span(kAtom_fz)[0] = 0;
        f.span(kAtom_fy)[0] = 1;
    });
    EXPECT_EQ(sm.run(at(0, 0), at(1, 0)), 2);
    EXPECT_FALSE(sm.converged());
    cpu::Frame middle;
    sm.image(1, middle);
    EXPECT_DOUBLE_EQ(middle.span(kAtom_y)[0], 0.5);
    EXPECT_DOUBLE_EQ(sm.energy(1), -0.5);
    EXPECT_DOUBLE_EQ(sm.max_energy(), 0.);
    sm.f_tol = 2;
    EXPECT_EQ(sm.run(at(0, 0), at(1, 0)), 1);
    EXPECT_TRUE(sm.converged());
}

TEST(StringMethod, RunBoundsSteepUpdatesSymmetrically) {
    cpu::path::StringMethod sm(4, 1., 1, 0.);
    sm.set_force_fn([](cpu::Frame& f) {
        f.meta.get(kEnergy) = -10 * f.span(kAtom_y)[0];
        f.span(kAtom_fx)[0] = f.span(kAtom_fz)[0] = 0;
        f.span(kAtom_fy)[0] = 10;
    });
    sm.run(at(0, 0), at(3, 0));
    // Segments after limiting have lengths sqrt(1.25), 1, sqrt(1.25).
    const double outer = std::sqrt(1.25);
    const double y = 0.5 * (2 * outer + 1) / (3 * outer);
    for (int i : {1, 2}) {
        cpu::Frame image;
        sm.image(i, image);
        EXPECT_NEAR(image.span(kAtom_y)[0], y, 1e-7);
    }
}

TEST(StringMethod, ProjectedForceKeepsLastInputSeparateFromPhysicalOutput) {
    cpu::path::StringMethod sm(3, 0.125, 2, 0.);
    sm.use_double_well();
    sm.run(at(-1, 1), at(1, 1));
    EXPECT_EQ(sm.projected_force(1), (std::vector<double>{0, -0.875, 0}));
    cpu::Frame image;
    sm.image(1, image);
    EXPECT_DOUBLE_EQ(image.span(kAtom_fy)[0], -0.875 * 0.875);
}

TEST(StringMethod, ProjectedForceRejectsMissingAndNonInteriorImages) {
    cpu::path::StringMethod sm(3, 0.125, 1);
    sm.use_double_well();
    EXPECT_THROW(sm.projected_force(1), std::runtime_error);
    sm.run(at(-1, 0), at(1, 0));
    for (int i : {-1, 0, 2, 3})
        EXPECT_THROW(sm.projected_force(i), std::out_of_range);
    EXPECT_THROW(sm.run(at(1e100, 0), at(0, 0)), std::invalid_argument);
    EXPECT_THROW(sm.projected_force(1), std::runtime_error);
}

TEST(StringMethod, RunPreservesCollapsedBandAndUsesFullForceAtZeroChord) {
    cpu::path::StringMethod sm(5, 0.125, 1, 1.);
    sm.use_double_well();
    sm.run(at(0, 0), at(0, 0));
    EXPECT_TRUE(sm.converged());
    EXPECT_DOUBLE_EQ(sm.energy(2), 1.);
    // Three evolved interior images coincide at the middle arc target.
    sm.run(at(0, 1), at(0, 1));
    EXPECT_FALSE(sm.converged());
    EXPECT_EQ(sm.projected_force(2), (std::vector<double>{0, -1, 0}));
    for (int i = 0; i < 5; ++i) {
        cpu::Frame image;
        sm.image(i, image);
        EXPECT_DOUBLE_EQ(image.span(kAtom_y)[0], 0.875 + std::abs(i - 2) / 16.);
    }
}
