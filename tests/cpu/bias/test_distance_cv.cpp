/// @file tests/cpu/bias/test_distance_cv.cpp
/// @brief Unit tests of `cpu::bias::DistanceCV` (cpu/bias/distance_cv.h).
#include <gtest/gtest.h>

#include <vector>

#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

TEST(DistanceCV, EvaluateReturnsDistanceAndGradient) {
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 3.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);

    cpu::bias::DistanceCV cv(1, 2);
    cv.build(f);
    std::vector<double> g(6, 0.0);
    const double r = cv.evaluate(f, g.data());
    EXPECT_NEAR(r, 3.0, 1e-12);
    // ∇ξ on i = (r_i−r_j)/r; here r_i−r_j = (−3,0,0), r=3 → (−1,0,0).
    EXPECT_NEAR(g[0], -1.0, 1e-12);
    EXPECT_NEAR(g[3], 1.0, 1e-12);
}
