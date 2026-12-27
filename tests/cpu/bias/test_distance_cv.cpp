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

TEST(DistanceCV, EvaluateRefreshesStaleIndexAndClearsSpectatorGradient) {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = 10 + i;
        f.span(kAtom_x)[i] = i;
    }
    cpu::bias::DistanceCV cv(10, 12);
    EXPECT_THROW(cv.evaluate(f, nullptr), std::runtime_error);
    f.rebuild_tag_index(0, 3);
    cv.build(f);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.rebuild_tag_index(0, 3);
    double grad[9];
    std::fill_n(grad, 9, 42.);
    EXPECT_DOUBLE_EQ(cv.evaluate(f, grad), 1);
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(grad[d], 0);
    EXPECT_EQ(grad[3], -1);
    EXPECT_EQ(grad[6], 1);
}

TEST(DistanceCV, BuildRejectsAmbiguousOrMissingLocalTags) {
    cpu::Frame f(3);
    f.span(kAtom_tag)[0] = f.span(kAtom_tag)[1] = 7;
    f.span(kAtom_tag)[2] = 9;
    f.rebuild_tag_index(0, 3);
    cpu::bias::DistanceCV cv(7, 9);
    EXPECT_THROW(cv.build(f), std::runtime_error);
    // Repeated builds must reject duplicates and missing tags, even
    // when sharing the index. A raw edit before rebuild invalidates it.
    EXPECT_THROW(cv.build(f), std::runtime_error);
    cpu::bias::DistanceCV other(8, 9);
    EXPECT_THROW(other.build(f), std::runtime_error);
    f.span(kAtom_tag)[1] = 8;
    EXPECT_NO_THROW(other.build(f));
    EXPECT_NO_THROW(cv.build(f));
    f.set_nlocal(1);
    EXPECT_THROW(cv.build(f), std::runtime_error);
}

TEST(DistanceCV, EvaluateChecksDuplicatesAfterUnchangedOwnedRows) {
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_tag)[i] = 10 + i;
        f.span(kAtom_x)[i] = i;
    }
    cpu::bias::DistanceCV first(10, 11), second(11, 12);
    first.build(f);
    second.build(f);
    f.set_nghost(0);
    EXPECT_DOUBLE_EQ(first.evaluate(f, nullptr), 1);
    EXPECT_DOUBLE_EQ(second.evaluate(f, nullptr), 1);
    // The cached endpoints still match, but a spectator became ambiguous.
    f.span(kAtom_tag)[3] = 12;
    f.clear_tag_index();
    EXPECT_DOUBLE_EQ(first.evaluate(f, nullptr), 1);
    EXPECT_THROW(second.evaluate(f, nullptr), std::runtime_error);
    f.set_nghost(0);
    EXPECT_DOUBLE_EQ(first.evaluate(f, nullptr), 1);
    EXPECT_THROW(second.evaluate(f, nullptr), std::runtime_error);
}
