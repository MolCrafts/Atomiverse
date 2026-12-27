#include "atomiverse/core/rhf_reflection.h"

#include <cmath>
#include <gtest/gtest.h>

namespace {
struct RhfReflection : testing::Test {
    double pos[3][3] = {{1, 0, 1}, {1, -2, 2}, {1, 2, 2}};
    int z[3] = {8, 1, 1};
    double f[3] = {1e-14, 2e-14, -2e-14};

    void project(int d) {
        ATV::scf::internal::project_rhf_reflection(
            3, d, [&](int i) { return pos[i]; }, [&](int i) { return z[i]; },
            [&](int i) -> double& { return f[i]; });
    }
};

TEST_F(RhfReflection, ProjectRhfReflectionOnlyRemovesFixedSiteRoundoff) {
    project(1);
    EXPECT_EQ(f[0], 0.);
    EXPECT_EQ(f[1], 2e-14);
    EXPECT_EQ(f[2], -2e-14);
    f[0] = 0.1;
    project(0);
    EXPECT_EQ(f[0], 0.1);
    EXPECT_EQ(f[1], 0.);
    EXPECT_EQ(f[2], 0.);
}

TEST_F(RhfReflection, ProjectRhfReflectionPreservesBrokenSymmetry) {
    z[2] = 2;
    project(1);
    EXPECT_EQ(f[0], 1e-14);
    z[2] = 1;
    pos[2][2] = std::nextafter(2., 3.);
    project(1);
    EXPECT_EQ(f[0], 1e-14);
    pos[2][2] = 2.;
    pos[2][1] = std::nextafter(2., 3.);
    project(1);
    EXPECT_EQ(f[0], 1e-14);
}
TEST_F(RhfReflection, ProjectRhfMomentsOnlyRemovesMirrorOddNoise) {
    double mu[] = {1e-15, 1e-15, 1e-15};
    double q[] = {1e-15, 1e-15, 1e-15, 1e-15, 0.1, 1e-15};
    ATV::scf::internal::project_rhf_moments(
        3, [&](int i) { return pos[i]; }, [&](int i) { return z[i]; }, mu, q);
    EXPECT_EQ(mu[0], 0.);
    EXPECT_EQ(mu[1], 0.);
    EXPECT_EQ(mu[2], 1e-15);
    EXPECT_EQ(q[0], 1e-15);
    EXPECT_EQ(q[1], 0.);
    EXPECT_EQ(q[2], 0.);
    EXPECT_EQ(q[4], 0.1);
}
} // namespace
