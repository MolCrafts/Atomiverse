#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/rigid_plane.h"

using ATV::cpu::fem::RigidPlane;

TEST(RigidPlane, ConstructorNormalizesDirectionOnly)
{
    const RigidPlane plane({3, 4, 0}, -0.01);
    EXPECT_DOUBLE_EQ(plane.normal().x(), 0.6);
    EXPECT_DOUBLE_EQ(plane.normal().y(), 0.8);
    EXPECT_DOUBLE_EQ(plane.normal().z(), 0);
    EXPECT_DOUBLE_EQ(plane.offset(), -0.01);
    EXPECT_DOUBLE_EQ(plane.normal().dot({0, 0, 1}) - plane.offset(), 0.01);
}

TEST(RigidPlane, ConstructorRejectsInvalidGeometry)
{
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(RigidPlane({0, 0, 0}, 0), std::invalid_argument);
    EXPECT_THROW(RigidPlane({1, inf, 0}, 0), std::invalid_argument);
    EXPECT_THROW(RigidPlane({1, 0, 0}, -inf), std::invalid_argument);
}
