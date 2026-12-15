/// @file tests/cpu/planewave/internal/test_xc_quadrature.cpp
/// @brief Unit tests for xc_quadrature_dimension.
#include "atomiverse/cpu/planewave/internal/xc_quadrature.h"
#include <gtest/gtest.h>

using ATV::cpu::pw::internal::GVectorList;
using ATV::cpu::pw::internal::xc_quadrature_dimension;

TEST(XcQuadrature, XcQuadratureDimensionPadsAutomaticGrids) {
    const GVectorList automatic{};
    EXPECT_EQ(xc_quadrature_dimension(16, false, automatic), 24);
    EXPECT_EQ(xc_quadrature_dimension(18, false, automatic), 28);
    EXPECT_EQ(xc_quadrature_dimension(16, true, automatic), 48);
    EXPECT_EQ(xc_quadrature_dimension(20, true, automatic), 60);
}

TEST(XcQuadrature, XcQuadratureDimensionKeepsExplicitGrid) {
    GVectorList explicit_grid{};
    explicit_grid.explicit_fft_grid = true;
    EXPECT_EQ(xc_quadrature_dimension(18, false, explicit_grid), 18);
    EXPECT_EQ(xc_quadrature_dimension(60, true, explicit_grid), 60);
}
