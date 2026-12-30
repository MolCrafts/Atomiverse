#include "atomiverse/cpu/planewave/internal/davidson.h"
#include <gtest/gtest.h>
using namespace ATV::cpu::pw::internal;

TEST(ProjectorPanel, OrthogonalizePreservesProjectedCoefficientsInPositiveMetric)
{
    // B=diag(1,i), q=diag(3,8), S=diag(4,9).
    const std::array<PawBlock, 1> blocks{{{2, {0., 1., 1., 0.}, {3., 0., 0., 8.}}}};
    ProjectorPanel panel;
    panel.blocks = blocks;
    panel.beta = {1., 0., 0., {0, 1}};
    panel.coupling.resize(2);
    std::vector<ProjectorPanel::Scalar> vectors{1., 0., 1., 1.};
    std::vector<ProjectorPanel::Scalar> metric;
    ASSERT_EQ(panel.orthogonalize(vectors, metric, 2, 0, 2), 2);
    EXPECT_NEAR(vectors[0].real(), .5, 1e-14);
    EXPECT_NEAR(vectors[3].real(), 1. / 3, 1e-14);
    EXPECT_NEAR(metric[3].real(), 3, 1e-14);
    EXPECT_NEAR(panel.coefficients[3].imag(), -1. / 3, 1e-14);
    EXPECT_NEAR(std::abs(vectors[2]), 0, 1e-14);
}

TEST(ProjectorPanel, OrthogonalizeRejectsNegativeMetric)
{
    const std::array<PawBlock, 1> blocks{{{1, {0.}, {-2.}}}};
    ProjectorPanel panel;
    panel.blocks = blocks;
    panel.beta = {1.};
    panel.coupling.resize(1);
    std::vector<ProjectorPanel::Scalar> vectors{1.};
    std::vector<ProjectorPanel::Scalar> metric;
    EXPECT_THROW(panel.orthogonalize(vectors, metric, 1, 0, 1), std::runtime_error);
}
