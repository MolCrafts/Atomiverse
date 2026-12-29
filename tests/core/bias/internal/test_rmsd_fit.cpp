#include <gtest/gtest.h>

#include <cmath>

#include "../../../../src/core/bias/internal/rmsd_fit.h"

using ATV::bias::internal::rmsd_fit;
using ATV::bias::internal::rmsd_from_mean_square;

TEST(RmsdFit, RmsdFromMeanSquareAppliesStrictCutoff)
{
    constexpr double cutoff = 1e-18;
    const double above = std::nextafter(cutoff, 1.0);
    EXPECT_EQ(rmsd_from_mean_square(std::nextafter(cutoff, 0.0)), 0.0);
    EXPECT_EQ(rmsd_from_mean_square(cutoff), std::sqrt(cutoff));
    EXPECT_EQ(rmsd_from_mean_square(above), std::sqrt(above));
}

TEST(RmsdFit, RmsdFitMapsReferenceToCurrentAcrossScales)
{
    // Rotation by pi about (1,2,2)/3 followed by a quarter turn around z.
    const double expected[][3] = {{-4. / 9, 1. / 9, -8. / 9}, {-7. / 9, 4. / 9, 4. / 9}, {4. / 9, 8. / 9, -1. / 9}};
    for (double scale : {1e-200, 1., 1e200})
    {
        double c[3][3];
        double q[3][3];
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                c[i][j] = expected[i][j] * (j + 1) * scale;
        }
        ASSERT_TRUE(rmsd_fit(c, q));
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                EXPECT_NEAR(q[i][j], expected[i][j], 1e-14);
        }
    }
}

TEST(RmsdFit, RmsdFitRejectsNonfiniteCovariance)
{
    double c[3][3]{};
    double q[3][3];
    c[0][2] = NAN;
    EXPECT_FALSE(rmsd_fit(c, q));
}
