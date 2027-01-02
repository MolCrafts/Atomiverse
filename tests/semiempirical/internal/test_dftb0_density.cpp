#include "atomiverse/semiempirical/internal/dftb0_density.h"
#include <gtest/gtest.h>

using ATV::semiempirical::internal::Dftb0Density;

TEST(Dftb0Density, ResidualRetainsCancellationBelowOneUlp)
{
    const double c[]{1, 1, 1};
    const double eps[]{1};
    const double h[]{1, 0, 0, 1e-18, 0, 0, -1, 0, 0};
    const double s[9]{};
    double sc = 0;
    double low = 0;
    double r = 0;
    Dftb0Density{3, 1, c, eps}.residual(0, h, s, &sc, &low, &r);
    EXPECT_DOUBLE_EQ(r, 1e-18);
}

TEST(Dftb0Density, CorrectionSeparatesOccupiedMetricAndVirtualMixing)
{
    const double c[]{1, 0, 0, 1};
    const double eps[]{-2, 3};
    const double sc[]{1, 0};
    const double low[]{2e-17, 0};
    const double r[]{3e-17, 5e-17};
    double x[2];
    double y[2];
    for (int i = 0; i < 2; ++i)
        Dftb0Density{2, 1, c, eps}.correction(i, sc, low, r, x, y);
    EXPECT_DOUBLE_EQ(x[0], -1e-17);
    EXPECT_DOUBLE_EQ(y[0], 5e-17);
    EXPECT_DOUBLE_EQ(x[1], -1e-17);
    EXPECT_DOUBLE_EQ(y[1], 2e-17);

    // Within the occupied space the left factor uses the row energy.
    // The right factor supplies the other half of the metric correction.
    const double off_diagonal[]{0, 2e-17};
    Dftb0Density{2, 2, c, eps}.correction(1, sc, off_diagonal, r, x, y);
    EXPECT_DOUBLE_EQ(x[1], -1e-17);
    EXPECT_DOUBLE_EQ(y[1], 2e-17);
}

TEST(Dftb0Density, ContractKeepsSignedWeightedCorrection)
{
    const double c[]{1, 0};
    const double eps[]{-2};
    const double cx[]{0, 1e-18};
    const double cy[]{0, -2e-18};
    double p[2];
    double w[2];
    Dftb0Density{2, 1, c, eps}.contract(1, cx, cy, p, w);
    EXPECT_DOUBLE_EQ(p[1], 2e-18);
    EXPECT_DOUBLE_EQ(w[1], -4e-18);
}

TEST(Dftb0Density, CorrectionTileStraddlesOccupationBoundary)
{
    const double c[]{1, 2, 3, 4};
    const double ct[]{1, 3, 2, 4};
    const double eps[]{-2, 3};
    const double sc[]{1, 0};
    const double low[]{2e-17, 0};
    const double r[]{1, 3};
    double x[2];
    double y[2];
    Dftb0Density{2, 1, c, eps}.correction<2>(0, sc, low, r, x, y, ct);
    EXPECT_DOUBLE_EQ(x[0], -1e-17);
    EXPECT_DOUBLE_EQ(y[0], 7);
    EXPECT_DOUBLE_EQ(x[1], -3);
    EXPECT_DOUBLE_EQ(y[1], 6);
}

TEST(Dftb0Density, ResidualUsesOnlyActiveColumnsInOrder)
{
    // The first and last columns contribute to H, only the last to S.
    const double c[]{1, 2, 3};
    const double eps[]{2};
    const double h[]{1, 0, 0, 0, 0, 0, 4, 5, 0};
    const double s[]{0, 0, 0, 0, 0, 0, 1, 2, 0};
    const int columns[]{0, 2};
    double sc[2]{};
    double low[2]{};
    double r[2]{};
    Dftb0Density{3, 1, c, eps}.residual<2>(0, h, s, sc, low, r, columns, 2);
    EXPECT_DOUBLE_EQ(sc[0], 3);
    EXPECT_DOUBLE_EQ(sc[1], 6);
    EXPECT_DOUBLE_EQ(r[0], 7);
    EXPECT_DOUBLE_EQ(r[1], 3);
}
