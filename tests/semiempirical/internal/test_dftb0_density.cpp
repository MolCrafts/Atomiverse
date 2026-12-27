#include "atomiverse/semiempirical/internal/dftb0_density.h"
#include <gtest/gtest.h>

using ATV::semiempirical::internal::Dftb0Density;

TEST(Dftb0Density, ResidualRetainsCancellationBelowOneUlp) {
    const double c[]{1, 1, 1}, eps[]{1};
    const double h[]{1, 0, 0, 1e-18, 0, 0, -1, 0, 0}, s[9]{};
    double sc, low, r;
    Dftb0Density{3, 1, c, eps}.residual(0, h, s, &sc, &low, &r);
    EXPECT_DOUBLE_EQ(r, 1e-18);
}

TEST(Dftb0Density, ResidualUsesNoncontiguousColumnsForBothRows) {
    const double c[]{2, 3, 5}, eps[]{-1};
    const double h[]{1, 0, 0, 0, 0, 0, 0, 0, 0};
    const double s[]{0, 0, 0, 0, 0, 0, 0, 4, 0};
    const int columns[]{0, 2};
    double sc[2], low[2], r[2];
    Dftb0Density{3, 1, c, eps}.residual<2>(0, h, s, sc, low, r, columns, 2);
    EXPECT_DOUBLE_EQ(r[0], 2);
    EXPECT_DOUBLE_EQ(r[1], 20);
}

TEST(Dftb0Density, CorrectionSeparatesOccupiedMetricAndVirtualMixing) {
    const double c[]{1, 0, 0, 1}, eps[]{-2, 3};
    const double sc[]{1, 0}, low[]{2e-17, 0}, r[]{3e-17, 5e-17};
    double x[2], y[2];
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

TEST(Dftb0Density, ContractKeepsSignedWeightedCorrection) {
    const double c[]{1, 0}, eps[]{-2}, cx[]{0, 1e-18}, cy[]{0, -2e-18};
    double p[2], w[2];
    Dftb0Density{2, 1, c, eps}.contract(1, cx, cy, p, w);
    EXPECT_DOUBLE_EQ(p[1], 2e-18);
    EXPECT_DOUBLE_EQ(w[1], -4e-18);
}

TEST(Dftb0Density, MetricTileStopsAtDiagonalBeforeVirtualRows) {
    const double c[]{1, 2, 3, 4}, ct[]{1, 3, 2, 4}, eps[]{-2, 3};
    const double sc[]{1, 0}, low[]{2e-17, 0}, r[]{1, 3};
    double x[2], y[2];
    Dftb0Density density{2, 1, c, eps};
    double metric[]{0, 42};
    density.metric_tile<2>(0, sc, low, ct, metric);
    EXPECT_DOUBLE_EQ(metric[0], 2e-17);
    EXPECT_DOUBLE_EQ(metric[1], 42);
    for (int i = 0; i < 2; ++i)
        density.apply(i, ct[i] * r[0] + ct[i + 2] * r[1], metric[i], x, y);
    EXPECT_DOUBLE_EQ(x[0], -1e-17);
    EXPECT_DOUBLE_EQ(y[0], 7);
    EXPECT_DOUBLE_EQ(x[1], -3);
    EXPECT_DOUBLE_EQ(y[1], 6);
}
