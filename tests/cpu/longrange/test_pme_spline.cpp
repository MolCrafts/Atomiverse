/// @file tests/cpu/longrange/test_pme_spline.cpp
/// @brief Unit tests of the PME spline helpers (cpu/longrange/pme_spline.h):
///        `good_fft_size`, `bspline`, `spline_moduli` and
///        `pme_fill_atom_splines`.
///
/// Expected values are frozen pins. No Frame/Component/MPI/FFTW.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/longrange/pme_spline.h"

using namespace ATV;
using ATV::longrange::bspline;
using ATV::longrange::good_fft_size;
using ATV::longrange::spline_moduli;

TEST(PmeSpline, GoodFftSizeIsAtLeastFour)
{
    EXPECT_EQ(good_fft_size(1), 4);
    EXPECT_EQ(good_fft_size(2), 4);
    EXPECT_EQ(good_fft_size(3), 4);
    EXPECT_EQ(good_fft_size(4), 4);
}

TEST(PmeSpline, GoodFftSizeIsNextSmoothNumber)
{
    // Smallest m ≥ n factorising into {2,3,5,7}.
    EXPECT_EQ(good_fft_size(11), 12);
    EXPECT_EQ(good_fft_size(13), 14);
    EXPECT_EQ(good_fft_size(15), 15);
    EXPECT_EQ(good_fft_size(16), 16);
    EXPECT_EQ(good_fft_size(23), 24);
    EXPECT_EQ(good_fft_size(49), 49); // 7·7
}

TEST(PmeSpline, BsplineIsPartitionOfUnity)
{
    // Cardinal B-splines of order n ≥ 2 form a partition of unity on [0,1).
    for (int n : {3, 4, 5, 6, 8})
    {
        for (double frac : {0.0, 0.1, 0.33, 0.5, 0.75, 0.999})
        {
            std::vector<double> th(static_cast<std::size_t>(n));
            std::vector<double> dth(static_cast<std::size_t>(n));
            bspline(frac, n, th.data(), dth.data());
            double s = 0;
            for (int k = 0; k < n; ++k)
                s += th[static_cast<std::size_t>(k)];
            EXPECT_NEAR(s, 1.0, 1e-12) << "n=" << n << " frac=" << frac;
        }
    }
}

TEST(PmeSpline, BsplineOfOrderFourMatchesEssmannAppendix)
{
    // Order-4 cardinal B-spline at frac=0: fill_bspline returns
    // [M_4(1), M_4(2), M_4(3), 0] = [1/6, 4/6, 1/6, 0] (Essmann appendix).
    double th[4];
    double dth[4];
    bspline(0.0, 4, th, dth);
    EXPECT_NEAR(th[0], 1.0 / 6.0, 1e-14);
    EXPECT_NEAR(th[1], 4.0 / 6.0, 1e-14);
    EXPECT_NEAR(th[2], 1.0 / 6.0, 1e-14);
    EXPECT_NEAR(th[3], 0.0, 1e-14);
}

TEST(PmeSpline, SplineModuliRepairsEvenOrderZeros)
{
    // Even order: any exact zero (denom ≤ 1e-12, often near i=K/2) is repaired
    // by neighbour averaging so every entry is strictly positive.
    auto mod = spline_moduli(/*K=*/8, /*n=*/4);
    ASSERT_EQ(mod.size(), 8u);
    for (double m : mod)
        EXPECT_GT(m, 0.0);
    // Frozen pin for K=8, order=4, zero mode and Nyquist.
    EXPECT_NEAR(mod[0], 1.0, 1e-12); // |Σ M_4(k)|⁻² at m=0
    EXPECT_NEAR(mod[4], 9.0, 1e-12); // frozen pin
}

TEST(PmeSpline, SplineModuliZeroModeIsInverseSquaredSplineSum)
{
    // Frozen pin: |b(0)|⁻² for order 6, K=16.
    // M_6 values at integers → sr = Σ data[k], si=0 → mod[0] = 1/sr².
    auto mod = spline_moduli(/*K=*/16, /*n=*/6);
    ASSERT_EQ(mod.size(), 16u);
    double th[6];
    double dth[6];
    bspline(0.0, 6, th, dth);
    double sr = 0;
    for (int k = 0; k < 5; ++k)
        sr += th[k];
    EXPECT_NEAR(mod[0], 1.0 / (sr * sr), 1e-12);
}

/// In a skew cell the spline weights depend only on the fractional
/// coordinate: Cartesian input through H^-1 equals fractional input through
/// the identity.
TEST(PmeSpline, PmeFillAtomSplinesUsesFractionalCoordinatesInSkewCell)
{
    Mat3 h = Mat3::diagonal(4.0, 5.0, 6.0);
    h(0, 1) = 1.5;
    h(2, 0) = 0.8;
    const Mat3 inv = h.inverse();
    const Mat3 identity = Mat3::diagonal(1.0, 1.0, 1.0);
    const Vec3 s{0.23, 0.37, 0.41};
    const Vec3 r = h * s;
    const StorageReal x[] = {static_cast<StorageReal>(r[0])};
    const StorageReal y[] = {static_cast<StorageReal>(r[1])};
    const StorageReal z[] = {static_cast<StorageReal>(r[2])};
    const StorageReal sx[] = {static_cast<StorageReal>(s[0])};
    const StorageReal sy[] = {static_cast<StorageReal>(s[1])};
    const StorageReal sz[] = {static_cast<StorageReal>(s[2])};
    const int K[3] = {8, 10, 12};
    constexpr int order = 4;
    int base[3];
    int base_ref[3];
    double theta[12];
    double dtheta[12];
    double theta_ref[12];
    double dtheta_ref[12];
    longrange::pme_fill_atom_splines(x, y, z, 1, inv, K, order, base, theta, dtheta);
    longrange::pme_fill_atom_splines(sx, sy, sz, 1, identity, K, order, base_ref, theta_ref, dtheta_ref);
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(base[d], base_ref[d]);
    for (int i = 0; i < 12; ++i)
    {
        EXPECT_NEAR(theta[i], theta_ref[i], 1e-12);
        EXPECT_NEAR(dtheta[i], dtheta_ref[i], 1e-12);
    }
}
