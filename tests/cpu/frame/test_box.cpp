/// @file tests/cpu/frame/test_box.cpp
/// @brief Unit tests of `cpu::Box` (cpu/frame/box.h, with `min_image_batch`
///        from box_simd.h): factories and queries, min-image against
///        independent references, wrapping with image counts, coordinate
///        transforms, mutation cache coherence and the revision counter,
///        xsimd batch parity.
///
/// Layout mirrors `include/atomiverse/cpu/frame/box.h` (+ `box_simd.h`).
///
/// Reference forms are written inline in the tests, independent of
/// `Box::*` implementations, so the assertions catch implementation
/// drift.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/box_simd.h"

#include <xsimd/xsimd.hpp>

using ATV::Mat3;
using ATV::cpu::Box;

namespace
{

/// @brief Reference: branchy single-period min-image .
///        Valid for `|d_*| <= 1.5 * L_*`.
void min_image_reference(double& dx, double& dy, double& dz, const Mat3& cell)
{
    const double lx = cell(0, 0);
    const double ly = cell(1, 1);
    const double lz = cell(2, 2);
    if (dx > 0.5 * lx)
        dx -= lx;
    if (dx < -0.5 * lx)
        dx += lx;
    if (dy > 0.5 * ly)
        dy -= ly;
    if (dy < -0.5 * ly)
        dy += ly;
    if (dz > 0.5 * lz)
        dz -= lz;
    if (dz < -0.5 * lz)
        dz += lz;
}

/// @brief Reference: floor-based axis wrap.
double wrap_axis_reference(double q, double L)
{
    if (L <= 0.0)
        return q;
    double w = q - std::floor(q / L) * L;
    if (w < 0.0)
        w += L;
    if (w >= L)
        w -= L;
    return w;
}

// Independent lattice enumeration oracle for these bounded test fixtures.
void min_image_triclinic_reference(double& dx, double& dy, double& dz, const Mat3& cell, const Mat3& /*unused*/)
{
    const ATV::Vec3 original{dx, dy, dz};
    double best2 = original.norm_squared();
    for (int i = -4; i <= 4; ++i)
    {
        for (int j = -4; j <= 4; ++j)
        {
            for (int k = -4; k <= 4; ++k)
            {
                const auto r = original - cell * ATV::Vec3(i, j, k);
                if (r.norm_squared() < best2)
                {
                    best2 = r.norm_squared();
                    dx = r[0];
                    dy = r[1];
                    dz = r[2];
                }
            }
        }
    }
}

double frob_norm(const Mat3& m)
{
    double s = 0.0;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            s += m(i, j) * m(i, j);
    }
    return std::sqrt(s);
}

Mat3 mat_mul(const Mat3& a, const Mat3& b)
{
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            double s = 0.0;
            for (int k = 0; k < 3; ++k)
                s += a(i, k) * b(k, j);
            c(i, j) = s;
        }
    }
    return c;
}

Mat3 mat_sub(const Mat3& a, const Mat3& b)
{
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            c(i, j) = a(i, j) - b(i, j);
    }
    return c;
}

Mat3 identity_3x3() { return Mat3::cubic(1.0); }

/// @brief A general (non-upper-triangular) cell with every off-diagonal kind.
Mat3 general_cell()
{
    Mat3 h = Mat3::diagonal(4, 5, 6);
    h(0, 1) = 2;
    h(1, 0) = -1;
    h(1, 2) = 1;
    h(2, 0) = .5;
    return h;
}

} // namespace

// ── API surface ────────────────────────────────────────────────

TEST(Box, OrthorhombicSetsLengthsAndVolume)
{
    auto bx = Box::orthorhombic(10.0, 12.0, 8.0);
    EXPECT_DOUBLE_EQ(bx.length(0), 10.0);
    EXPECT_DOUBLE_EQ(bx.length(1), 12.0);
    EXPECT_DOUBLE_EQ(bx.length(2), 8.0);
    EXPECT_TRUE(bx.is_orthorhombic());
    EXPECT_DOUBLE_EQ(bx.volume(), 10.0 * 12.0 * 8.0);
}

TEST(Box, CubicSetsEqualLengthsAndVolume)
{
    auto cube = Box::cubic(7.5);
    EXPECT_DOUBLE_EQ(cube.length(0), 7.5);
    EXPECT_DOUBLE_EQ(cube.length(1), 7.5);
    EXPECT_DOUBLE_EQ(cube.length(2), 7.5);
    EXPECT_DOUBLE_EQ(cube.volume(), 7.5 * 7.5 * 7.5);
}

TEST(Box, ConstructorDefaultsToZeroCell)
{
    Box bx;
    EXPECT_DOUBLE_EQ(bx.length(0), 0.0);
    EXPECT_DOUBLE_EQ(bx.volume(), 0.0);
    EXPECT_TRUE(bx.is_orthorhombic());
}

TEST(Box, ConstructorFromTriclinicCellCachesInverse)
{
    Mat3 cell = Mat3::diagonal(10.0, 10.0, 10.0);
    cell(0, 1) = 0.5; // small shear
    Box bx(cell);
    EXPECT_FALSE(bx.is_orthorhombic());
    EXPECT_NEAR(bx.volume(), 10.0 * 10.0 * 10.0, 1e-12);
    // cell · inv_cell ≈ I
    Mat3 prod = mat_mul(bx.cell(), bx.inv_cell());
    EXPECT_LT(frob_norm(mat_sub(prod, identity_3x3())), 1e-12);
}

/// @brief `recip = 2π (cell^{-1})^T` ⇒ `recip^T · cell = 2π I`.
///        Analytical identity.
TEST(Box, RecipCellTransposeTimesCellIsTwoPiIdentity)
{
    using ATV::units::pi;
    const double two_pi = 2.0 * pi;

    auto check = [&](const Box& bx, double tol, const char* tag) {
        // recip^T = 2π inv_cell  (by definition of recip_cell)
        const Mat3 recip = bx.recip_cell();
        Mat3 recip_T{};
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                recip_T(i, j) = recip(j, i);
        }
        const Mat3 prod = mat_mul(recip_T, bx.cell());
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                const double expected = (i == j) ? two_pi : 0.0;
                EXPECT_NEAR(prod(i, j), expected, tol) << tag << " recip^T*cell != 2πI at (" << i << "," << j << ")";
            }
        }
    };

    check(Box::orthorhombic(5.0, 12.0, 9.0), 1e-12, "ortho");

    Mat3 cell = Mat3::diagonal(10.0, 11.0, 12.0);
    cell(0, 1) = 1.5;
    cell(0, 2) = 0.4;
    check(Box{cell}, 1e-10, "triclinic");
}

/// @brief `lengths()` = Euclidean norms of cell columns (not only diagonal).
TEST(Box, LengthsAreCellColumnNorms)
{
    auto ortho = Box::cubic(10.0);
    const auto lo = ortho.lengths();
    EXPECT_NEAR(lo[0], 10.0, 1e-12);
    EXPECT_NEAR(lo[1], 10.0, 1e-12);
    EXPECT_NEAR(lo[2], 10.0, 1e-12);

    Mat3 cell = Mat3::diagonal(3.0, 4.0, 5.0);
    cell(0, 1) = 0.0;
    cell(0, 2) = 0.0;
    // Columns are (6,0,0), (8,4,0), (0,0,5).
    cell(0, 0) = 6.0;
    cell(0, 1) = 8.0;
    cell(0, 2) = 0.0;
    Box tri(cell);
    const auto lt = tri.lengths();
    EXPECT_NEAR(lt[0], 6.0, 1e-12);
    EXPECT_NEAR(lt[1], std::sqrt(80.0), 1e-12);
    EXPECT_NEAR(lt[2], 5.0, 1e-12);
}

// ── Ortho min-image numerical parity ───────────────────────────

TEST(Box, MinImageMatchesOrthorhombicReference)
{
    std::mt19937 rng(0xA70125u);
    std::uniform_real_distribution<double> Ldist(5.0, 50.0);
    std::uniform_real_distribution<double> dxdist(-2.0, 2.0); // multiplied by L

    for (int trial = 0; trial < 10000; ++trial)
    {
        const double Lx = Ldist(rng);
        const double Ly = Ldist(rng);
        const double Lz = Ldist(rng);
        const auto bx = Box::orthorhombic(Lx, Ly, Lz);

        double dx0 = dxdist(rng) * Lx;
        double dy0 = dxdist(rng) * Ly;
        double dz0 = dxdist(rng) * Lz;
        // Reference is single-period valid for |d| <= 1.5L; clamp.
        if (std::abs(dx0) > 1.5 * Lx)
            dx0 = std::copysign(1.5 * Lx - 1e-9, dx0);
        if (std::abs(dy0) > 1.5 * Ly)
            dy0 = std::copysign(1.5 * Ly - 1e-9, dy0);
        if (std::abs(dz0) > 1.5 * Lz)
            dz0 = std::copysign(1.5 * Lz - 1e-9, dz0);

        double dx = dx0;
        double dy = dy0;
        double dz = dz0;
        bx.min_image(dx, dy, dz);

        double rdx = dx0;
        double rdy = dy0;
        double rdz = dz0;
        min_image_reference(rdx, rdy, rdz, bx.cell());

        EXPECT_NEAR(dx, rdx, 1e-12) << "trial=" << trial << " Lx=" << Lx;
        EXPECT_NEAR(dy, rdy, 1e-12);
        EXPECT_NEAR(dz, rdz, 1e-12);

        // Post-condition: |d| <= L/2 + eps.
        EXPECT_LE(std::abs(dx), 0.5 * Lx + 1e-12);
        EXPECT_LE(std::abs(dy), 0.5 * Ly + 1e-12);
        EXPECT_LE(std::abs(dz), 0.5 * Lz + 1e-12);
    }
}

// ── Triclinic min-image roundtrip identity ─────────────────────

TEST(Box, MinImageMatchesLatticeOracleForSingleShear)
{
    Mat3 cell = Mat3::diagonal(10.0, 10.0, 10.0);
    cell(0, 1) = 1.5; // xy shear
    Box bx(cell);

    std::mt19937 rng(0x7E1C0u);
    std::uniform_real_distribution<double> dist(-15.0, 15.0);

    for (int trial = 0; trial < 1000; ++trial)
    {
        const double dx0 = dist(rng);
        const double dy0 = dist(rng);
        const double dz0 = dist(rng);

        double dx = dx0;
        double dy = dy0;
        double dz = dz0;
        bx.min_image(dx, dy, dz);

        double rdx = dx0;
        double rdy = dy0;
        double rdz = dz0;
        min_image_triclinic_reference(rdx, rdy, rdz, bx.cell(), bx.inv_cell());

        EXPECT_NEAR(dx, rdx, 1e-10);
        EXPECT_NEAR(dy, rdy, 1e-10);
        EXPECT_NEAR(dz, rdz, 1e-10);
    }

    // Cache identity: cell · inv_cell - I.
    Mat3 prod = mat_mul(bx.cell(), bx.inv_cell());
    EXPECT_LT(frob_norm(mat_sub(prod, identity_3x3())), 1e-12);
}

TEST(Box, MinImageMatchesLatticeOracleForTwoShears)
{
    Mat3 cell = Mat3::diagonal(10.0, 12.0, 8.0);
    cell(0, 1) = 1.0;
    cell(0, 2) = 0.5;
    Box bx(cell);
    EXPECT_FALSE(bx.is_orthorhombic());

    Mat3 prod = mat_mul(bx.cell(), bx.inv_cell());
    EXPECT_LT(frob_norm(mat_sub(prod, identity_3x3())), 1e-12);

    double dx = 9.0;
    double dy = 11.0;
    double dz = 7.0;
    bx.min_image(dx, dy, dz);
    double rx = 9;
    double ry = 11;
    double rz = 7;
    min_image_triclinic_reference(rx, ry, rz, bx.cell(), bx.inv_cell());
    EXPECT_NEAR(dx, rx, 1e-12);
    EXPECT_NEAR(dy, ry, 1e-12);
    EXPECT_NEAR(dz, rz, 1e-12);
}

// ── wrap_axis parity ───────────────────────────────────────────────────

TEST(Box, WrapAxisMatchesFloorReference)
{
    std::mt19937 rng(0xBEAD0u);
    std::uniform_real_distribution<double> Ldist(5.0, 50.0);
    std::uniform_real_distribution<double> qdist(-3.0, 3.0);

    for (int trial = 0; trial < 10000; ++trial)
    {
        const double Lx = Ldist(rng);
        const double Ly = Ldist(rng);
        const double Lz = Ldist(rng);
        const auto bx = Box::orthorhombic(Lx, Ly, Lz);

        const double qx = qdist(rng) * Lx;
        const double qy = qdist(rng) * Ly;
        const double qz = qdist(rng) * Lz;

        const double wx = bx.wrap_axis(qx, 0);
        const double wy = bx.wrap_axis(qy, 1);
        const double wz = bx.wrap_axis(qz, 2);

        const double rwx = wrap_axis_reference(qx, Lx);
        const double rwy = wrap_axis_reference(qy, Ly);
        const double rwz = wrap_axis_reference(qz, Lz);

        EXPECT_NEAR(wx, rwx, 1e-12);
        EXPECT_NEAR(wy, rwy, 1e-12);
        EXPECT_NEAR(wz, rwz, 1e-12);

        EXPECT_GE(wx, 0.0);
        EXPECT_LT(wx, Lx);
        EXPECT_GE(wy, 0.0);
        EXPECT_LT(wy, Ly);
        EXPECT_GE(wz, 0.0);
        EXPECT_LT(wz, Lz);
    }
}

TEST(Box, WrapIntoWrapsEveryAxis)
{
    auto bx = Box::orthorhombic(10.0, 12.0, 8.0);
    double x = 25.0;
    double y = -5.0;
    double z = 19.5;
    bx.wrap_into(x, y, z, nullptr);
    EXPECT_DOUBLE_EQ(x, 5.0);
    EXPECT_DOUBLE_EQ(y, 7.0);
    EXPECT_DOUBLE_EQ(z, 3.5);
}

TEST(Box, WrapIntoCountsOrthorhombicTranslationsIntoImage)
{
    auto bx = Box::orthorhombic(10.0, 12.0, 8.0);
    // Far beyond an int8 counter: 1000 cells along x, -300 along y.
    double x = 10000.0 + 5.0;
    double y = -300.0 * 12.0 + 7.0;
    double z = 19.5;
    ATV::ImageInt image[3] = {127, -128, 5};
    bx.wrap_into(x, y, z, image);
    EXPECT_NEAR(x, 5.0, 1e-9);
    EXPECT_NEAR(y, 7.0, 1e-9);
    EXPECT_DOUBLE_EQ(z, 3.5);
    EXPECT_EQ(image[0], 127 + 1000);
    EXPECT_EQ(image[1], -128 - 300);
    EXPECT_EQ(image[2], 5 + 2);
}

TEST(Box, WrapIntoLeavesImageOfInsidePoint)
{
    auto bx = Box::orthorhombic(10.0, 12.0, 8.0);
    double x = 0.0;
    double y = 11.999;
    double z = 4.0;
    ATV::ImageInt image[3] = {3, -4, 0};
    bx.wrap_into(x, y, z, image);
    EXPECT_EQ(image[0], 3);
    EXPECT_EQ(image[1], -4);
    EXPECT_EQ(image[2], 0);
}

TEST(Box, ToFractionalInvertsToCartesianForGeneralCell)
{
    const Box box(general_cell());
    const ATV::Vec3 fractional{-1.25, 2.5, .75};
    const auto r = box.to_cartesian(fractional);
    const auto restored = box.to_fractional(r);
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(restored[d], fractional[d], 1e-14);
}

TEST(Box, WrapIntoPreservesInteriorTriclinicCoordinatesExactly)
{
    Mat3 h = Mat3::cubic(40);
    h(0, 1) = 1;
    const Box box(h);
    // Fractional coordinates (0.199875, 0.105, 0.15) require no translation.
    double x = 8.1;
    double y = 4.2;
    double z = 6;
    ATV::ImageInt image[3] = {3, -4, 0};
    box.wrap_into(x, y, z, image);
    EXPECT_EQ(x, 8.1);
    EXPECT_EQ(y, 4.2);
    EXPECT_EQ(z, 6);
    EXPECT_EQ(image[0], 3);
    EXPECT_EQ(image[1], -4);
    EXPECT_EQ(image[2], 0);
}

TEST(Box, WrapIntoCountsGeneralCellImages)
{
    const Box box(general_cell());
    const auto r = box.to_cartesian({-1.25, 2.5, .75});
    double x = r[0];
    double y = r[1];
    double z = r[2];
    ATV::ImageInt image[3] = {0, 0, 0};
    box.wrap_into(x, y, z, image);
    const auto wrapped = box.to_fractional({x, y, z});
    EXPECT_NEAR(wrapped[0], .75, 1e-14);
    EXPECT_NEAR(wrapped[1], .5, 1e-14);
    EXPECT_NEAR(wrapped[2], .75, 1e-14);
    // s = (-1.25, 2.5, .75) → (.75, .5, .75): n = (-2, 2, 0).
    EXPECT_EQ(image[0], -2);
    EXPECT_EQ(image[1], 2);
    EXPECT_EQ(image[2], 0);
}

TEST(Box, CartesianBoundsEncloseGeneralCell)
{
    const Box box(general_cell());
    const auto [lo, hi] = box.cartesian_bounds({0, 0, 0}, {1, 1, 1});
    EXPECT_DOUBLE_EQ(lo[0], 0);
    EXPECT_DOUBLE_EQ(hi[0], 6);
    EXPECT_DOUBLE_EQ(lo[1], -1);
    EXPECT_DOUBLE_EQ(hi[1], 6);
    EXPECT_DOUBLE_EQ(lo[2], 0);
    EXPECT_DOUBLE_EQ(hi[2], 6.5);
}

TEST(Box, FaceHeightIsVolumeOverFaceArea)
{
    const Mat3 h = general_cell();
    const Box box(h);
    const auto a = h * ATV::Vec3{1, 0, 0};
    const auto b = h * ATV::Vec3{0, 1, 0};
    const auto c = h * ATV::Vec3{0, 0, 1};
    EXPECT_NEAR(box.face_height(0), box.volume() / b.cross(c).norm(), 1e-13);
    EXPECT_NEAR(box.face_height(1), box.volume() / c.cross(a).norm(), 1e-13);
    EXPECT_NEAR(box.face_height(2), box.volume() / a.cross(b).norm(), 1e-13);
}

TEST(Box, MinImagePreservesCartesianComponentsWhenTranslationIsZero)
{
    Mat3 tilted = Mat3::diagonal(16, 20, 24);
    tilted(0, 1) = 2;
    tilted(0, 2) = 1;
    tilted(1, 2) = 3;
    for (double sign : {-1., 1.})
    {
        double x = sign;
        double y = sign;
        double z = 0;
        Box(tilted).min_image(x, y, z);
        EXPECT_EQ(x, sign);
        EXPECT_EQ(y, sign);
        EXPECT_EQ(z, 0);
    }

    Mat3 h = Mat3::diagonal(10, 10, 12);
    h(0, 1) = 4;
    const Box box(h);
    // Babai selects b for (0, 5.25, 0) and zero for (4, 4.875, 0).
    // Enumeration must reverse both choices. At exactly a/2 nearbyint
    // retains the even seed, independently of the minimum norm.
    for (auto r : {// Translated residuals inside, on and outside the
                   // conservative radius of 2.5 along c.
                   ATV::Vec3{4, 10, 14.25}, ATV::Vec3{4, 10, 14.5}, ATV::Vec3{4, 10, 14.75}, ATV::Vec3{0, 5.25, 0},
                   ATV::Vec3{4, 4.875, 0}, ATV::Vec3{std::nextafter(5., 0.), 0, 0}, ATV::Vec3{5, 0, 0},
                   ATV::Vec3{std::nextafter(5., 6.), 0, 0}})
    {
        double rx = r[0];
        double ry = r[1];
        double rz = r[2];
        min_image_triclinic_reference(rx, ry, rz, h, box.inv_cell());
        double x = r[0];
        double y = r[1];
        double z = r[2];
        box.min_image(x, y, z);
        EXPECT_EQ(x * x + y * y + z * z, rx * rx + ry * ry + rz * rz);
        EXPECT_EQ(x, rx);
        EXPECT_EQ(y, ry);
        EXPECT_EQ(z, rz);
        if (r[0] == 5)
        {
            EXPECT_EQ(x, 5);
        }
    }
}

TEST(Box, MinImageFindsNearestImageWhereFractionalRoundingFails)
{
    Mat3 h = Mat3::diagonal(10, 2, 8);
    h(0, 1) = 9;
    const Box box(h);
    const auto r = box.to_cartesian({.49, .49, 0});
    double x = r[0];
    double y = r[1];
    double z = r[2];
    box.min_image(x, y, z);
    double rx = r[0];
    double ry = r[1];
    double rz = r[2];
    min_image_triclinic_reference(rx, ry, rz, h, box.inv_cell());
    EXPECT_NEAR(x, rx, 1e-12);
    EXPECT_NEAR(y, ry, 1e-12);
    EXPECT_NEAR(z, rz, 1e-12);
    EXPECT_LT(x * x + y * y + z * z, r.norm_squared());
}

TEST(Box, SetCellRejectsSingularOrNonFiniteCellWithoutChange)
{
    Box box = Box::cubic(5);
    const auto revision = box.revision();
    Mat3 singular = Mat3::identity();
    singular(0, 1) = 1;
    singular(1, 0) = 1;
    EXPECT_THROW(box.set_cell(singular), std::runtime_error);
    Mat3 bad = Mat3::identity();
    bad(0, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(box.set_cell(bad), std::invalid_argument);
    EXPECT_EQ(box.revision(), revision);
    EXPECT_DOUBLE_EQ(box.volume(), 125);
}

// ── Cache coherence after mutation ─────────────────────────────

TEST(Box, ScaleIsotropicRefreshesCache)
{
    auto bx = Box::orthorhombic(10.0, 10.0, 10.0);
    bx.scale_isotropic(1.5);
    EXPECT_DOUBLE_EQ(bx.length(0), 15.0);
    EXPECT_NEAR(bx.cell()(0, 0) * bx.inv_cell()(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(bx.cell()(1, 1) * bx.inv_cell()(1, 1), 1.0, 1e-12);
    EXPECT_NEAR(bx.cell()(2, 2) * bx.inv_cell()(2, 2), 1.0, 1e-12);
}

TEST(Box, ScaleIsotropicShiftsMinImageBoundary)
{
    auto bx = Box::orthorhombic(10.0, 10.0, 10.0);
    bx.scale_isotropic(1.5); // L = 15 → half_L = 7.5
    double dx = 9.0;
    double dy = 0.0;
    double dz = 0.0;
    bx.min_image(dx, dy, dz);
    EXPECT_NEAR(dx, 9.0 - 15.0, 1e-12); // -6.0
}

TEST(Box, ScaleDiagonalScalesEachAxis)
{
    auto bx = Box::orthorhombic(10.0, 10.0, 10.0);
    bx.scale_diagonal(1.0, 2.0, 3.0);
    EXPECT_DOUBLE_EQ(bx.length(0), 10.0);
    EXPECT_DOUBLE_EQ(bx.length(1), 20.0);
    EXPECT_DOUBLE_EQ(bx.length(2), 30.0);
    EXPECT_NEAR(bx.cell()(1, 1) * bx.inv_cell()(1, 1), 1.0, 1e-12);
    EXPECT_NEAR(bx.cell()(2, 2) * bx.inv_cell()(2, 2), 1.0, 1e-12);
}

TEST(Box, ScaleAxisScalesOneAxis)
{
    auto bx = Box::orthorhombic(10.0, 10.0, 10.0);
    bx.scale_axis(1, 0.5);
    EXPECT_DOUBLE_EQ(bx.length(0), 10.0);
    EXPECT_DOUBLE_EQ(bx.length(1), 5.0);
    EXPECT_DOUBLE_EQ(bx.length(2), 10.0);
    EXPECT_NEAR(bx.cell()(1, 1) * bx.inv_cell()(1, 1), 1.0, 1e-12);
}

TEST(Box, SetCellRefreshesCache)
{
    Box empty;
    empty.set_cell(Mat3::cubic(5.0));
    EXPECT_DOUBLE_EQ(empty.length(0), 5.0);
    EXPECT_DOUBLE_EQ(empty.cell()(0, 0), 5.0);
    EXPECT_DOUBLE_EQ(empty.cell()(1, 2), 0.0);

    auto bx = Box::orthorhombic(10.0, 10.0, 10.0);
    bx.set_cell(Mat3::cubic(20.0));
    EXPECT_DOUBLE_EQ(bx.length(0), 20.0);
    EXPECT_NEAR(bx.cell()(0, 0) * bx.inv_cell()(0, 0), 1.0, 1e-12);

    Mat3 tri = Mat3::diagonal(10.0, 10.0, 10.0);
    tri(0, 1) = 1.0;
    bx.set_cell(tri);
    EXPECT_FALSE(bx.is_orthorhombic());
    Mat3 prod = mat_mul(bx.cell(), bx.inv_cell());
    EXPECT_LT(frob_norm(mat_sub(prod, identity_3x3())), 1e-12);
}

TEST(Box, RevisionAdvancesOnEveryMutationAndAssignment)
{
    auto box = Box::cubic(10.0);
    const auto initial = box.revision();
    box.scale_isotropic(1.0);
    EXPECT_GT(box.revision(), initial);

    const auto after_scale = box.revision();
    box.set_cell(Mat3::cubic(10.0));
    EXPECT_GT(box.revision(), after_scale);

    const auto before_assignment = box.revision();
    const auto replacement = Box::orthorhombic(8.0, 9.0, 10.0);
    box = replacement;
    EXPECT_GT(box.revision(), before_assignment);
    EXPECT_DOUBLE_EQ(box.length(0), 8.0);
    EXPECT_DOUBLE_EQ(box.length(1), 9.0);
}

// ── xsimd batch parity ─────────────────────────────────────────

TEST(Box, MinImageBatchMatchesScalarMinImage)
{
    using batch_t = xsimd::batch<double>;
    constexpr std::size_t W = batch_t::size;

    auto bx = Box::orthorhombic(10.0, 12.0, 8.0);

    std::mt19937 rng(0xBA7C0u);
    std::uniform_real_distribution<double> dist(-8.0, 8.0);

    for (int trial = 0; trial < 1000; ++trial)
    {
        alignas(64) double xb[16] = {};
        alignas(64) double yb[16] = {};
        alignas(64) double zb[16] = {};
        for (std::size_t lane = 0; lane < W; ++lane)
        {
            xb[lane] = dist(rng) * bx.length(0);
            yb[lane] = dist(rng) * bx.length(1);
            zb[lane] = dist(rng) * bx.length(2);
        }

        batch_t bdx = batch_t::load_aligned(xb);
        batch_t bdy = batch_t::load_aligned(yb);
        batch_t bdz = batch_t::load_aligned(zb);
        bx.min_image_batch(bdx, bdy, bdz);

        alignas(64) double bxr[16];
        alignas(64) double byr[16];
        alignas(64) double bzr[16];
        bdx.store_aligned(bxr);
        bdy.store_aligned(byr);
        bdz.store_aligned(bzr);

        for (std::size_t lane = 0; lane < W; ++lane)
        {
            double sx = xb[lane];
            double sy = yb[lane];
            double sz = zb[lane];
            bx.min_image(sx, sy, sz);
            // Both paths use the same reciprocal and nearest-integer reduction.
            EXPECT_EQ(bxr[lane], sx) << "trial=" << trial << " lane=" << lane;
            EXPECT_EQ(byr[lane], sy);
            EXPECT_EQ(bzr[lane], sz);
        }
    }
}

TEST(Box, MinImageHandlesExtremeIntegerShear)
{
    // The same Z^3 lattice in a catastrophically skew basis. The old
    // reciprocal-box loop started beyond 2^53, where double += 1 stalls.
    Mat3 h = Mat3::identity();
    h(0, 1) = 1e16;
    h(1, 2) = 1e16;
    const Box box(h);
    // Enumerate in the equivalent unit basis on both sides of the
    // interior certificate, including its strict boundary.
    for (double u : {std::nextafter(.25, 0.), .25, std::nextafter(.25, 1.)})
    {
        double x = u;
        double y = 0;
        double z = 0;
        double rx = x;
        double ry = y;
        double rz = z;
        min_image_triclinic_reference(rx, ry, rz, Mat3::identity(), Mat3::identity());
        box.min_image(x, y, z);
        EXPECT_EQ(x, rx);
        EXPECT_EQ(y, ry);
        EXPECT_EQ(z, rz);
    }
    double x = .25;
    double y = .49;
    double z = -.2;
    box.min_image(x, y, z);
    EXPECT_NEAR(x, .25, 1e-13);
    EXPECT_NEAR(y, .49, 1e-13);
    EXPECT_NEAR(z, -.2, 1e-13);
    // Public cell and coordinate system remain untouched by private reduction.
    EXPECT_DOUBLE_EQ(box.cell()(0, 1), 1e16);
    // Assignment must replace the larger cell's interior bound too.
    Mat3 large = Mat3::diagonal(64, 64, 64);
    large(0, 1) = 1;
    Box assigned(large);
    assigned = box;
    x = 1.25;
    y = -2.51;
    z = 3.8;
    assigned.min_image(x, y, z);
    EXPECT_NEAR(x, .25, 1e-13);
    EXPECT_NEAR(y, .49, 1e-13);
    EXPECT_NEAR(z, -.2, 1e-13);
}

TEST(Box, MinImageMatchesLatticeOracleForRotatedCell)
{
    Mat3 h = Mat3::diagonal(4, 3, 5);
    h(0, 1) = 2.7;
    h(1, 2) = -.8;
    h(2, 0) = .3;
    Mat3 rotation = Mat3::identity();
    rotation(0, 0) = std::cos(.47);
    rotation(0, 1) = -std::sin(.47);
    rotation(1, 0) = std::sin(.47);
    rotation(1, 1) = std::cos(.47);
    h = rotation * h;
    const Box box(h);
    // Direct subtraction of a single lattice vector preserves the
    // structural zeros of a short Cartesian residual in a rotated cell.
    for (int j = 0; j < 3; ++j)
    {
        for (double sign : {-1., 1.})
        {
            double x = sign * h(0, j) + .25;
            double y = sign * h(1, j);
            double z = sign * h(2, j);
            const double residual = x - sign * h(0, j);
            box.min_image(x, y, z);
            EXPECT_EQ(x, residual);
            EXPECT_EQ(y, 0);
            EXPECT_EQ(z, 0);
        }
    }
    for (double tiny : {0., 1e-30})
    {
        double x = 1.125;
        double y = -.375;
        double z = tiny;
        double rx = x;
        double ry = y;
        double rz = z;
        min_image_triclinic_reference(rx, ry, rz, h, box.inv_cell());
        EXPECT_EQ(rx, x);
        EXPECT_EQ(ry, y);
        EXPECT_EQ(rz, z);
        box.min_image(x, y, z);
        EXPECT_EQ(x, rx);
        EXPECT_EQ(y, ry);
        EXPECT_EQ(z, rz);
        // Center the same enumeration on the added lattice translation.
        const auto shifted = h * ATV::Vec3{17, -31, 12} + ATV::Vec3{rx, ry, rz};
        x = shifted[0];
        y = shifted[1];
        z = shifted[2];
        box.min_image(x, y, z);
        EXPECT_NEAR(x, rx, 2e-12);
        EXPECT_NEAR(y, ry, 2e-12);
        EXPECT_NEAR(z, rz, 2e-12);
    }
    std::mt19937 rng(147u);
    std::uniform_real_distribution<double> fraction(-1.5, 1.5);
    for (int trial = 0; trial < 80; ++trial)
    {
        const auto r = h * ATV::Vec3{fraction(rng), fraction(rng), fraction(rng)};
        double x = r[0];
        double y = r[1];
        double z = r[2];
        double rx = x;
        double ry = y;
        double rz = z;
        min_image_triclinic_reference(rx, ry, rz, h, box.inv_cell());
        box.min_image(x, y, z);
        EXPECT_NEAR(x, rx, 2e-12);
        EXPECT_NEAR(y, ry, 2e-12);
        EXPECT_NEAR(z, rz, 2e-12);
    }
}

TEST(Box, ConstructorKeepsSignedTransformForNegativeDiagonal)
{
    const Box box(Mat3::diagonal(-4, -5, 6));
    EXPECT_FALSE(box.is_orthorhombic());
    EXPECT_DOUBLE_EQ(box.volume(), 120);
    EXPECT_DOUBLE_EQ(box.face_height(0), 4);
    const auto r = box.to_cartesian({.25, .3, .4});
    EXPECT_DOUBLE_EQ(r[0], -1);
    EXPECT_DOUBLE_EQ(r[1], -1.5);
    double x = 3.2;
    double y = -4.1;
    double z = 5.3;
    box.min_image(x, y, z);
    EXPECT_NEAR(x, -.8, 1e-13);
    EXPECT_NEAR(y, .9, 1e-13);
    EXPECT_NEAR(z, -.7, 1e-13);
}

TEST(Box, OrthorhombicRejectsNonPositiveLengths)
{
    EXPECT_THROW(Box::orthorhombic(-4, -5, 6), std::invalid_argument);
    EXPECT_THROW(Box::cubic(0), std::invalid_argument);
}

TEST(Box, WrapIntoKeepsTinyNegativeFractionAtLowerFace)
{
    Mat3 h = Mat3::diagonal(4, 5, 6);
    h(0, 1) = 1;
    const Box box(h);
    double x = -1e-300;
    double y = 0;
    double z = 0;
    // The fraction rounds back to 0, not to the upper face: no lattice
    // vector was removed, so the image must not move either.
    ATV::ImageInt image[3] = {0, 0, 0};
    box.wrap_into(x, y, z, image);
    EXPECT_EQ(image[0], 0);
    EXPECT_EQ(image[1], 0);
    EXPECT_EQ(image[2], 0);
    const auto f = box.to_fractional({x, y, z});
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_GE(f[d], 0);
        EXPECT_LT(f[d], 1);
    }
    EXPECT_DOUBLE_EQ(x, 0);
}

TEST(Box, WrapIntoLeavesOpenAxisAndImageUnchanged)
{
    Box box(Mat3::cubic(8), {true, false, true});
    double x = -1;
    double y = 8;
    double z = 9;
    ATV::ImageInt images[3]{};
    box.wrap_into(x, y, z, images);
    EXPECT_EQ(x, 7);
    EXPECT_EQ(y, 8);
    EXPECT_EQ(z, 1);
    EXPECT_EQ(images[0], -1);
    EXPECT_EQ(images[1], 0);
    EXPECT_EQ(images[2], 1);
}

TEST(Box, MinImagePreservesSeparationAcrossOpenFaces)
{
    Box box(Mat3::cubic(8), {false, true, true});
    double x = 7;
    double y = -7;
    double z = 7;
    box.min_image(x, y, z);
    EXPECT_EQ(x, 7);
    EXPECT_EQ(y, 1);
    EXPECT_EQ(z, -1);
}
