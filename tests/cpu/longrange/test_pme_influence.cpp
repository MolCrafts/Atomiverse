/// @file tests/cpu/longrange/test_pme_influence.cpp
/// @brief Unit tests of the PME reciprocal-space kernels
///        (cpu/longrange/pme_influence.h): `pme_build_influence_tables` and
///        `pme_interpolate_forces` in a skew cell. No Frame/Component/MPI/FFTW.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/longrange/pme_influence.h"
#include "atomiverse/cpu/longrange/pme_spline.h"

using namespace ATV;

TEST(PmeInfluence, PmeBuildInfluenceTablesUsesReciprocalColumnVector)
{
    Mat3 h = Mat3::diagonal(4.0, 5.0, 6.0);
    h(0, 1) = 1.5;
    h(2, 0) = 0.8;
    const Mat3 inv = h.inverse();
    const int K[3] = {4, 4, 4};
    const double mod[] = {1, 1, 1, 1};
    longrange::PmeInfluenceTables table;
    longrange::pme_build_influence_tables(K, mod, mod, mod, inv, 0.4, table);
    const Vec3 m = inv.transpose() * Vec3{1, 1, -1};
    const int index = 3 + 4 * (1 + 4 * 1);
    EXPECT_NEAR(table.mx[index], m[0], 1e-14);
    EXPECT_NEAR(table.my[index], m[1], 1e-14);
    EXPECT_NEAR(table.mz[index], m[2], 1e-14);
    const double expected = std::exp(-units::pi * units::pi * m.norm_squared() / 0.16) / m.norm_squared();
    EXPECT_NEAR(table.H[index], expected, 1e-14);
}

/// Cartesian forces are H^-T times the fractional-coordinate gradient.
TEST(PmeInfluence, PmeInterpolateForcesAppliesInverseTransposeInSkewCell)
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
    std::vector<std::complex<double>> grid(static_cast<std::size_t>(K[0]) * K[1] * K[2]);
    for (std::size_t i = 0; i < grid.size(); ++i)
        grid[i] = std::sin(0.37 * static_cast<double>(i));
    const StorageReal q[] = {0.7};
    AccReal fx[1]{};
    AccReal fy[1]{};
    AccReal fz[1]{};
    AccReal sxforce[1]{};
    AccReal syforce[1]{};
    AccReal szforce[1]{};
    longrange::pme_interpolate_forces(q, 1, order, K, inv, 1.0, 1.0, base, theta, dtheta, grid.data(), fx, fy, fz);
    longrange::pme_interpolate_forces(q, 1, order, K, identity, 1.0, 1.0, base_ref, theta_ref, dtheta_ref, grid.data(),
                                      sxforce, syforce, szforce);
    const Vec3 expected = inv.transpose() * Vec3{sxforce[0], syforce[0], szforce[0]};
    EXPECT_NEAR(fx[0], expected[0], 1e-11);
    EXPECT_NEAR(fy[0], expected[1], 1e-11);
    EXPECT_NEAR(fz[0], expected[2], 1e-11);
}
