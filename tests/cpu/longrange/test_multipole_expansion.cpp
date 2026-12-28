/// @file tests/cpu/longrange/test_multipole_expansion.cpp
/// @brief Unit tests of cpu/longrange/multipole_expansion.h: the solid
///        harmonics and `MultipoleExpansion` / `LocalExpansion` (P2M, M2P).
///        L2P is reached only through M2L and is tested with `M2L`.

#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/longrange/multipole_expansion.h"

using namespace ATV;
using ATV::longrange::irregular_solid;
using ATV::longrange::LocalExpansion;
using ATV::longrange::MultipoleExpansion;
using ATV::longrange::regular_solid;

TEST(MultipoleExpansion, ConstructorRejectsNegativeOrder)
{
    EXPECT_THROW(MultipoleExpansion(-1, Vec3::zeros()), std::invalid_argument);
}

TEST(LocalExpansion, ConstructorRejectsNegativeOrder)
{
    EXPECT_THROW(LocalExpansion(-1, Vec3::zeros()), std::invalid_argument);
}

TEST(MultipoleExpansion, EvaluateOfCentredChargeIsExactCoulomb)
{
    // Single charge at the expansion centre → M_00 = q, Φ = q/r.
    MultipoleExpansion M(4, Vec3{0, 0, 0});
    M.accumulate(2.5, Vec3{0, 0, 0});
    const Vec3 p{3.0, 4.0, 0.0}; // |p| = 5
    EXPECT_NEAR(M.evaluate(p), 2.5 / 5.0, 1e-12);
}

TEST(MultipoleExpansion, EvaluateConvergesGeometricallyWithOrder)
{
    // Source at (0.1, -0.2, 0.15); evaluate at (3, 0, 0). Separation ratio
    // c ≈ 3 / 0.27 ≈ 11 — error should drop geometrically with p.
    const Vec3 src{0.1, -0.2, 0.15};
    const Vec3 eval{3.0, 0.0, 0.0};
    const AccReal q = 1.0;
    const AccReal exact = q / (eval - src).norm();

    AccReal prev_err = 1e300;
    for (int p = 0; p <= 10; ++p)
    {
        MultipoleExpansion M(p, Vec3::zeros());
        M.accumulate(q, src);
        const AccReal approx = M.evaluate(eval);
        const AccReal err = std::abs(approx - exact);
        if (p >= 2)
        {
            EXPECT_LT(err, prev_err) << "p=" << p;
        }
        // High-p absolute accuracy.
        if (p >= 8)
        {
            EXPECT_LT(err, 1e-10) << "p=" << p;
        }
        prev_err = err;
    }
}

TEST(MultipoleExpansion, RegularSolidTimesIrregularSolidIsInverseDistance)
{
    // R_00 I_00 = 1/r.
    const Vec3 r{1.2, -0.7, 0.4};
    const auto R = regular_solid(0, 0, r);
    const auto I = irregular_solid(0, 0, r);
    EXPECT_NEAR((R * I).real(), 1.0 / r.norm(), 1e-14);
    EXPECT_NEAR((R * I).imag(), 0.0, 1e-14);
}
