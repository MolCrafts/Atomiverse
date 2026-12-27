/// @file tests/cpu/bias/test_dihedral_cv.cpp
/// @brief Unit tests of `cpu::bias::DihedralCV` (cpu/bias/dihedral_cv.h).
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace {

// Planar trans: i(1,0,0), j(0,0,0), k(0,1,0), l(-1,1,0) → φ = +π
// Planar cis: l at (1,1,0) → φ = 0
cpu::Frame planar_dihedral(double lx, double ly) {
    cpu::Frame f(4);
    f.span(kAtom_x)[0] = 1;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_x)[2] = 0;
    f.span(kAtom_y)[2] = 1;
    f.span(kAtom_z)[2] = 0;
    f.span(kAtom_x)[3] = lx;
    f.span(kAtom_y)[3] = ly;
    f.span(kAtom_z)[3] = 0;
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(50.0);
    return f;
}

} // namespace

TEST(DihedralCV, EvaluateReturnsZeroForPlanarCis) {
    auto f = planar_dihedral(1.0, 1.0);
    cpu::bias::DihedralCV cv(1, 2, 3, 4);
    cv.build(f);
    EXPECT_NEAR(cv.evaluate(f, nullptr), 0.0, 1e-12);
}

TEST(DihedralCV, EvaluateReturnsPiForPlanarTrans) {
    auto f = planar_dihedral(-4.0, 1.0);
    cpu::bias::DihedralCV cv(1, 2, 3, 4);
    cv.build(f);
    // The last leg divides the oriented volume by four. In binary64
    // the adjacent heights then normalize to signed zeros.
    const auto step = std::numeric_limits<StorageReal>::denorm_min();
    double gradient[12];
    for (StorageReal h : {-step, StorageReal(-0.0), step, StorageReal(0)}) {
        f.span(kAtom_z)[3] = h;
        const double expected = h > 0 ? -units::pi : units::pi;
        EXPECT_EQ(cv.evaluate(f, nullptr), expected);
        EXPECT_EQ(cv.evaluate(f, gradient), expected);
    }
}

TEST(DihedralCV, EvaluateDistinguishesAdjacentSidesOfTiltedTrans) {
    auto f = planar_dihedral(-1, 1);
    auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    x[0] = 1.125 + 10 * 0x1p-30;
    y[0] = 0.5;
    z[0] = 1.25;
    x[2] = 0.75;
    y[2] = 1.5;
    z[2] = -0.5;
    x[3] = x[2] - 1.5 * x[0];
    y[3] = y[2] - 1.5 * y[0];
    const StorageReal trans = z[2] - 1.5 * z[0];
    cpu::bias::DihedralCV cv(1, 2, 3, 4);
    cv.build(f);
    double gradient[12];
    for (StorageReal h : {std::nextafter(trans, StorageReal(-3)), trans,
                          std::nextafter(trans, StorageReal(-2))}) {
        z[3] = h;
        const double expected = h > trans ? -units::pi : units::pi;
        const double tolerance = std::numeric_limits<StorageReal>::epsilon();
        EXPECT_NEAR(cv.evaluate(f, nullptr), expected, tolerance);
        EXPECT_NEAR(cv.evaluate(f, gradient), expected, tolerance);
    }
}

TEST(DihedralCV, EvaluateGradientMatchesFiniteDifference) {
    auto f = planar_dihedral(0.5, 1.0);
    // Lift l slightly out of plane for nonzero sin.
    f.span(kAtom_z)[3] = 0.3;
    cpu::bias::DihedralCV cv(1, 2, 3, 4);
    cv.build(f);
    std::vector<double> g(12, 0.0);
    cv.evaluate(f, g.data());
    const double h = 1e-6;
    for (int a = 0; a < 4; ++a) {
        for (int d = 0; d < 3; ++d) {
            auto fp = f;
            auto fm = f;
            StorageReal* xp = (d == 0)   ? fp.span(kAtom_x)
                              : (d == 1) ? fp.span(kAtom_y)
                                         : fp.span(kAtom_z);
            StorageReal* xm = (d == 0)   ? fm.span(kAtom_x)
                              : (d == 1) ? fm.span(kAtom_y)
                                         : fm.span(kAtom_z);
            xp[a] += h;
            xm[a] -= h;
            const double gp =
                (cv.evaluate(fp, nullptr) - cv.evaluate(fm, nullptr))
                / (2.0 * h);
            EXPECT_NEAR(g[3 * a + d], gp, 2e-5) << "atom " << a << " dim " << d;
        }
    }
}

TEST(DihedralCV, EvaluateRetainsPlanarGradientAcrossRowChanges) {
    auto f = planar_dihedral(1, 1);
    cpu::bias::DihedralCV cv(1, 2, 3, 4);
    cv.build(f);
    double grad[12];
    for (double x : {1., -1.}) {
        f.span(kAtom_x)[3] = x;
        cv.evaluate(f, grad);
        EXPECT_DOUBLE_EQ(grad[2], 1);
        EXPECT_DOUBLE_EQ(grad[5], -1);
        EXPECT_DOUBLE_EQ(grad[8], x);
        EXPECT_DOUBLE_EQ(grad[11], -x);
    }
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.clear_tag_index();
    f.rebuild_tag_index(0, 4);
    EXPECT_DOUBLE_EQ(cv.evaluate(f, nullptr), 0);
    f.span(kAtom_x)[3] = 0;
    EXPECT_THROW(cv.evaluate(f, nullptr), std::runtime_error);
}
