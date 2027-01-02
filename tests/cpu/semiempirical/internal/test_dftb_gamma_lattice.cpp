/// @file tests/cpu/semiempirical/internal/test_dftb_gamma_lattice.cpp
/// @brief Unit tests of `internal::GammaLattice`
///        (cpu/semiempirical/internal/dftb_gamma_lattice.h): the periodic γ
///        must not depend on the Ewald split, and energy and gradient must
///        follow a rigid rotation of a non-symmetric cell.
///
/// The real-space image walk and the reciprocal sum have to describe the same
/// lattice (lattice vectors = cell columns). If they disagree, γ depends on
/// the splitting parameter α, which a correct Ewald sum never does.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"

using namespace ATV;
using ATV::cpu::semiempirical::internal::GammaLattice;

namespace
{

/// Two charged sites in a non-symmetric cell and the same pair rigidly
/// rotated by 0.37 rad about z together with the cell.
struct RotatedPair
{
    Mat3 rotation;
    std::vector<double> dq = {0.3, -0.3};
    GammaLattice a, b;

    static GammaLattice make(const Mat3& h, const Vec3& p0, const Vec3& p1)
    {
        const double x[] = {p0[0], p1[0]};
        const double y[] = {p0[1], p1[1]};
        const double z[] = {p0[2], p1[2]};
        const double u[] = {20, 25};
        return {2, u, x, y, z, cpu::Box(h), true, 5, 1e-7};
    }
    static Mat3 cell()
    {
        Mat3 h = Mat3::diagonal(4.0, 5.0, 6.0);
        h(0, 1) = 1.5;
        h(1, 2) = 0.8;
        return h;
    }
    static Mat3 rot()
    {
        Mat3 r = Mat3::diagonal(1.0, 1.0, 1.0);
        const double c = std::cos(0.37);
        const double s = std::sin(0.37);
        r(0, 0) = c;
        r(0, 1) = -s;
        r(1, 0) = s;
        r(1, 1) = c;
        return r;
    }

    RotatedPair()
        : rotation(rot()), a(make(cell(), cell() * Vec3{0.1, 0.2, 0.3}, cell() * Vec3{0.4, 0.7, 0.6})),
          b(make(rot() * cell(), rot() * (cell() * Vec3{0.1, 0.2, 0.3}), rot() * (cell() * Vec3{0.4, 0.7, 0.6})))
    {
    }
};

} // namespace

TEST(GammaLattice, AddGradientRetainsTheMolecularCoulombTailOnce)
{
    // Elstner et al., PRB 58, 7260 (1998). At 30 A with U=10 eV,
    // exp(-3.2 U R) in atomic units is below 1e-28. The screened
    // kernel and derivative equal the bare Coulomb values to 1e-12.
    constexpr double r = 30.;
    constexpr double u[] = {10., 10.};
    constexpr double x[] = {0., r};
    constexpr double zeros[] = {0., 0.};
    cpu::Frame frame(2);
    frame.span(kAtom_x)[1] = r;
    EXPECT_THROW(GammaLattice(2, u, x, zeros, zeros, frame.box, false, 1., .5), std::invalid_argument);
    cpu::FramePairs pairs(frame, r + 1., cpu::NeighborListMode::Full);
    const GammaLattice gamma(2, u, x, zeros, zeros, frame.box, false, 1., .5,
                             pairs.context().runtime.md.full_pair_list);
    constexpr double coulomb = units::kHartreeInEv * units::kBohrInAngstrom;
    EXPECT_NEAR(gamma.pair(0, 1), coulomb / r, 1e-12);
    const double dq[] = {1., -1.};
    double fx[2]{};
    double fy[2]{};
    double fz[2]{};
    gamma.add_gradient(dq, fx, fy, fz, nullptr);
    EXPECT_NEAR(fx[0], coulomb / (r * r), 1e-12);
    EXPECT_NEAR(fx[1], -fx[0], 1e-12);
}

TEST(GammaLattice, PairIsIndependentOfEwaldSplitOnSkewCell)
{
    Mat3 cell = Mat3::diagonal(7.0, 6.5, 8.0);
    cell(0, 1) = 2.4;  // xy (LAMMPS-form H: lattice vectors are columns)
    cell(0, 2) = -1.3; // xz
    cell(1, 2) = 1.9;  // yz
    cpu::Box box;
    box.set_cell(cell);
    constexpr int n = 4;
    const double u[n] = {11.0, 9.5, 12.5, 10.0};
    const double x[n] = {0.3, 2.9, 5.1, 1.7};
    const double y[n] = {0.4, 1.8, 4.6, 3.9};
    const double z[n] = {0.2, 3.3, 1.1, 6.4};
    const GammaLattice short_split(n, u, x, y, z, box, true, 6.0, 1e-10);
    const GammaLattice long_split(n, u, x, y, z, box, true, 11.0, 1e-10);
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b < n; ++b)
            EXPECT_NEAR(short_split.pair(a, b), long_split.pair(a, b), 1e-7) << "gamma(" << a << "," << b << ")";
    }
}

TEST(GammaLattice, EnergyIsInvariantUnderCellRotation)
{
    const RotatedPair p;
    EXPECT_NEAR(p.a.energy(p.dq), p.b.energy(p.dq), 1e-10);
}

TEST(GammaLattice, AddGradientRotatesWithCell)
{
    const RotatedPair p;
    double fx[2]{};
    double fy[2]{};
    double fz[2]{};
    double gx[2]{};
    double gy[2]{};
    double gz[2]{};
    p.a.add_gradient(p.dq.data(), fx, fy, fz, nullptr);
    p.b.add_gradient(p.dq.data(), gx, gy, gz, nullptr);
    for (int i = 0; i < 2; ++i)
    {
        const auto expected = p.rotation * Vec3{fx[i], fy[i], fz[i]};
        EXPECT_NEAR(gx[i], expected[0], 1e-10);
        EXPECT_NEAR(gy[i], expected[1], 1e-10);
        EXPECT_NEAR(gz[i], expected[2], 1e-10);
    }
}

TEST(GammaLattice, RefreshPointsWithFullImageRowsIsIndependentOfEwaldSplit)
{
    // The Ewald identity is independent of the real/reciprocal partition.
    cpu::Frame frame(2);
    frame.box = cpu::Box(RotatedPair::cell());
    const double u[]{20., 25.};
    const double x[]{.5, 2.};
    const double y[]{.25, 2.5};
    const double z[]{.5, 3.};
    for (int a = 0; a < 2; ++a)
    {
        frame.span(kAtom_x)[a] = x[a];
        frame.span(kAtom_y)[a] = y[a];
        frame.span(kAtom_z)[a] = z[a];
    }
    cpu::FramePairs pairs(frame, 12., cpu::NeighborListMode::Full);
    const cpu::semiempirical::internal::DftbImages images(pairs.context(), 12.);
    GammaLattice short_split(2, 6., 1e-12);
    short_split.prepare_screened(u, frame.box);
    short_split.refresh_points(x, y, z, frame.box, &images);
    const GammaLattice long_split(2, u, x, y, z, frame.box, true, 11., 1e-12);
    for (int a = 0; a < 2; ++a)
    {
        for (int b = 0; b < 2; ++b)
            EXPECT_NEAR(short_split.pair(a, b), long_split.pair(a, b), 1e-8);
    }
}

TEST(GammaLattice, RefreshPointsRequiresPreparedScreenedCell)
{
    // ceil(2 alpha sqrt(-log accuracy) Lx / 2π) rises from 4 to 5.
    GammaLattice kernel(1, 12., 1e-12);
    const double u[]{11.};
    const double origin[]{0.};
    kernel.prepare_screened(u, cpu::Box(Mat3::diagonal(5.17, 5.26, 4.19)));
    const cpu::Box expanded(Mat3::diagonal(5.30, 5.26, 4.19));
    EXPECT_THROW(kernel.refresh_points(origin, origin, origin, expanded), std::logic_error);
    kernel.prepare_cell(expanded);
    EXPECT_NO_THROW(kernel.refresh_points(origin, origin, origin, expanded));
}
