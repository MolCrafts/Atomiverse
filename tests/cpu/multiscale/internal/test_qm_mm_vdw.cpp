/// @file tests/cpu/multiscale/internal/test_qm_mm_vdw.cpp
/// @brief Unit tests of `cpu::multiscale::internal::QmMmVdw`
///        (cpu/multiscale/internal/qm_mm_vdw.h): QM–MM LJ mixing and pair
///        selection (esmm-qmmm-03).

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"

using namespace ATV;
using ATV::cpu::multiscale::internal::QmMmVdw;

namespace
{

double launch(const QmMmVdw& pairs, cpu::Frame& f, const std::vector<int>& qm_rows, bool forces)
{
    ATV::test::ListedFrame fixture(f, pairs.cutoff());
    return pairs.launch({fixture.context, f, 0, 0}, qm_rows, forces);
}

std::pair<double, double> cross(const QmMmVdw& pairs, cpu::Frame& f, const std::vector<int>& qm_rows, bool forces,
                                double coulomb)
{
    ATV::test::ListedFrame fixture(f, pairs.cutoff());
    return pairs.cross({fixture.context, f, 0, 0}, qm_rows, forces, coulomb);
}

} // namespace

TEST(QmMmVdw, LaunchMixesCrossTermByLorentzBerthelot)
{
    // Diagonals only → off-diagonal from LB
    QmMmVdw vdw({{{1, 1, 1.0, 2.0}, {2, 2, 4.0, 4.0}}}, 10.0);
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_x)[1] = 4.0;
    f.box = cpu::Box::cubic(20.0);
    // ε = √(1·4) = 2 and σ = (2 + 4)/2 = 3, so the pair energy is
    // 4ε[(σ/r)¹² − (σ/r)⁶] less its value at the cutoff.
    const double inner = std::pow(3.0 / 4.0, 6);
    const double cut = std::pow(3.0 / 10.0, 6);
    const double e = launch(vdw, f, /*qm_rows=*/{0}, /*forces=*/true);
    EXPECT_NEAR(e, 8.0 * (inner * inner - inner) - 8.0 * (cut * cut - cut), 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 48.0 * (2.0 * inner * inner - inner) / 4.0, 1e-13);
}

TEST(QmMmVdw, LaunchSkipsTypeWithoutDiagonalCoefficient)
{
    QmMmVdw vdw({{{1, 1, 1.0, 2.0}}}, 10.0); // type 2 has no diagonal
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_x)[1] = 2.5;
    f.box = cpu::Box::cubic(20.0);
    EXPECT_DOUBLE_EQ(launch(vdw, f, {0}, false), 0.0);
}

TEST(QmMmVdw, LaunchSkipsQmQmAndMmMmPairs)
{
    QmMmVdw vdw({{{1, 1, 1.0, 2.0}}}, 10.0);
    cpu::Frame f(3);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_type)[2] = 1;
    f.span(kAtom_x)[1] = 2.5;
    f.span(kAtom_x)[2] = 5.0;
    f.box = cpu::Box::cubic(20.0);
    // Both atoms QM → no pairs
    EXPECT_DOUBLE_EQ(launch(vdw, f, {0, 1, 2}, false), 0.0);
    // Both MM relative to empty qm_rows
    EXPECT_DOUBLE_EQ(launch(vdw, f, {}, false), 0.0);
}

TEST(QmMmVdw, LaunchShiftsEnergyToZeroAtCutoff)
{
    const double rc = 4.0;
    QmMmVdw vdw({{{1, 1, 0.01, 3.0}}}, rc);
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 1;
    f.box = cpu::Box::cubic(20.0);
    f.span(kAtom_x)[1] = rc - 1e-8;
    const double e_in = launch(vdw, f, {0}, false);
    f.span(kAtom_x)[1] = rc + 1e-8;
    const double e_out = launch(vdw, f, {0}, false);
    EXPECT_NEAR(e_in, 0.0, 1e-6);
    EXPECT_DOUBLE_EQ(e_out, 0.0);
}

TEST(QmMmVdw, CrossCombinesOverrideWithUnshiftedCoulombAndOppositeForces)
{
    QmMmVdw pairs({{1, 1, 1, 1}, {2, 2, 1, 1}, {2, 1, 0.5, 2}}, 4);
    cpu::Frame f(4);
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_type)[i] = i == 1 ? 1 : 2;
        f.span(kAtom_x)[i] = 2. * i;
        f.span(kAtom_charge)[i] = i == 1 ? -1 : 1;
    }
    // Rows 0 and 1 are QM. Only 1–2 lies strictly inside the cutoff.
    auto [lj, coul] = cross(pairs, f, {0, 1}, true, 2);
    EXPECT_DOUBLE_EQ(lj, 2. * (1. / 64 - 1. / 4096));
    EXPECT_DOUBLE_EQ(coul, -1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -5.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 5.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[3], 0);
    f.span(kAtom_charge)[2] = 0;
    auto neutral = cross(pairs, f, {0, 1}, false, 2);
    EXPECT_DOUBLE_EQ(neutral.second, 0);
    EXPECT_DOUBLE_EQ(neutral.first, lj);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 5.5);
}

TEST(QmMmVdw, CrossPreservesCancellationAcrossSeparatedMirrorPairs)
{
    QmMmVdw pairs({}, 4);
    cpu::Frame f(5);
    // Coulomb forces of magnitude 1 and 1/9 cancel in mirror pairs.
    // The weaker pair is interleaved with the stronger one.
    const double x[] = {0, 1, 3, -1, -3};
    for (int i = 0; i < 5; ++i)
    {
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_charge)[i] = 1;
        f.span(kAtom_x)[i] = x[i];
    }
    cross(pairs, f, {0}, true, 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 1. / 9);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST(QmMmVdw, CrossAppliesAxialCutoffOnlyAfterPeriodicWrapping)
{
    QmMmVdw pairs({}, 4);
    cpu::Frame frame(2);
    frame.span(kAtom_x)[1] = 9;
    frame.span(kAtom_charge)[0] = frame.span(kAtom_charge)[1] = 1;
    EXPECT_EQ(cross(pairs, frame, {0}, true, 1).second, 0);
    frame.box = cpu::Box::cubic(10);
    EXPECT_DOUBLE_EQ(cross(pairs, frame, {0}, true, 1).second, 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -1);
}

TEST(QmMmVdw, CrossRejectsOnlyInteractingCoincidentSites)
{
    cpu::Frame frame(2);
    frame.span(kAtom_type)[0] = frame.span(kAtom_type)[1] = 1;
    QmMmVdw lj({{1, 1, 1, 2}}, 4);
    try
    {
        cross(lj, frame, {1}, false, 0);
        FAIL() << "Expected coincident LJ sites to be rejected";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("QM row 1 and MM row 0"), std::string::npos);
    }

    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[1] = 10;
    frame.span(kAtom_charge)[0] = 1;
    frame.span(kAtom_charge)[1] = -1;
    QmMmVdw zero_lj({{1, 1, 0, 2}}, 4);
    EXPECT_THROW(cross(zero_lj, frame, {0}, true, 1), std::invalid_argument);
    EXPECT_DOUBLE_EQ(launch(zero_lj, frame, {0}, true), 0);
    frame.span(kAtom_charge)[1] = 0;
    const auto [vdw, coul] = cross(zero_lj, frame, {0}, true, 1);
    EXPECT_DOUBLE_EQ(vdw, 0);
    EXPECT_DOUBLE_EQ(coul, 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 0);
}

TEST(QmMmVdw, LaunchEmptyTableNeedsNoTypes)
{
    QmMmVdw vdw({}, 5);
    cpu::Frame f(2);
    f.block("atoms").erase(kAtom_type.key);
    cpu::Context ctx;
    EXPECT_EQ(vdw.launch({ctx, f, 0, 0}, {0}, true), 0);
}

TEST(QmMmVdw, LaunchRejectsMissingList)
{
    const QmMmVdw vdw({{1, 1, 1, 2}}, 4);
    cpu::Frame f(2);
    cpu::Context ctx;
    EXPECT_THROW(vdw.launch({ctx, f, 0, 0}, {0}, true), std::runtime_error);
}

/// Energy and forces against the direct sum over nearest images, in cells wider
/// and narrower than twice the cutoff, with the QM rows in any order.
TEST(QmMmVdw, CrossMatchesDirectSumOverNearestImages)
{
    constexpr int n = 40;
    const std::vector<int> qm{17, 3, 30};
    for (const double edge : {20., 11.})
    {
        SCOPED_TRACE(edge);
        cpu::Frame f(n);
        Mat3 cell = Mat3::diagonal(edge, edge, edge);
        cell(0, 1) = 0.2 * edge;
        f.box = cpu::Box(cell);
        std::vector<Vec3> x(n);
        std::vector<double> q(n);
        for (int i = 0; i < n; ++i)
        {
            const int layer = i / 16;
            const double e = 0.02 * std::sin(12.9 * i);
            x[i] = f.box.to_cartesian({(i % 4) / 4. + e, (i / 4 % 4) / 4. - e, layer / 3. + e});
            q[i] = 0.3 * std::cos(3.1 * i);
            f.span(kAtom_x)[i] = x[i][0];
            f.span(kAtom_y)[i] = x[i][1];
            f.span(kAtom_z)[i] = x[i][2];
            f.span(kAtom_charge)[i] = q[i];
            f.span(kAtom_type)[i] = 1;
            f.span(kAtom_tag)[i] = i + 1;
        }
        const double rc = 7;
        const auto [lj, coul] = cross(QmMmVdw({{1, 1, 0.5, 2}}, rc), f, qm, true, 1.5);
        double expected_lj = 0;
        double expected_coul = 0;
        std::vector<Vec3> force(n);
        const double c6 = std::pow(2 / rc, 6);
        for (const int i : qm)
        {
            for (int j = 0; j < n; ++j)
            {
                Vec3 d = x[i] - x[j];
                f.box.min_image(d[0], d[1], d[2]);
                const double r = d.norm();
                if (std::ranges::count(qm, j) || r >= rc)
                    continue;
                const double s6 = std::pow(2 / r, 6);
                expected_lj += 2 * (s6 * s6 - s6 - c6 * c6 + c6);
                expected_coul += 1.5 * q[i] * q[j] / r;
                const Vec3 pair = d * ((12 * (2 * s6 * s6 - s6) + 1.5 * q[i] * q[j] / r) / (r * r));
                force[i] = force[i] + pair;
                force[j] = force[j] - pair;
            }
        }
        EXPECT_NEAR(lj, expected_lj, 1e-12);
        EXPECT_NEAR(coul, expected_coul, 1e-12);
        for (int i = 0; i < n; ++i)
        {
            EXPECT_NEAR(f.span(kAtom_fx)[i], force[i][0], 1e-12);
            EXPECT_NEAR(f.span(kAtom_fy)[i], force[i][1], 1e-12);
            EXPECT_NEAR(f.span(kAtom_fz)[i], force[i][2], 1e-12);
        }
    }
}
