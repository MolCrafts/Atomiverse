/// @file tests/cpu/multiscale/internal/test_defect_radius.cpp
/// @brief Analytic reaction certificates for signed unit dislocations.
#include "atomiverse/cpu/multiscale/internal/defect_radius.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace
{
using ATV::cpu::multiscale::internal::defect_radius;
using ATV::cpu::multiscale::internal::DefectMesh;
using ATV::cpu::multiscale::internal::DefectWeight;
using Point = std::array<double, 2>;
using Face = std::array<int, 3>;
constexpr std::array square{Point{0, 0}, Point{1, 0}, Point{1, 1}, Point{0, 1}, Point{.5, .5}};
constexpr std::array fan{Face{0, 1, 4}, Face{1, 2, 4}, Face{2, 3, 4}, Face{3, 0, 4}};
constexpr std::array halves{DefectWeight{0, .5}, DefectWeight{1, .5}};

TEST(DefectRadius, DefectRadiusSeparatesSelectedAndProbedLayers)
{
    const DefectMesh mesh(square, fan);
    // Each triangle contributes (a² + ab + b²)/3 on its two spokes.
    // Closed spokes (0,1/2,0,0), open (-1,1,-1)/4 and full (-1,3,-1,-1)/8
    // give costs 1/6, 1/24 and 5/48 respectively.
    const auto local = defect_radius(mesh, halves, 0, 1, .5);
    EXPECT_EQ(local.radius, 0U);
    EXPECT_EQ(local.probe, 0U);
    EXPECT_EQ(local.selected_faces, 2U);
    EXPECT_EQ(local.probed_faces, 2U);
    EXPECT_NEAR(local.lower, 1. / 24, 1e-10);
    EXPECT_NEAR(local.upper, 1. / 6, 1e-10);

    const auto refined = defect_radius(mesh, halves, 0, 1, .3);
    EXPECT_EQ(refined.radius, 0U);
    EXPECT_EQ(refined.probe, 1U);
    EXPECT_EQ(refined.selected_faces, 2U);
    EXPECT_EQ(refined.probed_faces, 4U);
    EXPECT_LE(refined.lower, 5.L / 48);
    EXPECT_GE(refined.upper, 5.L / 48);
    EXPECT_NEAR(refined.selected.cost, 1. / 6, 1e-12);
    ASSERT_EQ(refined.selected.edges.size(), 1U);
    EXPECT_EQ(mesh.edges()[refined.selected.edges[0].edge], (std::array{1, 4}));
    EXPECT_NEAR(refined.selected.edges[0].value, .5, 1e-12);

    for (double limit : {.125, 0x1p-600, std::numeric_limits<double>::denorm_min()})
    {
        const auto full = defect_radius(mesh, halves, 0, 1, limit);
        EXPECT_EQ(full.radius, 1U);
        EXPECT_EQ(full.probe, 1U);
        EXPECT_EQ(full.selected_faces, 4U);
        EXPECT_EQ(full.probed_faces, 4U);
        EXPECT_NEAR(full.selected.cost, 5. / 48, 1e-12);
    }
}

TEST(DefectRadius, DefectRadiusRejectsAnUnresolvedEquality)
{
    const DefectMesh mesh(square, fan);
    // sqrt(1/6 - 5/48) = 1/4. Neither strict failure nor success
    // follows at equality from outward-rounded numerical cost intervals.
    EXPECT_THROW((void)defect_radius(mesh, halves, 0, 1, .25), std::invalid_argument);
    EXPECT_EQ(defect_radius(mesh, halves, 0, 1, .25 + 0x1p-24).radius, 0U);
    EXPECT_EQ(defect_radius(mesh, halves, 0, 1, .25 - 0x1p-24).radius, 1U);
}

TEST(DefectRadius, DefectRadiusRespectsSignAndPermutedRows)
{
    const auto minus = defect_radius(DefectMesh(square, fan), halves, 0, -1, .3);
    ASSERT_EQ(minus.selected.edges.size(), 1U);
    EXPECT_NEAR(minus.selected.edges[0].value, -.5, 1e-12);

    // Reverse node numbering, reorder faces and list the owner last.
    constexpr std::array points{square[4], square[3], square[2], square[1], square[0]};
    constexpr std::array faces{Face{2, 1, 0}, Face{4, 3, 0}, Face{1, 4, 0}, Face{3, 2, 0}};
    const DefectMesh reversed(points, faces);
    const auto result = defect_radius(reversed, std::array{DefectWeight{3, .5}, DefectWeight{1, .5}}, 1, -1, .3);
    EXPECT_EQ(result.radius, 0U);
    EXPECT_EQ(result.probe, 1U);
    ASSERT_EQ(result.selected.edges.size(), 1U);
    EXPECT_EQ(reversed.edges()[result.selected.edges[0].edge], (std::array{0, 3}));
    EXPECT_NEAR(result.selected.edges[0].value, .5, 1e-12);
}

TEST(DefectRadius, DefectRadiusDistinguishesAnExactZeroFromARoundedOwner)
{
    const DefectMesh mesh(square, fan);
    const auto zero = defect_radius(mesh, std::array{DefectWeight{1, 1}}, 1, -1, 0x1p-600);
    EXPECT_EQ(zero.radius, 0U);
    EXPECT_EQ(zero.probe, 0U);
    EXPECT_EQ(zero.selected_faces, 1U);
    EXPECT_EQ(zero.probed_faces, 1U);
    EXPECT_EQ(zero.lower, 0);
    EXPECT_EQ(zero.upper, 0);
    EXPECT_EQ(zero.selected.cost, 0);
    EXPECT_TRUE(zero.selected.edges.empty());

    // Reaction is half the off-owner fraction. Squaring either this
    // reaction or the smaller budget in binary64 would give zero.
    constexpr double sliver = 0x1p-598;
    constexpr std::array areas{DefectWeight{0, 1}, DefectWeight{1, sliver}};
    const auto small = defect_radius(mesh, areas, 0, 1, sliver);
    ASSERT_EQ(small.selected.edges.size(), 1U);
    EXPECT_NEAR(small.selected.edges[0].value / sliver, 1, 1e-12);
    const auto full = defect_radius(mesh, areas, 0, 1, sliver / 4);
    EXPECT_EQ(full.radius, 1U);
    // Compare in units of sliver squared without forming that square.
    EXPECT_NEAR(std::scalbn(full.selected.cost, full.selected.cost_exponent + 1196), 5. / 12, 1e-12);
    EXPECT_LE(std::scalbn(full.lower, full.cost_exponent + 1196), 5.L / 12);
    EXPECT_GE(std::scalbn(full.upper, full.cost_exponent + 1196), 5.L / 12);
    EXPECT_NEAR(std::scalbn(small.lower, small.cost_exponent + 1196), 1. / 6, 1e-10);
    EXPECT_NEAR(std::scalbn(small.upper, small.cost_exponent + 1196), 2. / 3, 1e-10);
    EXPECT_THROW((void)defect_radius(mesh, areas, 0, 1, sliver / 2), std::invalid_argument);
    EXPECT_EQ(defect_radius(mesh, areas, 0, 1, sliver * (.5 - 0x1p-24)).radius, 1U);
    EXPECT_EQ(defect_radius(mesh, areas, 0, 1, sliver * (.5 + 0x1p-24)).radius, 0U);
    EXPECT_EQ(defect_radius(mesh, areas, 0, 1, std::numeric_limits<double>::max()).radius, 0U);
}

TEST(DefectRadius, DefectRadiusExpandsAcrossEdgesAndChecksEqualCostLayers)
{
    constexpr std::array points{Point{0, 0}, Point{4, 0}, Point{4, 4}, Point{0, 4},
                                Point{1, 1}, Point{3, 1}, Point{3, 3}, Point{1, 3}};
    constexpr std::array faces{Face{0, 1, 5}, Face{0, 5, 4}, Face{1, 2, 6}, Face{1, 6, 5}, Face{2, 3, 7},
                               Face{2, 7, 6}, Face{3, 0, 4}, Face{3, 4, 7}, Face{4, 5, 6}, Face{4, 6, 7}};
    const DefectMesh mesh(points, faces);
    // Exact elimination of Mx = D^T lambda, Dx = (1/2,-1/2,0,...) with
    // Whitney mass integrated at the three side midpoints of each triangle.
    // On 2,5,8 faces, U = (5/8,55/108,523/1080)/4 and L_2 = 18367/159840.
    const auto walk = defect_radius(mesh, halves, 0, 1, .15);
    EXPECT_EQ(walk.radius, 1U);
    EXPECT_EQ(walk.probe, 2U);
    EXPECT_EQ(walk.selected_faces, 5U);
    EXPECT_EQ(walk.probed_faces, 8U);
    EXPECT_NEAR(walk.selected.cost, 55. / 432, 1e-12);
    EXPECT_NEAR(walk.lower, 18367. / 159840, 1e-10);

    // Moving the source pair to the central square gives U_0 = U_1 = 1/12,
    // L_1 = 5/108 and C = 2/27. Both decisions need the full disk.
    constexpr std::array center{DefectWeight{8, .5}, DefectWeight{9, .5}};
    const auto loose = defect_radius(mesh, center, 8, 1, .125);
    EXPECT_EQ(loose.radius, 0U);
    EXPECT_EQ(loose.probe, 2U);
    const auto tight = defect_radius(mesh, center, 8, 1, .0625);
    EXPECT_EQ(tight.radius, 2U);
    EXPECT_EQ(tight.probe, 2U);
    EXPECT_NEAR(tight.selected.cost, 2. / 27, 1e-12);
}

TEST(DefectRadius, DefectRadiusProvesZeroReactionBeforeAllFacesAreSelected)
{
    // Append one ear to side 23. Its only shared edge has zero flux,
    // so the four fan faces already attain the disk optimum at layer 1.
    constexpr std::array points{square[0], square[1], square[2], square[3], square[4], Point{.5, 1.5}};
    constexpr std::array faces{fan[0], fan[1], fan[2], fan[3], Face{3, 2, 5}};
    const auto ear = defect_radius(DefectMesh(points, faces), halves, 0, 1, 0x1p-600);
    EXPECT_EQ(ear.radius, 1U);
    EXPECT_EQ(ear.probe, 1U);
    EXPECT_EQ(ear.selected_faces, 4U);
    EXPECT_EQ(ear.probed_faces, 4U);
    EXPECT_NEAR(ear.selected.cost, 5. / 48, 1e-12);

    // The strip has no interior nodes, hence no gradient directions.
    // Two cuts on the initial pair still allow flux in the open problem.
    constexpr std::array strip{Point{0, 0}, Point{1, 0}, Point{2, 0}, Point{0, 1}, Point{1, 1}, Point{2, 1}};
    constexpr std::array cells{Face{0, 1, 4}, Face{0, 4, 3}, Face{1, 2, 5}, Face{1, 5, 4}};
    constexpr std::array center{DefectWeight{0, .5}, DefectWeight{3, .5}};
    const auto flat = defect_radius(DefectMesh(strip, cells), center, 0, 1, 0x1p-600);
    EXPECT_EQ(flat.radius, 0U);
    EXPECT_EQ(flat.probe, 1U);
    EXPECT_EQ(flat.selected_faces, 2U);
    EXPECT_EQ(flat.probed_faces, 4U);
}

TEST(DefectRadius, DefectRadiusRejectsMalformedOrDisconnectedColumns)
{
    const DefectMesh mesh(square, fan);
    EXPECT_THROW((void)defect_radius(mesh, {}, 0, 1, .5), std::invalid_argument);
    for (int row : {-1, 0, 2, 4}) // Face 2 touches face 0 only at a vertex.
    {
        const std::array bad{halves[0], DefectWeight{row, .5}};
        EXPECT_THROW((void)defect_radius(mesh, bad, 0, 1, .5), std::invalid_argument);
    }
    for (int owner : {-1, 2, 4})
        EXPECT_THROW((void)defect_radius(mesh, halves, owner, 1, .5), std::invalid_argument);
    for (double weight :
         {-.5, 0., .25, 1.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        const std::array bad{halves[0], DefectWeight{1, weight}};
        EXPECT_THROW((void)defect_radius(mesh, bad, 0, 1, .5), std::invalid_argument);
    }
}

TEST(DefectRadius, DefectRadiusRequiresASignedUnitAndPositiveFiniteBudgetEvenAtZero)
{
    const DefectMesh mesh(square, fan);
    constexpr std::array areas{DefectWeight{0, 1}};
    for (int sign : {-2, 0, 2})
        EXPECT_THROW((void)defect_radius(mesh, areas, 0, sign, .5), std::invalid_argument);
    for (double budget : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)defect_radius(mesh, areas, 0, 1, budget), std::invalid_argument);
}
} // namespace
