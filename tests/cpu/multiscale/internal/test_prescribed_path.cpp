/// @file tests/cpu/multiscale/internal/test_prescribed_path.cpp
/// @brief Analytic shape integrals and invalid surface paths.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/prescribed_path.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::MovingFrame;
using ATV::cpu::multiscale::internal::prescribed_path;
using Faces = std::vector<std::vector<int>>;
using Owners = std::vector<std::size_t>;

struct Sample
{
    std::vector<Vec3> nodes, points;
    std::vector<Vec3> forces = std::vector<Vec3>(points.size(), Vec3::zeros());
    std::vector<double> rates = std::vector<double>(points.size(), -1);
    std::vector<double> temperatures = std::vector<double>(nodes.size(), 300);

    [[nodiscard]] MovingFrame frame() const { return {points, forces, rates, nodes, temperatures}; }
};

TEST(PrescribedPath, PrescribedPathIntegratesWarpedQuadAndTriangleInOriginalAtomAndFaceOrder)
{
    // Q1 with u=(1+t)/2, v=(1+t)/4 gives a cubic path in z. At t=1
    // it reaches the shared edge and continues on the triangle with
    // barycentric weights ((3-t)/4,(3-t)/4,(t-1)/2). Coefficients of
    // 8H = A + B s + C s² in global node order, with s reset at the edge.
    constexpr int a[2][5] = {{3, 3, 1, 1, 0}, {0, 4, 4, 0, 0}};
    constexpr int b[2][5] = {{-4, 2, 2, 0, 0}, {0, -2, -2, 0, 4}};
    constexpr int c[2][5] = {{1, -1, 1, -1, 0}, {0, 0, 0, 0, 0}};
    const std::array<Vec3, 3> path{{{11. / 8, 0.5, 0.125}, {3.5, 1, 1}, {5.25, 1, 1.75}}};
    const auto sample = [&](int k) {
        const double t = k;
        return Sample{{{t, 0, 0}, {3 + t, 0, 0}, {2 + t, 2, 1 + t}, {t, 2, 0}, {4 + t, 1, 2}}, {{t, 0, 0}, path[k]}};
    };
    for (std::size_t q : {0, 1})
    {
        const Faces faces = q == 0 ? Faces{{0, 1, 2, 3}, {2, 1, 4}} : Faces{{4, 1, 2}, {2, 1, 0, 3}};
        Owners prior;
        for (int k = 0; k < 2; ++k)
        {
            const Owners owners{q, k == 0 ? q : 1 - q};
            const auto m = prescribed_path(faces, sample(k).frame(), sample(k + 1).frame(), owners, prior);
            ASSERT_EQ(m.size(), 2U);
            for (std::size_t j = 0; j < 4; ++j)
                EXPECT_EQ(m[0].m0[j], faces[q][j] == 0 ? 1 : 0);
            EXPECT_TRUE(m[1].polynomial);
            EXPECT_EQ(m[1].gap, 0);
            const auto& face = faces[owners[1]];
            for (std::size_t j = 0; j < face.size(); ++j)
            {
                const int i = face[j];
                const auto integral = [&](int r) {
                    return (a[k][i] / (r + 1.) + b[k][i] / (r + 2.) + c[k][i] / (r + 3.)) / 8;
                };
                EXPECT_NEAR(m[1].m0[j], integral(0), 1e-12);
                EXPECT_NEAR(m[1].m1[j], integral(1), 1e-12);
                EXPECT_NEAR(m[1].m2[j], integral(2), 1e-12);
                const auto p = m[1].begin[j];
                const auto r = m[1].quadratic[j];
                const auto slope = m[1].end[j] - p - r;
                for (double s : {0., 0.5 - std::sqrt(0.15), 0.5, 0.5 + std::sqrt(0.15), 1.})
                {
                    EXPECT_NEAR(p + s * (slope + s * r), (a[k][i] + s * (b[k][i] + s * c[k][i])) / 8, 1e-12);
                    EXPECT_NEAR(slope + 2 * s * r, (b[k][i] + 2 * s * c[k][i]) / 8, 1e-12);
                }
            }
            prior = owners;
        }
    }
}

TEST(PrescribedPath, PrescribedPathAllowsAVertexChangeAlongASharedEdgeOnAVerticalSurface)
{
    // In the yz plane the path runs along edge (1,4), so H1=1-s and H4=s.
    const double y = 0x1p30;
    Sample f{{{0, y, 0}, {0, y + 1, 0}, {0, y + 1, 1}, {0, y, 1}, {0, y + 2, 0}}, {{0, y + 1, 0}}};
    auto g = f;
    g.points[0] = g.nodes[4];
    const auto m = prescribed_path(Faces{{0, 1, 2, 3}, {2, 1, 4}}, f.frame(), g.frame(), Owners{1}, Owners{0});
    ASSERT_EQ(m.size(), 1U);
    EXPECT_EQ(m[0].m0[0], 0);
    EXPECT_NEAR(m[0].m0[1], 0.5, 1e-12);
    EXPECT_NEAR(m[0].m1[2], 1. / 3, 1e-12);
    EXPECT_EQ(m[0].m2[3], 0);
}

TEST(PrescribedPath, PrescribedPathResolvesSeparatedSitesInEitherAtomOrder)
{
    // Independent unit squares in the yz plane, separated by 2^30 edge lengths.
    // Along z=1/2, u=1/4+s/2 gives M0=1/4 at all four corners.
    constexpr double y = 0x1p30;
    const Faces faces{{0, 1, 2, 3}, {4, 5, 6, 7}};
    for (const auto& owners : {Owners{0, 1}, Owners{1, 0}})
    {
        Sample f{{{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}, {0, y, 0}, {0, y + 1, 0}, {0, y + 1, 1}, {0, y, 1}},
                 {{}, {}}};
        auto g = f;
        for (std::size_t i = 0; i < owners.size(); ++i)
        {
            const double base = owners[i] == 0 ? 0 : y;
            f.points[i] = {0, base + 0.25, 0.5};
            g.points[i] = {0, base + 0.75, 0.5};
        }
        const auto m = prescribed_path(faces, f.frame(), g.frame(), owners);
        ASSERT_EQ(m.size(), 2U);
        for (const auto& atom : m)
        {
            for (const auto weight : atom.m0)
                EXPECT_NEAR(weight, 0.25, 1e-12);
        }

        const auto far = owners[0] == 1 ? 0U : 1U;
        f.points[far] = g.points[far] = f.nodes[4];
        const auto one = prescribed_path(faces, f.frame(), g.frame(), owners);
        EXPECT_EQ(one[far].m0[0], 1);
        EXPECT_EQ(one[1 - far].m0, m[1 - far].m0);

        // A third face reaches that remote vertex halfway through the step.
        for (int i = 4; i < 7; ++i)
        {
            f.nodes.push_back(f.nodes[i] - Vec3::unit_x());
            g.nodes.push_back(g.nodes[i] + Vec3::unit_x());
        }
        f.temperatures.resize(f.nodes.size(), 300);
        g.temperatures.resize(g.nodes.size(), 300);
        auto overlapping = faces;
        overlapping.push_back({8, 9, 10});
        EXPECT_THROW((void)prescribed_path(overlapping, f.frame(), g.frame(), owners), std::invalid_argument);
    }
}

TEST(PrescribedPath, PrescribedPathRejectsCollapseBetweenSamplesEvenOnUnusedFaces)
{
    // Projected area is (1-4s)² + (epsilon*s)². The minimum near 1/4
    // crosses the 1e-10 times squared longest edge threshold between these epsilons.
    const Sample f{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 2}, {1, 0, 2}, {1, 1, 2}}, {{0, 0, 2}}};
    const auto step = [&](const Faces& faces, double epsilon) {
        auto g = f;
        for (int i = 0; i < 4; ++i)
            g.nodes[i] = f.nodes[i] * -3 + Vec3::unit_z().cross(f.nodes[i]) * epsilon;
        return prescribed_path(faces, f.frame(), g.frame(), Owners{0});
    };
    const Faces faces{{4, 5, 6}, {0, 1, 2, 3}};
    EXPECT_THROW(step(faces, 0), std::invalid_argument);
    EXPECT_THROW(step(Faces{{4, 5, 6}, {0, 1, 2}}, 0), std::invalid_argument);
    EXPECT_THROW(step(faces, 1e-4), std::invalid_argument);
    EXPECT_EQ(step(faces, 1.4e-4).size(), 1U);
}

TEST(PrescribedPath, PrescribedPathRejectsConflictingRowsAtEitherEndpointOrAnyGaussSample)
{
    // An independently numbered triangle crosses the occupied one at s only.
    for (double s : {0., 0.5 - std::sqrt(0.15), 0.5, 0.5 + std::sqrt(0.15), 1.})
    {
        const auto sample = [](double z) {
            return Sample{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, z}, {1, 0, z}, {0, 1, z}}, {{0.25, 0.25, 0}}};
        };
        EXPECT_THROW(
            (void)prescribed_path(Faces{{0, 1, 2}, {3, 4, 5}}, sample(-s).frame(), sample(1 - s).frame(), Owners{0}),
            std::invalid_argument);
    }
}

TEST(PrescribedPath, PrescribedPathRejectsVertexDiagonalAndUnrelatedEdgeChanges)
{
    Sample f{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {2, 1, 1}, {1, 1, 1}}, {{1, 1, 0}}};
    for (const auto& other : Faces{{2, 4, 5}, {2, 0, 4}, {0, 1, 4, 2}})
    {
        const Faces faces{{0, 1, 2, 3}, other};
        EXPECT_NO_THROW((void)prescribed_path(faces, f.frame(), f.frame(), Owners{1}));
        EXPECT_THROW((void)prescribed_path(faces, f.frame(), f.frame(), Owners{1}, Owners{0}), std::invalid_argument);
    }
    f.points[0] = {0.5, 0.5, 0};
    EXPECT_THROW((void)prescribed_path(Faces{{0, 1, 2, 3}, {1, 2, 3, 0}}, f.frame(), f.frame(), Owners{1}, Owners{0}),
                 std::invalid_argument);
}

TEST(PrescribedPath, PrescribedPathRejectsInvalidAssignmentsAndOffSurfacePoints)
{
    Sample f{{{0, 0, 0}, {3, 0, 0}, {2, 2, 1}, {0, 2, 0}, {4, 1, 2}}, {{11. / 8, 0.5, 0.125}}};
    const Faces faces{{0, 1, 2, 3}, {2, 1, 4}};
    for (const auto& bad : std::vector<Faces>{{}, {{0, 1}}, {{0, -1, 2}}, {{0, 1, 2, 2}}, {{0, 1, 2, 5}}})
        EXPECT_THROW((void)prescribed_path(bad, f.frame(), f.frame(), Owners{0}), std::invalid_argument);
    for (const auto& bad : std::vector<Owners>{{}, {1}, {2}, {0, 0}})
        EXPECT_THROW((void)prescribed_path(faces, f.frame(), f.frame(), bad), std::invalid_argument);
    for (const auto& bad : std::vector<Owners>{{2}, {0, 0}})
        EXPECT_THROW((void)prescribed_path(faces, f.frame(), f.frame(), Owners{0}, bad), std::invalid_argument);
    f.points[0].z() = 0;
    EXPECT_THROW((void)prescribed_path(faces, f.frame(), f.frame(), Owners{0}), std::invalid_argument);
    // The triangle lies inside the quad's node set but its centroid is off the warped Q1 patch.
    f.points[0] = {5. / 3, 2. / 3, 1. / 3};
    EXPECT_THROW((void)prescribed_path(Faces{{0, 1, 2, 3}, {0, 1, 2}}, f.frame(), f.frame(), Owners{0}),
                 std::invalid_argument);
}

TEST(PrescribedPath, PrescribedPathChecksAllFieldsOfBothFrames)
{
    const Sample f{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0.25, 0.25, 0}}};
    const auto reject = [&](const Sample& bad) {
        EXPECT_THROW((void)prescribed_path(Faces{{0, 1, 2}}, f.frame(), bad.frame(), Owners{0}), std::invalid_argument);
        EXPECT_THROW((void)prescribed_path(Faces{{0, 1, 2}}, bad.frame(), f.frame(), Owners{0}), std::invalid_argument);
    };
    for (auto column : {&Sample::nodes, &Sample::points, &Sample::forces})
    {
        auto g = f;
        (g.*column).front().z() = std::numeric_limits<double>::quiet_NaN();
        reject(g);
        (g.*column).clear();
        reject(g);
    }
    for (auto column : {&Sample::rates, &Sample::temperatures})
    {
        auto g = f;
        (g.*column).front() = std::numeric_limits<double>::infinity();
        reject(g);
        (g.*column).clear();
        reject(g);
    }
}

} // namespace
