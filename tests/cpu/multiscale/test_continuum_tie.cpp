/// @file tests/cpu/multiscale/test_continuum_tie.cpp
/// @brief Unit tests of `cpu::ContinuumTie`, `cpu::add_ties` and `cpu::add_surface_ties`
///        (cpu/multiscale/continuum_tie.h): forces against the gradient of the
///        energy, balance, and refused input.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "solid_helpers.h"

using namespace ATV;
using namespace solid_test;
using cpu::ContinuumTie;

namespace
{

constexpr double kSpring = 3;

const std::array kPatch{Vec3{}, Vec3(3, 0, 0), Vec3(2, 2, 1), Vec3(0, 2, 0), Vec3(4, 1, 2)};
const std::vector<std::vector<int>> kFaces{{0, 1, 2, 3}, {2, 1, 4}};

cpu::Frame nodes_only(std::span<const Vec3> points, int atoms = 0)
{
    cpu::Frame frame(atoms);
    frame.blocks.emplace("nodes", cpu::Block(static_cast<int>(points.size())));
    for (int d = 0; d < 3; ++d)
    {
        const auto axis = cpu::fem::kNodePosition[d];
        frame.block("nodes").insert(axis.key, {.dtype = ColDType::Acc});
        const auto x = frame.span(axis);
        for (std::size_t i = 0; i < points.size(); ++i)
            x[static_cast<int>(i)] = points[i][d];
    }
    return frame;
}

cpu::Frame two_elements(std::span<const Vec3> points, std::span<const int> nodes)
{
    auto frame = nodes_only(points);
    frame.blocks.emplace("elements", cpu::Block(2));
    frame.block("elements")
        .insert(cpu::fem::kElementNodes.key, {.dtype = ColDType::Int, .cols = static_cast<int>(nodes.size() / 2)});
    std::ranges::copy(nodes, frame.span(cpu::fem::kElementNodes).data());
    return frame;
}

const std::array kOverlap{Vec3{}, Vec3(1, 0, 0), Vec3(-1.5, 1, 0), Vec3(0, 1, 0), Vec3(1.5, 1, 0)};
const std::vector<std::vector<int>> kTriangles{{0, 1, 2}, {0, 1, 3}, {0, 1, 4}};

void add_triangle_ties(cpu::Frame& frame, std::span<const std::vector<int>> faces, std::span<const TagInt> tags,
                       std::span<const Vec3> points)
{
    frame.blocks.emplace("elements", cpu::Block(static_cast<int>(faces.size())));
    frame.block("elements").insert(cpu::fem::kElementNodes.key, {.dtype = ColDType::Int, .cols = 3});
    auto* next = frame.span(cpu::fem::kElementNodes).data();
    for (const auto& face : faces)
        next = std::ranges::copy(face, next).out;
    cpu::add_ties(frame, cpu::fem::LinearTriangle{}, tags, points);
}

void expect_conflicting_traces(auto add)
{
    // With apex (x,1), the weight at node 1 is 1/2 - x*y. At y = 2^-41 each
    // extreme differs from the middle by < 1e-12, but the extremes differ by 3*y.
    // With centered apices only the shortest triangle's apex exceeds the
    // tolerance (4*y versus zero on the other two). Base weights differ by at most 7*y/4.
    const std::array centered{Vec3{}, Vec3(1, 0, 0), Vec3(0.5, 0.25, 0), Vec3(0.5, 1, 0), Vec3(0.5, 2, 0)};
    const std::array sites{Vec3(0.5, 0, 0), Vec3(0.5, 0x1p-41, 0)};
    for (const auto& patch : {kOverlap, centered})
    {
        std::array order{2, 3, 4};
        do
        {
            // Renumber the apices as surface ties sort faces by node number.
            const std::array nodes{patch[0], patch[1], patch[order[0]], patch[order[1]], patch[order[2]]};
            auto faces = kTriangles;
            for (bool reverse : {false, true})
            {
                if (reverse)
                    std::ranges::reverse(faces);
                SCOPED_TRACE(::testing::Message() << "node 2 x=" << nodes[2].x() << " order="
                                                  << ::testing::PrintToString(order) << " reverse=" << reverse);
                auto frame = nodes_only(nodes);
                EXPECT_THROW(add(frame, faces, std::array<TagInt, 2>{1, 2}, sites), std::invalid_argument);
                EXPECT_FALSE(frame.blocks.contains("ties"));
            }
        } while (std::ranges::next_permutation(order).found);
    }
}

void expect_compatible_traces(auto add)
{
    // On the edge and at half the offset the spread is at most 3*2^-42 < 1e-12.
    auto frame = nodes_only(kOverlap);
    constexpr double y = 0x1p-42;
    add(frame, kTriangles, std::array<TagInt, 2>{1, 2}, std::array{Vec3(0.5, 0, 0), Vec3(0.5, y, 0)});
    const auto weights = frame.span(cpu::kTieWeights);
    ASSERT_EQ(weights.cols(), 3);
    EXPECT_NEAR(weights(0, 0), 0.5, 1e-14);
    EXPECT_NEAR(weights(0, 1), 0.5, 1e-14);
    EXPECT_EQ(frame.span(cpu::kTieNodes)(1, 2), 2);
    EXPECT_NEAR(weights(1, 0), 0.5 - 2.5 * y, 1e-14);
    EXPECT_NEAR(weights(1, 1), 0.5 + 1.5 * y, 1e-14);
    EXPECT_NEAR(weights(1, 2), y, 1e-14);
}

double energy(ContinuumTie& tie, cpu::Context& context, cpu::Frame& frame)
{
    launch(tie, context, frame, Phase::force);
    return tie.last_energy();
}

/// -dU/dq by a central difference; exact but for rounding, U is quadratic.
template <typename Real>
double slope(ContinuumTie& tie, cpu::Context& context, cpu::Frame& frame, Real& q)
{
    constexpr double h = 1e-4;
    const Real start = q;
    q = start + h;
    const double up = energy(tie, context, frame);
    q = start - h;
    const double down = energy(tie, context, frame);
    q = start;
    return -(up - down) / (2 * h);
}

const ColKey<StorageReal> kPosition[3] = {kAtom_x, kAtom_y, kAtom_z};
const ColKey<AccReal> kForce[3] = {kAtom_fx, kAtom_fy, kAtom_fz};

} // namespace

TEST(ContinuumTie, ConstructorRejectsNonPositiveStiffness) { EXPECT_THROW(ContinuumTie(0), std::invalid_argument); }

TEST(ContinuumTie, LaunchTiesEachAtomToItsOwnPoint)
{
    // The rows run against the tags, and every atom starts at its point.
    auto frame = cube_with_atoms();
    for (const auto& unknown : cpu::fem::Elasticity::kUnknowns)
    {
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            frame.span(unknown.value)[n] = 0;
    }
    frame.span(kAtom_x)[0] -= 0.03;
    frame.span(kAtom_y)[1] += 0.05;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0, 1e-28);
}

TEST(ContinuumTie, LaunchForcesAreMinusEnergyGradient)
{
    auto frame = cube_with_atoms();
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    launch(tie, context, frame, Phase::force);
    cpu::Frame at_start = frame;
    for (int d = 0; d < 3; ++d)
    {
        for (int i = 0; i < 2; ++i)
            EXPECT_NEAR(at_start.span(kForce[d])[i], slope(tie, context, frame, frame.span(kPosition[d])[i]), 1e-9);
        const auto u = frame.span(cpu::fem::Elasticity::kUnknowns[d].value);
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            EXPECT_NEAR(at_start.span(cpu::kNodeTieForce[d])[n], slope(tie, context, frame, u[n]), 1e-9);
    }
}

TEST(ContinuumTie, LaunchStressIsMinusTheStrainDerivative)
{
    // The box, the atoms and the nodes are strained together.
    const auto start = cube_with_atoms();
    ContinuumTie tie(kSpring);
    cpu::Context context;
    auto frame = start;
    tie.build({context, frame});
    launch(tie, context, frame, Phase::force);
    const auto stress = frame.meta.get(kStress);
    const auto strained = [&](int k, double size) {
        auto moved = start;
        const Mat3 map = strain(k, size);
        moved.box.set_cell(map * start.box.cell());
        for (int i = 0; i < 2; ++i)
        {
            const Vec3 at = map * Vec3(start.span(kAtom_x)[i], start.span(kAtom_y)[i], start.span(kAtom_z)[i]);
            for (int d = 0; d < 3; ++d)
                moved.span(kPosition[d])[i] = at[d];
        }
        for (int n = 0; n < start.block("nodes").rows(); ++n)
        {
            Vec3 at;
            for (int d = 0; d < 3; ++d)
            {
                at[d] =
                    start.span(cpu::fem::kNodePosition[d])[n] + start.span(cpu::fem::Elasticity::kUnknowns[d].value)[n];
            }
            at = map * at;
            for (int d = 0; d < 3; ++d)
            {
                moved.span(cpu::fem::Elasticity::kUnknowns[d].value)[n] =
                    at[d] - start.span(cpu::fem::kNodePosition[d])[n];
            }
        }
        return energy(tie, context, moved);
    };
    constexpr double h = 1e-4;
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(stress[k], -(strained(k, h) - strained(k, -h)) / (2 * h), 1e-9) << k;
}

TEST(ContinuumTie, LaunchBalancesForceAndTorque)
{
    auto frame = cube_with_atoms();
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    launch(tie, context, frame, Phase::force);
    launch(tie, context, frame, Phase::force); // forces do not pile up
    Vec3 on_nodes;
    Vec3 on_atoms;
    Vec3 torque;
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
    {
        Vec3 at;
        Vec3 f;
        for (int d = 0; d < 3; ++d)
        {
            at[d] = frame.span(cpu::fem::kNodePosition[d])[n] + frame.span(cpu::fem::Elasticity::kUnknowns[d].value)[n];
            f[d] = frame.span(cpu::kNodeTieForce[d])[n];
        }
        on_nodes = on_nodes + f;
        torque = torque + at.cross(f);
    }
    for (int i = 0; i < 2; ++i)
    {
        // The driver zeroes the forces on the atoms between evaluations.
        Vec3 at;
        Vec3 f;
        for (int d = 0; d < 3; ++d)
        {
            at[d] = frame.span(kPosition[d])[i];
            f[d] = frame.span(kForce[d])[i] / 2;
        }
        on_atoms = on_atoms + f;
        torque = torque + at.cross(f);
    }
    EXPECT_GT(on_atoms.norm(), 0.1);
    EXPECT_LT((on_nodes + on_atoms).norm(), 1e-13);
    EXPECT_LT(torque.norm(), 1e-13);
}

TEST(ContinuumTie, LaunchUsesWeightsThatNoElementGave)
{
    // Two thirds of node 1 (x = 2) and a third of node 0 (x = 0), padded with
    // a node of weight zero. No elements are needed.
    auto frame = bar_with_atom();
    frame.blocks.erase("elements");
    auto& ties = frame.block("ties");
    ties.erase("nodes");
    ties.erase("weights");
    ties.insert("nodes", {.dtype = ColDType::Int, .cols = 3});
    ties.insert("weights", {.dtype = ColDType::Acc, .cols = 3});
    frame.span(cpu::kTieNodes)(0, 0) = 1;
    frame.span(cpu::kTieWeights)(0, 0) = 2.0 / 3;
    frame.span(cpu::kTieWeights)(0, 1) = 1.0 / 3;
    frame.span(kAtom_x)[0] = 1;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0.5 * 3 / 9.0, 1e-15);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 1, 1e-15);
    EXPECT_NEAR(frame.span(cpu::kNodeTieForce[0])[0], -1.0 / 3, 1e-15);
    EXPECT_NEAR(frame.span(cpu::kNodeTieForce[0])[1], -2.0 / 3, 1e-15);
}

TEST(ContinuumTie, LaunchTakesMissingDisplacementsAsZero)
{
    auto frame = bar_with_atom(); // the nodes have `ux` alone
    frame.span(kAtom_x)[0] = 0.1;
    frame.span(kAtom_y)[0] = 0.2;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0.5 * 3 * (0.01 + 0.04), 1e-15);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], -0.6, 1e-15);
    EXPECT_NEAR(frame.span(cpu::kNodeTieForce[0])[0], 0.3, 1e-15);
    EXPECT_EQ(frame.span(cpu::kNodeTieForce[1])[0], 0);
}

TEST(ContinuumTie, LaunchSeesTheNearestImageOfAnAtom)
{
    auto frame = bar_with_atom();
    frame.span(kAtom_x)[0] = 50 - 0.1;
    ContinuumTie tie(kSpring);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 0.5 * 3 * 0.01, 1e-13);
}

TEST(ContinuumTie, BuildRejectsUnusableTies)
{
    ContinuumTie tie(kSpring);
    auto frame = bar_with_atom();
    frame.span(cpu::kTieAtom)[0] = 7;
    expect_rejects<std::invalid_argument>("names atom 7", tie, frame);
    frame = bar_with_atom();
    frame.span(cpu::kTieNodes)(0, 1) = 2;
    expect_rejects<std::invalid_argument>("names node 2", tie, frame);
    frame = bar_with_atom();
    frame.span(cpu::kTieWeights)(0, 1) = 0.1;
    expect_rejects<std::invalid_argument>("instead of 1", tie, frame);
    frame.span(cpu::kTieWeights)(0, 1) = std::nan("");
    expect_rejects<std::invalid_argument>("instead of 1", tie, frame);
    frame.block("ties").set_rows(0);
    expect_rejects<std::invalid_argument>("is empty", tie, frame);
}

TEST(AddTies, WeighsOnlyTheElementAroundThePoint)
{
    // Any element reproduces the point, by extrapolation; only the one around
    // it does so with weights between zero and one.
    const cpu::fem::LinearTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 2);
    const std::array points{Vec3(0.9, 0.8, 0.7), Vec3(0.1, 0.6, 1)};
    const std::array<TagInt, 2> atoms{0, 1};
    cpu::add_ties(frame, element, atoms, points);
    for (int t = 0; t < 2; ++t)
    {
        Vec3 at;
        for (int a = 0; a < 4; ++a)
        {
            const double w = frame.span(cpu::kTieWeights)(t, a);
            EXPECT_GE(w, -1e-9);
            EXPECT_LE(w, 1 + 1e-9);
            for (int d = 0; d < 3; ++d)
                at[d] += w * frame.span(cpu::fem::kNodePosition[d])[frame.span(cpu::kTieNodes)(t, a)];
        }
        EXPECT_LT((at - points[t]).norm(), 1e-14);
    }
}

TEST(AddTies, RejectsUnusableInput)
{
    const cpu::fem::LinearSegment element;
    const std::array<TagInt, 1> atom{0};
    auto frame = bar_with_atom();
    EXPECT_THROW(cpu::add_ties(frame, element, atom, std::array{Vec3{}}),
                 std::invalid_argument); // has ties already
    frame.blocks.erase("ties");
    EXPECT_THROW(cpu::add_ties(frame, element, atom, {}), std::invalid_argument);
    EXPECT_THROW(cpu::add_ties(frame, element, atom, std::array{Vec3(-0.5, 0, 0)}), std::invalid_argument);
    // A refused call leaves no ties behind.
    EXPECT_NO_THROW(cpu::add_ties(frame, element, atom, std::array{Vec3{}}));
}

TEST(AddTies, AcceptsTheSameTraceAcrossAQuadraticFace)
{
    // Along the cube diagonal the three nonzero quadratic basis functions
    // at 1/4 are (1-t)(1-2t), 4t(1-t) and t(2t-1) on all six tetrahedra.
    const cpu::fem::QuadraticTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
    // The second point is inside a triangular face shared by two cells.
    cpu::add_ties(frame, element, std::array<TagInt, 2>{7, 9},
                  std::array{Vec3(0.25, 0.25, 0.25), Vec3(0.75, 0.25, 0.25)});
    std::array<double, 27> load{};
    for (int a = 0; a < 10; ++a)
        load[frame.span(cpu::kTieNodes)(0, a)] += frame.span(cpu::kTieWeights)(0, a);
    EXPECT_NEAR(load[0], 0.375, 1e-14);
    EXPECT_NEAR(load[13], 0.75, 1e-14);
    EXPECT_NEAR(load[26], -0.125, 1e-14);
}

TEST(AddTies, RejectsCoincidentPointsWithDifferentLoadPaths)
{
    const cpu::fem::LinearTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
    // The first two tetrahedra share the diagonal 0--7. Duplicate the
    // origin at node 1 and redirect only the second tetrahedron to it.
    const auto cells = frame.span(cpu::fem::kElementNodes);
    frame.span(cpu::fem::kNodePosition[2])[1] = 0;
    cells(1, 0) = 1;
    const std::array<TagInt, 2> tags{2, 7};
    const std::array points{Vec3(1, 1, 1), Vec3(0.25, 0.25, 0.25)};
    EXPECT_THROW(cpu::add_ties(frame, element, tags, points), std::invalid_argument);
    EXPECT_FALSE(frame.blocks.contains("ties"));
    cells(1, 0) = 0;
    frame.span(cpu::fem::kNodePosition[2])[1] = 1;
    EXPECT_NO_THROW(cpu::add_ties(frame, element, tags, points));
}

TEST(AddTies, LeavesNoTiesAfterAMeshError)
{
    const cpu::fem::LinearTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
    frame.span(cpu::fem::kElementNodes)(5, 0) = -1;
    EXPECT_THROW(cpu::add_ties(frame, element, std::array<TagInt, 1>{0}, std::array{Vec3{}}), std::invalid_argument);
    EXPECT_FALSE(frame.blocks.contains("ties"));
}

TEST(AddTies, PrefersTheContainingSegmentOnAGradedMesh)
{
    // Both points are inside the short segment. Extrapolation
    // from the long segment also passes the locator's edge tolerance.
    const std::array points{Vec3(-1, 0, 0), Vec3{}, Vec3(0.001, 0, 0)};
    for (const auto& cells : {std::array{0, 1, 1, 2}, std::array{1, 2, 0, 1}})
    {
        auto frame = two_elements(points, cells);
        cpu::add_ties(frame, cpu::fem::LinearSegment{}, std::array<TagInt, 2>{0, 1},
                      std::array{Vec3(5e-10, 0, 0), Vec3(5e-14, 0, 0)});
        EXPECT_EQ(frame.span(cpu::kTieNodes)(0, 1), 2);
        EXPECT_NEAR(frame.span(cpu::kTieWeights)(0, 1), 5e-7, 1e-14);
        EXPECT_NEAR(frame.span(cpu::kTieWeights)(1, 1), 5e-11, 1e-14);
    }
}

TEST(AddTies, PrefersTheFaceAtThePointToANearbyParallelFace)
{
    constexpr double dz = 5e-10;
    for (double side : {1., 10000., 1000000.})
    {
        const std::array points{Vec3(0, 0, dz), Vec3(side, 0, dz), Vec3(0, side, dz),
                                Vec3{},         Vec3(side, 0, 0),  Vec3(0, side, 0)};
        auto frame = two_elements(points, std::array{0, 1, 2, 3, 4, 5});
        cpu::add_ties(frame, cpu::fem::LinearTriangle{}, std::array<TagInt, 1>{0},
                      std::array{Vec3(side / 4, side / 4, 0)});
        EXPECT_EQ(frame.span(cpu::kTieNodes)(0, 0), 3);
        EXPECT_NEAR(frame.span(cpu::kTieWeights)(0, 0), 0.5, 1e-14);
    }
}

TEST(AddTies, RejectsASmallButResolvedLoadOnDifferentNodes)
{
    const std::array points{Vec3{}, Vec3(1, 0, 0), Vec3(1, 0, 0)};
    auto frame = two_elements(points, std::array{0, 1, 0, 2});
    EXPECT_THROW(
        cpu::add_ties(frame, cpu::fem::LinearSegment{}, std::array<TagInt, 1>{0}, std::array{Vec3(5e-9, 0, 0)}),
        std::invalid_argument);
}

TEST(AddTies, KeepsAnUnambiguousHitWithinTheMeshTolerance)
{
    auto frame = two_elements(std::array{Vec3{}, Vec3(1, 0, 0), Vec3(2, 0, 0)}, std::array{0, 1, 1, 2});
    cpu::add_ties(frame, cpu::fem::LinearSegment{}, std::array<TagInt, 1>{0}, std::array{Vec3(-5e-10, 0, 0)});
    EXPECT_NEAR(frame.span(cpu::kTieWeights)(0, 1), -5e-10, 1e-14);
}

TEST(AddTies, AcceptsAPointJustOffACornerThatElementsShare)
{
    // All six tetrahedra meet at (1,1,1) and each extrapolates to the point in its own way.
    const cpu::fem::LinearTetrahedron element;
    for (double off : {1e-12, 1e-11, 1e-10, 5e-10})
    {
        auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
        cpu::add_ties(frame, element, std::array<TagInt, 1>{7}, std::array{Vec3(1, 1, 1 + off)});
        double corner = 0;
        for (int a = 0; a < 4; ++a)
            corner += frame.span(cpu::kTieNodes)(0, a) == 7 ? frame.span(cpu::kTieWeights)(0, a) : 0;
        EXPECT_NEAR(corner, 1, 2 * off);
    }
}

TEST(AddTies, RejectsCoincidentThinFacesWithReversedOrder)
{
    // The point lies exactly 3/4 of the way along the first edge. The
    // two traces send that load to distinct nodes at the same position.
    const Vec3 b(0.6875, 0.7734375, 0.1953125);
    const Vec3 c(0.6875, 0.77734375, 0.1953125);
    auto frame = two_elements(std::array{Vec3{}, b, c, Vec3{}, b, c}, std::array{0, 1, 2, 3, 5, 4});
    EXPECT_THROW(cpu::add_ties(frame, cpu::fem::LinearTriangle{}, std::array<TagInt, 1>{0}, std::array{b * 0.75}),
                 std::invalid_argument);
}

TEST(AddTies, RejectsConflictingTracesInAnyOrder) { expect_conflicting_traces(add_triangle_ties); }

TEST(AddTies, AcceptsTracesWithinToleranceNearASharedEdge) { expect_compatible_traces(add_triangle_ties); }

TEST(AddTies, PrefersAnExactHitOverExtrapolations)
{
    // Two extrapolations assign -y to distinct apices. Both triangles below
    // the base assign +y to node 4 on their shared edge, irrespective of order.
    constexpr double y = 0x1p-32;
    const std::array nodes{Vec3{}, Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(1, 1, 0), Vec3(0.5, -1, 0), Vec3(0.5, 0, 0)};
    const std::array sites{Vec3(0.5, -y, 0)};
    const std::array<TagInt, 1> tag{1};
    std::vector<std::vector<int>> faces{{0, 1, 2}, {0, 1, 3}, {0, 5, 4}, {5, 1, 4}};
    auto outside = nodes_only(nodes);
    EXPECT_NO_THROW(add_triangle_ties(outside, std::span(faces).first(2), tag, sites));
    for (int i = 0; i < 4; ++i)
    {
        auto frame = nodes_only(nodes);
        add_triangle_ties(frame, faces, tag, sites);
        EXPECT_EQ(frame.span(cpu::kTieNodes)(0, 2), 4);
        EXPECT_NEAR(frame.span(cpu::kTieWeights)(0, 2), y, 1e-14);
        std::ranges::rotate(faces, faces.begin() + 1);
    }
}

TEST(ContinuumTie, AddSurfaceTiesRejectsConflictingTracesInAnyOrder)
{
    expect_conflicting_traces(cpu::add_surface_ties);
}

TEST(ContinuumTie, AddSurfaceTiesAcceptsTracesWithinToleranceNearASharedEdge)
{
    expect_compatible_traces(cpu::add_surface_ties);
}

TEST(ContinuumTie, AddSurfaceTiesMatchesMixedShapeFunctionsInEitherOrientation)
{
    // X(u,v) = (3u-uv, 2v, uv). Sample (1/4,3/4), the common edge at v=1/4,
    // the shared vertex and a triangle point with barycentric weights 1:1:2.
    const std::array<TagInt, 4> tags{53, 2, 7, 10};
    const std::array sites{Vec3(0.5625, 1.5, 0.1875), Vec3(2.75, 0.5, 0.25), kPatch[2], Vec3(3.25, 1, 1.25)};
    const int nodes[4][4]{{0, 1, 2, 3}, {1, 2, 0, 0}, {2, 0, 0, 0}, {1, 2, 4, 0}};
    const int numerator[4][4]{{3, 1, 3, 9}, {12, 4, 0, 0}, {16, 0, 0, 0}, {4, 4, 8, 0}};
    auto frame = nodes_only(kPatch);
    auto reversed = frame;
    cpu::add_surface_ties(frame, kFaces, tags, sites);
    const std::vector<std::vector<int>> opposite{{4, 1, 2}, {2, 1, 0, 3}};
    cpu::add_surface_ties(reversed, opposite, tags, sites);
    ASSERT_EQ(frame.span(cpu::kTieNodes).cols(), 4);
    ASSERT_EQ(reversed.span(cpu::kTieNodes).cols(), 4);
    for (int t = 0; t < 4; ++t)
    {
        EXPECT_EQ(frame.span(cpu::kTieAtom)[t], tags[t]);
        for (int a = 0; a < 4; ++a)
        {
            EXPECT_EQ(frame.span(cpu::kTieNodes)(t, a), nodes[t][a]);
            EXPECT_EQ(reversed.span(cpu::kTieNodes)(t, a), nodes[t][a]);
            const double w = frame.span(cpu::kTieWeights)(t, a);
            EXPECT_NEAR(w, numerator[t][a] / 16., 1e-14);
            EXPECT_EQ(reversed.span(cpu::kTieWeights)(t, a), w);
        }
    }
}

TEST(ContinuumTie, LaunchReturnsTheTransposeOfTheMixedSurfaceTrace)
{
    auto frame = nodes_only(kPatch, 2);
    frame.box = cpu::Box::cubic(50);
    const std::array sites{Vec3(0.5625, 1.5, 0.1875), Vec3(3.25, 1, 1.25)};
    const std::array<TagInt, 2> tags{53, 7};
    frame.span(kAtom_tag)[0] = 7;
    frame.span(kAtom_tag)[1] = 53;
    cpu::add_surface_ties(frame, kFaces, tags, sites);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    for (int d = 0; d < 3; ++d)
    {
        frame.block("nodes").insert(cpu::fem::Elasticity::kUnknowns[d].value.key, {.dtype = ColDType::Acc});
        frame.block("nodes").insert(cpu::kNodeTieForce[d].key, {.dtype = ColDType::Acc});
    }
    // Displace node 3 in x and node 4 in y. Their contributions to the
    // two sites are 9/32 and 1/4. Spring loads on the solid are k times gap.
    frame.span(cpu::fem::Elasticity::kUnknowns[0].value)[3] = 0.5;
    frame.span(cpu::fem::Elasticity::kUnknowns[1].value)[4] = 0.5;
    const std::array loads{Vec3(1, -1, 2), Vec3(-2, 1, 1)};
    const std::array moved{sites[0] + Vec3(9. / 32, 0, 0), sites[1] + Vec3(0, 0.25, 0)};
    for (int t = 0; t < 2; ++t)
    {
        for (int d = 0; d < 3; ++d)
            frame.span(kPosition[d])[1 - t] = moved[t][d] + loads[t][d] / 2;
    }
    ContinuumTie tie(2);
    cpu::Context context;
    tie.build({context, frame});
    EXPECT_NEAR(energy(tie, context, frame), 3., 1e-13);
    // H^T times the two loads, with H rows (3,1,3,9,0)/16 and (0,4,4,0,8)/16.
    const std::array scaled{Vec3(3, -3, 6), Vec3(-7, 3, 6), Vec3(-5, 1, 10), Vec3(9, -9, 18), Vec3(-16, 8, 8)};
    for (int d = 0; d < 3; ++d)
    {
        for (int t = 0; t < 2; ++t)
            EXPECT_NEAR(frame.span(kForce[d])[1 - t], -loads[t][d], 1e-13);
        for (int n = 0; n < 5; ++n)
            EXPECT_NEAR(frame.span(cpu::kNodeTieForce[d])[n], scaled[n][d] / 16, 1e-13);
    }
}

TEST(ContinuumTie, AddSurfaceTiesResolvesSmallAndTranslatedFaces)
{
    for (const double scale : {1e-8, 1., 1e4})
    {
        const Vec3 origin = scale == 1. ? Vec3(1e8, -1e8, 1e8) : Vec3{};
        auto patch = kPatch;
        for (auto& node : patch)
            node = origin + node * scale;
        auto frame = nodes_only(patch);
        const std::array sites{origin + Vec3(0.5625, 1.5, 0.1875) * scale, origin + Vec3(0.625, 1, 0.125) * scale};
        cpu::add_surface_ties(frame, kFaces, std::array<TagInt, 2>{0, 1}, sites);
        ASSERT_EQ(frame.span(cpu::kTieWeights).cols(), 4);
        EXPECT_NEAR(frame.span(cpu::kTieWeights)(0, 3), 9. / 16, 1e-14);
        EXPECT_NEAR(frame.span(cpu::kTieWeights)(1, 3), 3. / 8, 1e-14);
    }
}

TEST(ContinuumTie, AddSurfaceTiesFindsRoundedPointsFarFromTheOrigin)
{
    // The points are computed in double precision, so they lie off the tilted faces
    // by the spacing of the coordinates. Those with i = 0 are on the shared edge.
    for (const double origin : {1e4, 1e5, 1e6})
    {
        const std::array corners{Vec3(origin + 0.1, origin, origin + 0.3), Vec3(origin + 1.7, origin + 2.3, origin),
                                 Vec3(origin - 1.1, origin + 1.9, origin + 0.7),
                                 Vec3(origin + 2.9, origin + 0.7, origin + 1.3)};
        const std::vector<std::vector<int>> faces{{0, 1, 2}, {0, 1, 3}};
        for (int i = 0; i < 7; ++i)
        {
            for (int j = 0; i + j <= 7; ++j)
            {
                const Vec3 site = corners[2] * (i / 7.) + corners[1] * (j / 7.) + corners[0] * ((7 - i - j) / 7.);
                auto frame = nodes_only(corners);
                cpu::add_surface_ties(frame, faces, std::array<TagInt, 1>{0}, std::array{site});
                std::array<double, 4> weight{};
                for (int a = 0; a < frame.span(cpu::kTieNodes).cols(); ++a)
                    weight[frame.span(cpu::kTieNodes)(0, a)] += frame.span(cpu::kTieWeights)(0, a);
                EXPECT_NEAR(weight[1], j / 7., 1e-14 * origin);
                EXPECT_NEAR(weight[2], i / 7., 1e-14 * origin);
            }
        }
    }
}

TEST(ContinuumTie, AddSurfaceTiesPreservesAnEdgeLoadOnAThinTriangle)
{
    // This dyadic point lies exactly on 0--1, three quarters of the way to 1.
    const Vec3 b(0.6875, 0.7734375, 0.1953125);
    auto frame = nodes_only(std::array{Vec3{}, b, b + Vec3(0, 1e-9, 0)});
    const std::vector<std::vector<int>> triangle{{0, 1, 2}};
    cpu::add_surface_ties(frame, triangle, std::array<TagInt, 1>{0}, std::array{b * 0.75});
    ASSERT_EQ(frame.span(cpu::kTieNodes).cols(), 2);
    EXPECT_EQ(frame.span(cpu::kTieNodes)(0, 1), 1);
    EXPECT_NEAR(frame.span(cpu::kTieWeights)(0, 1), 0.75, 1e-14);
}

TEST(ContinuumTie, AddSurfaceTiesKeepsAnExactMidpointWhenEdgeDifferencesRound)
{
    // The sum of the first two vertices is exact, but their difference
    // and the offsets from the third vertex lose low bits in double.
    const std::array corners{Vec3(-8684553821911321., -8128995871644784., 0) * 0x1p-54,
                             Vec3(4647739650782406., 4552296647550357., 0) * 0x1p-54,
                             Vec3(4648652703843788., 4551336722420323., 0) * 0x1p-54};
    const Vec3 center = (corners[0] + corners[1]) * .5;
    const std::vector<std::vector<int>> triangle{{0, 1, 2}};
    const std::array<TagInt, 1> tag{0};
    std::array order{0, 1, 2};
    do
    {
        auto frame = nodes_only(std::array{corners[order[0]], corners[order[1]], corners[order[2]]});
        const std::array exterior{center + Vec3(0, 1e-10, 0)};
        EXPECT_THROW(cpu::add_surface_ties(frame, triangle, tag, exterior), std::invalid_argument);
        ASSERT_FALSE(frame.blocks.contains("ties"));
        ASSERT_NO_THROW(cpu::add_surface_ties(frame, triangle, tag, std::array{center}));
        ASSERT_EQ(frame.span(cpu::kTieNodes).cols(), 2);
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_NE(order[frame.span(cpu::kTieNodes)(0, i)], 2);
            EXPECT_NEAR(frame.span(cpu::kTieWeights)(0, i), .5, 1e-14);
        }
    } while (std::ranges::next_permutation(order).found);
}

TEST(ContinuumTie, AddSurfaceTiesRejectsResolvedOffsetsOnLargeFaces)
{
    // In-plane roundoff scales with the side length. A 2e-12 normal gap is
    // resolved, as is an exterior point 5e-13 of a side beyond the edge.
    const std::array square{Vec3{}, Vec3(1e8, 0, 0), Vec3(1e8, 1e8, 0), Vec3(0, 1e8, 0)};
    auto frame = nodes_only(square);
    const std::array<TagInt, 1> tag{3};
    for (const auto& ids : std::vector<std::vector<int>>{{0, 1, 2, 3}, {2, 1, 0, 3}})
    {
        const std::array face{ids};
        for (const auto& site : {Vec3(5e7, 5e7, 2e-12), Vec3(-5e-5, 5e7, 0)})
            EXPECT_THROW(cpu::add_surface_ties(frame, face, tag, std::array{site}), std::invalid_argument);
        EXPECT_FALSE(frame.blocks.contains("ties"));
    }
}

TEST(ContinuumTie, AddSurfaceTiesKeepsSmallWeightsNeededForReconstruction)
{
    // At v=1/2 each right-hand weight is only 24 eps, but together they
    // carry a displacement greater than the coordinate tolerance.
    auto frame = nodes_only(std::array{Vec3{}, Vec3(128, 0, 0), Vec3(128, 128, 0), Vec3(0, 128, 0)});
    const std::vector<std::vector<int>> face{{0, 1, 2, 3}};
    const double x = 3 * 0x1p-41;
    cpu::add_surface_ties(frame, face, std::array<TagInt, 1>{2}, std::array{Vec3(x, 64, 0)});
    const auto w = frame.span(cpu::kTieWeights);
    ASSERT_EQ(w.cols(), 4);
    EXPECT_DOUBLE_EQ(128 * (w(0, 1) + w(0, 2)), x);
}

TEST(ContinuumTie, AddSurfaceTiesResolvesARegularHeightGraphWithAFoldedTangentProjection)
{
    // X(u,v) = (u,v,4uv-u-v) has a unit Jacobian in xy. Its projection
    // onto the tangent plane at the center reverses near (0,0).
    auto frame = nodes_only(std::array{Vec3{}, Vec3(1, 0, -1), Vec3(1, 1, 2), Vec3(0, 1, -1)});
    const std::vector<std::vector<int>> face{{0, 1, 2, 3}};
    const std::array sites{Vec3(0.125, 0.125, -0.1875), Vec3(0.5, 0.5, 0)};
    cpu::add_surface_ties(frame, face, std::array<TagInt, 2>{0, 1}, sites);
    const auto w = frame.span(cpu::kTieWeights);
    ASSERT_EQ(w.cols(), 4);
    const std::array numerator{49, 7, 1, 7};
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(w(0, i), numerator[i] / 64., 1e-14);
        EXPECT_NEAR(w(1, i), 0.25, 1e-14);
    }
}

TEST(ContinuumTie, AddSurfaceTiesPreservesTheExactEdgeOfASkewQuadrilateral)
{
    const std::vector<std::vector<int>> face{{0, 1, 2, 3}};
    for (const double c : {0.5 + 0x1p-20, 0.5 + 0x1p-28})
    {
        auto frame = nodes_only(std::array{Vec3{}, Vec3(1, 0, 0), Vec3(c, c, 0), Vec3(0, 1, 0)});
        const double v = 1 - 0x1p-16;
        const std::array point{Vec3(1 - v + c * v, c * v, 0)};
        cpu::add_surface_ties(frame, face, std::array<TagInt, 1>{17}, point);
        const auto w = frame.span(cpu::kTieWeights);
        ASSERT_EQ(w.cols(), 2);
        EXPECT_DOUBLE_EQ(w(0, 1), v);
    }
}

TEST(ContinuumTie, AddSurfaceTiesUsesTheExactVertexOfASkewQuadrilateral)
{
    // At (1,1) the projected Jacobian is positive but small. The inverse
    // quadratic has nearly coincident roots, whereas the nodal value is exact.
    const Vec3 corner(0.5 + 1e-9, 0.5 + 1e-9, 0);
    auto frame = nodes_only(std::array{Vec3{}, Vec3(1, 0, 0), corner, Vec3(0, 1, 0)});
    const std::vector<std::vector<int>> quad{{0, 1, 2, 3}};
    cpu::add_surface_ties(frame, quad, std::array<TagInt, 1>{7}, std::array{corner});
    ASSERT_EQ(frame.span(cpu::kTieNodes).cols(), 1);
    EXPECT_EQ(frame.span(cpu::kTieNodes)(0, 0), 2);
    EXPECT_EQ(frame.span(cpu::kTieWeights)(0, 0), 1);
}

TEST(ContinuumTie, AddSurfaceTiesRefusesInvalidTagsWithoutReplacingTies)
{
    auto frame = nodes_only(kPatch, 2);
    const std::array<TagInt, 2> tags{1, 0};
    const std::array sites{kPatch[0], kPatch[1]};
    EXPECT_THROW(cpu::add_surface_ties(frame, kFaces, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::add_surface_ties(frame, kFaces, tags, {}), std::invalid_argument);
    for (const TagInt invalid : {-1, 1, 7})
    {
        EXPECT_THROW(cpu::add_surface_ties(frame, kFaces, std::array<TagInt, 2>{1, invalid}, sites),
                     std::invalid_argument);
    }
    frame.span(kAtom_tag)[1] = 0;
    EXPECT_THROW(cpu::add_surface_ties(frame, kFaces, tags, sites), std::invalid_argument);
    EXPECT_FALSE(frame.blocks.contains("ties"));
    frame.span(kAtom_tag)[1] = 1;
    cpu::add_surface_ties(frame, kFaces, tags, sites);
    EXPECT_THROW(cpu::add_surface_ties(frame, kFaces, tags, sites), std::invalid_argument);
    ASSERT_EQ(frame.span(cpu::kTieNodes).cols(), 1);
    EXPECT_EQ(frame.span(cpu::kTieNodes)(1, 0), 1);
}

TEST(ContinuumTie, AddSurfaceTiesRejectsInvalidFacesEvenAwayFromSites)
{
    const std::array<TagInt, 1> tag{0};
    const std::array site{kPatch[4]};
    auto frame = nodes_only(kPatch);
    EXPECT_THROW(cpu::add_surface_ties(frame, {}, tag, site), std::invalid_argument);
    for (const auto& bad : std::vector<std::vector<int>>{{0, 1}, {0, 1, 2, 3, 4}, {0, 1, 2, 2}, {-1, 1, 2}, {1, 2, 5}})
    {
        const std::vector<std::vector<int>> faces{{2, 1, 4}, bad};
        EXPECT_THROW(cpu::add_surface_ties(frame, faces, tag, site), std::invalid_argument);
    }
    const std::array square{Vec3{}, Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0), Vec3(4, 2, 1)};
    for (const auto& corner : {Vec3(0.1, 0.1, 0), Vec3{}, Vec3(0, 1, 0)})
    {
        auto folded = square;
        folded[2] = corner;
        frame = nodes_only(folded);
        const std::vector<std::vector<int>> faces{{0, 1, 2, 3}, {0, 1, 4}};
        EXPECT_THROW(cpu::add_surface_ties(frame, faces, tag, std::array{square[4]}), std::invalid_argument);
        EXPECT_FALSE(frame.blocks.contains("ties"));
    }
    frame = nodes_only(square);
    const std::vector<std::vector<int>> crossed{{0, 1, 3, 2}};
    EXPECT_THROW(cpu::add_surface_ties(frame, crossed, tag, std::array{square[0]}), std::invalid_argument);
    const std::vector<std::vector<int>> triangle{{0, 1, 2}};
    frame.span(cpu::fem::kNodePosition[1])[2] = 1e-13;
    EXPECT_THROW(cpu::add_surface_ties(frame, triangle, tag, std::array{square[0]}), std::invalid_argument);
    EXPECT_FALSE(frame.blocks.contains("ties"));
}

TEST(ContinuumTie, AddSurfaceTiesRejectsOffSurfaceAndNonfiniteCoordinates)
{
    auto frame = nodes_only(kPatch);
    const std::array<TagInt, 2> tags{1, 0};
    for (const auto& bad : {Vec3(0.5625, 1.5, 0.187501), Vec3(-0.1, 0, 0), Vec3(0, std::nan(""), 0)})
        EXPECT_THROW(cpu::add_surface_ties(frame, kFaces, tags, std::array{kPatch[0], bad}), std::invalid_argument);
    frame.span(cpu::fem::kNodePosition[2])[4] = std::numeric_limits<double>::infinity();
    const std::vector<std::vector<int>> quad{{0, 1, 2, 3}};
    const std::array sites{kPatch[1], kPatch[2]};
    EXPECT_THROW(cpu::add_surface_ties(frame, quad, tags, sites), std::invalid_argument);
    frame.block("nodes").restride("z", 2);
    EXPECT_THROW(cpu::add_surface_ties(frame, quad, tags, sites), std::invalid_argument);
    frame.block("nodes").erase("z");
    EXPECT_THROW(cpu::add_surface_ties(frame, quad, tags, sites), std::invalid_argument);
    frame.block("nodes").insert("z", {.dtype = ColDType::Int});
    EXPECT_THROW(cpu::add_surface_ties(frame, quad, tags, sites), std::invalid_argument);
    frame = nodes_only(kPatch);
    frame.block("nodes").mark_unset("z");
    EXPECT_THROW(cpu::add_surface_ties(frame, quad, tags, sites), std::invalid_argument);
    EXPECT_TRUE(frame.block("nodes").unset("z"));
    EXPECT_FALSE(frame.blocks.contains("ties"));
}

TEST(ContinuumTie, AddSurfaceTiesRejectsConflictingLoadsOnOverlappingFaces)
{
    auto frame = nodes_only(std::array{Vec3{}, Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)});
    const std::array<TagInt, 2> tags{0, 1};
    const std::array sites{Vec3{}, Vec3(0.5, 0.5, 0)};
    // The diagonal has two equal P1 weights, while Q1 splits the load four ways.
    std::vector<std::vector<int>> faces{{0, 1, 2, 3}, {2, 1, 0}};
    EXPECT_THROW(cpu::add_surface_ties(frame, faces, tags, sites), std::invalid_argument);
    EXPECT_FALSE(frame.blocks.contains("ties"));
    faces.pop_back();
    cpu::add_surface_ties(frame, faces, tags, sites);
    ASSERT_EQ(frame.span(cpu::kTieWeights).cols(), 4);
    for (int a = 0; a < 4; ++a)
        EXPECT_NEAR(frame.span(cpu::kTieWeights)(1, a), 0.25, 1e-14);
}
