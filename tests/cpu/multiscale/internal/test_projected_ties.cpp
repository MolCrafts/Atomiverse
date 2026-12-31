/// @file tests/cpu/multiscale/internal/test_projected_ties.cpp
/// @brief Analytic projectors for three atoms along an edge.

#include "atomiverse/cpu/multiscale/internal/projected_ties.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include "../solid_helpers.h"

using namespace ATV;
using cpu::multiscale::internal::ProjectedTies;

namespace
{

constexpr std::array kMass{2., 1., 1., 1., 4., 1., 1., 1.};

/// H has rows (1,0), (1/2,1/2), (0,1) on nodes 0 and 4. A = diag(1,2,1).
cpu::Frame edge()
{
    const cpu::fem::LinearTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
    solid_test::add_tied_atoms(frame, element, {{0, 0, 0}, {0.5, 0, 0}, {1, 0, 0}});
    frame.span(kAtom_mass)[1] = 2;
    for (const auto& unknown : cpu::fem::Elasticity::kUnknowns)
    {
        for (int n = 0; n < 8; ++n)
            frame.span(unknown.held)[n] = static_cast<int>(n != 0 && n != 4);
    }
    return frame;
}

} // namespace

TEST(ProjectedTies, ConstructorRejectsDuplicateMissingAndAmbiguousTags)
{
    auto frame = edge();
    frame.span(cpu::kTieAtom)[0] = 1;
    EXPECT_THROW(ProjectedTies(frame, kMass), std::invalid_argument);
    frame.span(cpu::kTieAtom)[0] = 17;
    EXPECT_THROW(ProjectedTies(frame, kMass), std::invalid_argument);
    frame.span(cpu::kTieAtom)[0] = 2;
    frame.span(kAtom_tag)[2] = 2;
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 3);
    EXPECT_THROW(ProjectedTies(frame, kMass), std::invalid_argument);
}

TEST(ProjectedTies, ConstructorRejectsBadMassAndSingularWeights)
{
    auto frame = edge();
    auto mass = kMass;
    mass[4] = 0;
    EXPECT_THROW(ProjectedTies(frame, mass), std::invalid_argument);
    EXPECT_THROW(ProjectedTies(frame, std::span(kMass).first(7)), std::invalid_argument);
    for (int t : {0, 2})
    {
        for (int a = 0; a < 4; ++a)
        {
            frame.span(cpu::kTieNodes)(t, a) = frame.span(cpu::kTieNodes)(1, a);
            frame.span(cpu::kTieWeights)(t, a) = frame.span(cpu::kTieWeights)(1, a);
        }
    }
    EXPECT_THROW(ProjectedTies(frame, kMass), std::invalid_argument);
}

TEST(ProjectedTies, CheckPositionsAllowsThermalGapsAndPeriodicImages)
{
    auto frame = edge();
    ProjectedTies ties(frame, kMass);
    // The same large translation on both sides, a wrap, and a fluctuation
    // (1,−1,1)/8 in the null space of Hᵀ A.
    for (int n : {0, 4})
        frame.span(cpu::fem::kNodePosition[0])[n] += 1e9;
    frame.span(kAtom_x)[0] = 1e9 + 50.125;
    frame.span(kAtom_x)[1] = 1e9 + 0.375;
    frame.span(kAtom_x)[2] = 1e9 + 1.125;
    frame.span(cpu::fem::Elasticity::kUnknowns[2].value)[0] = 0.5;
    frame.span(kAtom_z)[0] = 0.5;
    frame.span(kAtom_z)[1] = 0.25;
    EXPECT_NO_THROW(ties.check_positions(frame));
    frame.span(kAtom_z)[1] += 1e-5;
    EXPECT_THROW(ties.check_positions(frame), std::invalid_argument);
}

TEST(ProjectedTies, ProjectVelocitiesPreservesThermalModeAfterRowPermutation)
{
    auto frame = edge();
    ProjectedTies ties(frame, kMass);
    // Start from consistent atom velocities H(1,3) + (1,−1,1) and node
    // velocities (1,3). Add a mass-normal mode (H λ, −M⁻¹Hᵀ A H λ)
    // with λ = (2,−1); projection must remove exactly that mode.
    frame.span(kAtom_vy)[0] = 4;
    frame.span(kAtom_vy)[1] = 1.5;
    frame.span(kAtom_vy)[2] = 3;
    frame.span(cpu::kNodeVelocity[1])[0] = -0.25;
    frame.span(cpu::kNodeVelocity[1])[4] = 3.125;
    const std::array<TagInt, 3> tags{1, 0, 2};
    ASSERT_TRUE(frame.restore_import_order(tags.data(), 3));
    ties.project_velocities(frame);
    EXPECT_NEAR(frame.span(kAtom_vy)[0], 1, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_vy)[1], 4, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_vy)[2], 2, 1e-13);
    EXPECT_NEAR(frame.span(cpu::kNodeVelocity[1])[0], 1, 1e-13);
    EXPECT_NEAR(frame.span(cpu::kNodeVelocity[1])[4], 3, 1e-13);
}

TEST(ProjectedTies, ProjectVelocitiesRejectsHeldNodesAndChangedAtomMassBeforeWriting)
{
    auto frame = edge();
    ProjectedTies ties(frame, kMass);
    frame.span(kAtom_vx)[2] = 5;
    const auto held = frame.span(cpu::fem::Elasticity::kUnknowns[2].held);
    held[4] = 1;
    EXPECT_THROW(ties.project_velocities(frame), std::invalid_argument);
    held[4] = 0;
    frame.span(kAtom_mass)[0] = 3;
    EXPECT_THROW(ties.project_velocities(frame), std::invalid_argument);
    EXPECT_EQ(frame.span(kAtom_vx)[2], 5);
    EXPECT_EQ(frame.span(cpu::kNodeVelocity[0])[4], 0);
}

TEST(ProjectedTies, ProjectForcesCombinesElasticAndAppliedForcesWithoutOldReactions)
{
    auto frame = edge();
    ProjectedTies ties(frame, kMass);
    // As above, with accelerations instead of velocities. The reaction is
    // (−A H λ, Hᵀ A H λ), hence (−2,−1,1) and (5/2,−1/2).
    frame.span(kAtom_fz)[0] = 4;
    frame.span(kAtom_fz)[1] = 3;
    frame.span(kAtom_fz)[2] = 3;
    std::array<double, 24> elastic{};
    elastic[2] = 2;
    elastic[14] = 11;
    const auto load = frame.span(cpu::fem::Elasticity::kUnknowns[2].load);
    load[0] = -2.5;
    load[4] = 1.5;
    const auto reaction = frame.span(cpu::kNodeTieForce[2]);
    std::fill_n(reaction.data(), 8, 999.);
    ties.project_forces(frame, elastic);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 2, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fz)[1], 2, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fz)[2], 4, 1e-13);
    EXPECT_NEAR(reaction[0], 2.5, 1e-13);
    EXPECT_NEAR(reaction[4], -0.5, 1e-13);
    EXPECT_EQ(reaction[1], 0);
    // Feed consistent accelerations back with matching total node loads.
    load[0] = 0;
    load[4] = 1;
    ties.project_forces(frame, elastic);
    EXPECT_NEAR(reaction[0], 0, 1e-13);
    EXPECT_NEAR(reaction[4], 0, 1e-13);
}

TEST(ProjectedTies, ProjectForcesRejectsInvalidInputBeforeWriting)
{
    auto frame = edge();
    ProjectedTies ties(frame, kMass);
    frame.span(kAtom_fx)[1] = 5;
    frame.span(cpu::kNodeTieForce[0])[0] = -7;
    std::array<double, 24> elastic{};
    EXPECT_THROW(ties.project_forces(frame, std::span(elastic).first(23)), std::invalid_argument);
    elastic[14] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(ties.project_forces(frame, elastic), std::invalid_argument);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 5);
    EXPECT_EQ(frame.span(cpu::kNodeTieForce[0])[0], -7);
}

TEST(ProjectedTies, CheckPositionsResolvesSubnanometreMeshesInMetres)
{
    auto frame = edge();
    for (int n = 0; n < 8; ++n)
    {
        for (int d = 0; d < 3; ++d)
            frame.span(cpu::fem::kNodePosition[d])[n] *= 1e-10;
    }
    for (int i = 0; i < 3; ++i)
        frame.span(kAtom_x)[i] *= 1e-10;
    ProjectedTies ties(frame, kMass);
    frame.span(kAtom_z)[1] = 1e-12;
    EXPECT_THROW(ties.check_positions(frame), std::invalid_argument);
}

TEST(ProjectedTies, ConstructorRejectsWideScalarFieldsBeforeMovingEitherSide)
{
    auto frame = edge();
    frame.block("nodes").restride(cpu::fem::Elasticity::kUnknowns[0].load.key, 2);
    EXPECT_THROW(ProjectedTies(frame, kMass), std::invalid_argument);
}

TEST(ProjectedTies, CheckPositionsScalesAnIsolatedCornerByItsNearestMeshSpacing)
{
    const cpu::fem::LinearTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, 1);
    solid_test::add_tied_atoms(frame, element, {{0, 0, 0}});
    for (const double length : {1., 1e-10})
    {
        auto scaled = frame;
        for (const auto& axis : cpu::fem::kNodePosition)
        {
            for (int n = 0; n < 8; ++n)
                scaled.span(axis)[n] *= length;
        }
        ProjectedTies ties(scaled, kMass);
        // Roundoff accumulated by independent drifts near the origin.
        scaled.span(kAtom_x)[0] = static_cast<StorageReal>(2e-13 * length);
        EXPECT_NO_THROW(ties.check_positions(scaled));
        scaled.span(kAtom_x)[0] = static_cast<StorageReal>(1e-7 * length);
        EXPECT_THROW(ties.check_positions(scaled), std::invalid_argument);
    }
}
