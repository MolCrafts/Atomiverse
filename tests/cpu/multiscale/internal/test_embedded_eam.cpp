/// @file tests/cpu/multiscale/internal/test_embedded_eam.cpp
#include "atomiverse/cpu/multiscale/internal/embedded_eam.h"

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "extended_precision.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::EAMPotential;
using ATV::cpu::multiscale::internal::BrickEmbedding;
using ATV::cpu::multiscale::internal::EmbeddedEAM;
using ATV::cpu::multiscale::internal::Preload;
using ATV::cpu::multiscale::internal::projected_response;

// Sutton & Chen, Philos. Mag. Lett. 61, 139 (1990), Cu, n=9, m=6.
// A dimer of length a has density one at both ends. Differentiating
// eps*((a/r)^9 - 2*c*(a/r)^3) gives the attraction below.
const EAMPotential copper(molrs::Element::Cu, "sutton-chen");
constexpr double a = 3.61, eps = .012382, c = 39.432, cutoff = 6.5;
constexpr double attraction = eps / a * (6 * c - 9);

TEST(EmbeddedEAM, EvaluateSharesTheReconstructedDimerForceAcrossAllCorners)
{
    constexpr std::array axis{0., 16.};
    const std::array sites{Vec3{8, 8, 8}, Vec3::zeros()};
    EmbeddedEAM coupling{BrickEmbedding({axis, axis, axis}, sites), copper, 1, cutoff, .65, 1};
    std::array<Vec3, 8> nodes{};
    nodes.fill(Vec3::zeros());
    nodes[7] = Vec3::unit_x();
    std::array atoms{Vec3{8.125 + a, 8, 8}};
    // The center moves by 1/8. The other lower atom lies beyond the cutoff.
    const double energy = coupling.evaluate(nodes, atoms, nodes, atoms);
    EXPECT_NEAR(energy, eps * (1 - std::pow(a / cutoff, 9) - 2 * c), 1e-13);
    for (const auto& force : nodes)
        EXPECT_NEAR((force - Vec3::unit_x() * (attraction / 8)).norm(), 0., 1e-13);
    EXPECT_NEAR((atoms[0] + Vec3::unit_x() * attraction).norm(), 0., 1e-13);
}

TEST(EmbeddedEAM, EvaluateKeepsTheReferenceLoadWhenTheUpperAtomIsIsolated)
{
    constexpr std::array axis{0., 2 * a};
    const std::array sites{Vec3::zeros(), Vec3{a, 0, 0}};
    EmbeddedEAM coupling{BrickEmbedding({axis, axis, axis}, sites), copper, 1, cutoff, .65, 1};
    std::array<Vec3, 8> u{};
    std::array<Vec3, 8> forces{};
    u.fill(Vec3::zeros());
    u[1] = {.25, 0, 0};
    const std::array upper{Vec3{18, 0, 0}};
    std::array<Vec3, 1> atom{};
    // The two current lower energies cancel. The right dimer site moves
    // by 1/8 and its reference force splits equally between nodes 0 and 1.
    EXPECT_NEAR(coupling.evaluate(u, upper, forces, atom), attraction / 8, 1e-13);
    EXPECT_NEAR((forces[0] - Vec3::unit_x() * (attraction / 2)).norm(), 0., 1e-13);
    EXPECT_NEAR((forces[1] + Vec3::unit_x() * (attraction / 2)).norm(), 0., 1e-13);
    for (int i = 2; i < 8; ++i)
        EXPECT_DOUBLE_EQ(forces[i].norm(), 0.);
    EXPECT_DOUBLE_EQ(atom[0].norm(), 0.);
}

TEST(EmbeddedEAM, EvaluateRejectsOverlapsAndFailedTrialsWithoutPublishingEitherForce)
{
    constexpr std::array axis{0., 16.};
    const std::array sites{Vec3::zeros(), Vec3{8, 0, 0}};
    EmbeddedEAM coupling{BrickEmbedding({axis, axis, axis}, sites), copper, 1, cutoff, .65, 1};
    std::array<Vec3, 8> u{};
    u.fill(Vec3::zeros());
    std::array<Vec3, 9> storage;
    storage.fill(Vec3{7, 8, 9});
    const auto nodes = std::span{storage}.first<8>();
    const auto atom = std::span{storage}.last<1>();
    const std::array upper{Vec3{0, a, 0}};
    EXPECT_THROW((void)coupling.evaluate(u, upper, nodes, nodes.last<1>()), std::invalid_argument);
    EXPECT_THROW((void)coupling.evaluate(u, upper, nodes.first<7>(), atom), std::invalid_argument);
    EXPECT_THROW((void)coupling.evaluate(u, {}, nodes, atom), std::invalid_argument);
    for (double x : {0., 4., std::numeric_limits<double>::infinity()})
        EXPECT_THROW((void)coupling.evaluate(u, std::array{Vec3{x, 0, 0}}, nodes, atom), std::invalid_argument);
    for (const auto& v : storage)
        EXPECT_DOUBLE_EQ((v - Vec3{7, 8, 9}).norm(), 0.);
    EXPECT_NEAR(coupling.evaluate(u, upper, nodes, atom), eps * (1 - std::pow(a / cutoff, 9) - 2 * c), 1e-13);
    EXPECT_NEAR(nodes[0].y(), attraction, 1e-13);
    EXPECT_NEAR(atom[0].y(), -attraction, 1e-13);
}

TEST(EmbeddedEAM, ProjectFitsDisplacementAndConservesMomentumOnTheFreeFace)
{
    // Four free atoms at half height give H = I/2. A common normal
    // displacement doubles at the nodes. Their doubled masses instead
    // halve the normal speed by momentum conservation and symmetry.
    constexpr std::array axis{0., 16.};
    const std::array grid{Vec3::zeros(),  Vec3{16, 0, 0},  Vec3{0, 16, 0},  Vec3{16, 16, 0},
                          Vec3{0, 0, 16}, Vec3{16, 0, 16}, Vec3{0, 16, 16}, Vec3{16, 16, 16}};
    const std::array sites{Vec3::zeros(), Vec3{0, 0, 8}, Vec3{16, 0, 8}, Vec3{0, 16, 8}, Vec3{16, 16, 8}};
    EmbeddedEAM coupling{BrickEmbedding({axis, axis, axis}, sites), copper, 1, cutoff, .65, 1};
    const std::array upper{Vec3{0, 0, 8.25 + a}};
    constexpr std::array mass{2., 2., 2., 2.};
    auto x = sites;
    std::array<Vec3, 5> v;
    v.fill(Vec3{0, 0, .125});
    v[0] = Vec3::zeros();
    for (int i = 1; i < 5; ++i)
        x[i].z() += .25;
    EXPECT_THROW((void)coupling.project(grid, mass, 1., x, v, std::span(x).last(1)), std::invalid_argument);
    EXPECT_THROW((void)coupling.project(grid, {}, 1., x, v, upper), std::invalid_argument);
    const auto state = coupling.project(grid, mass, 1., x, v, upper);
    ASSERT_EQ(state.displacement.size(), 8U);
    ASSERT_EQ(state.velocity.size(), 8U);
    for (int i = 0; i < 8; ++i)
    {
        EXPECT_NEAR((state.displacement[i] - Vec3{0, 0, i < 4 ? 0. : .5}).norm(), 0., 1e-13);
        EXPECT_NEAR((state.velocity[i] - Vec3{0, 0, i < 4 ? 0. : .0625}).norm(), 0., 1e-13);
    }
    EXPECT_NEAR(state.energy.atom_kinetic, .03125, 1e-13);
    EXPECT_NEAR(state.energy.node_kinetic, .015625, 1e-13);
    EXPECT_NEAR(state.energy.potential.mapped, eps * (1 - std::pow(a / cutoff, 9) - 2 * c), 1e-13);
    EXPECT_EQ(state.energy.potential.lower, 0.);
}

TEST(EmbeddedEAM, EvaluateTransfersTheRotatedPreloadToTheSupport)
{
    // The fixed lower atom is on node 0. Its partner lies halfway to node 4.
    // Rotating the vertical edge onto the x axis gives zero energy change,
    // half the rotated attraction at the held node and zero current moment.
    constexpr std::array axis{0., 2 * a};
    const std::array sites{Vec3::zeros(), Vec3{0, 0, a}};
    EmbeddedEAM coupling{BrickEmbedding({axis, axis, axis}, sites), copper, 1, cutoff, .65, 1, Preload::Objective};
    std::array<Vec3, 8> u{};
    std::array<Vec3, 8> force{};
    u.fill(Vec3::zeros());
    u[4] = Vec3{2 * a, 0, -2 * a};
    const std::array upper{Vec3{18, 0, 0}};
    std::array<Vec3, 1> atom{};
    EXPECT_NEAR(coupling.evaluate(u, upper, force, atom), 0., 1e-13);
    EXPECT_NEAR((force[0] - Vec3::unit_x() * (attraction / 2)).norm(), 0., 1e-13);
    EXPECT_NEAR((force[4] + Vec3::unit_x() * (attraction / 2)).norm(), 0., 1e-13);
    for (int i : {1, 2, 3, 5, 6, 7})
        EXPECT_DOUBLE_EQ(force[i].norm(), 0.);
    EXPECT_DOUBLE_EQ(atom[0].norm(), 0.);
}

constexpr std::array axis{0., 2 * a};
const std::array grid{Vec3::zeros(),     Vec3{2 * a, 0, 0},     Vec3{0, 2 * a, 0},     Vec3{2 * a, 2 * a, 0},
                      Vec3{0, 0, 2 * a}, Vec3{2 * a, 0, 2 * a}, Vec3{0, 2 * a, 2 * a}, Vec3{2 * a, 2 * a, 2 * a}};

TEST(EmbeddedEAM, SlowStiffnessComplementsTheFastCurvatureAtTheSupportAndFreeTip)
{
    // The bond spans half the edge from held node 0 to node 4. Its nodal
    // Hessian has opposite blocks of magnitude 1/4 of the dimer Hessian.
    const std::array sites{Vec3::zeros(), Vec3{0, 0, a}};
    EmbeddedEAM coupling{BrickEmbedding({axis, axis, axis}, sites), copper, 1, cutoff, .65, 1, Preload::Objective};
    const auto slow = coupling.slow_stiffness(grid);
    ASSERT_EQ(slow.size(), 24U * 24U);
    constexpr double radial = eps / (a * a) * (90 - 24 * c);
    constexpr double transverse = attraction / a;
    constexpr std::array jump{-.5, 0., 0., 0., .5, 0., 0., 0.};
    for (int i = 0; i < 24; ++i)
    {
        for (int j = 0; j < 24; ++j)
        {
            const double factor = jump[i / 3] * jump[j / 3];
            const double block = i % 3 == 2 && j % 3 == 2 ? radial - transverse : 0.;
            EXPECT_NEAR(slow[24 * i + j], factor * block, 1e-13);
        }
    }

    // With the upper atom isolated the force change comes solely from the
    // quadratic preload. Together the two terms must recover the full K.
    std::array<Vec3, 8> u{};
    std::array<Vec3, 8> initial{};
    std::array<Vec3, 8> moved{};
    u.fill(Vec3::zeros());
    const std::array upper{Vec3{18, 0, 0}};
    std::array<Vec3, 1> atom{};
    (void)coupling.evaluate(u, upper, initial, atom);
    u[4] = {.25, -.5, 1.};
    (void)coupling.evaluate(u, upper, moved, atom);
    for (int i = 0; i < 24; ++i)
    {
        const int d = i % 3;
        double force = moved[i / 3][d] - initial[i / 3][d];
        for (int j = 0; j < 3; ++j)
            force -= slow[24 * i + 12 + j] * u[4][j];
        EXPECT_NEAR(force, -jump[i / 3] * .5 * (d == 2 ? radial : transverse) * u[4][d], 1e-13);
    }
}

TEST(EmbeddedEAM, SlowStiffnessRejectsAnInvalidGridAndPreservesTheOriginalMap)
{
    const std::array sites{Vec3::zeros(), Vec3{0, 0, a}};
    const EmbeddedEAM coupling{BrickEmbedding({axis, axis, axis}, sites), copper, 1, cutoff, .65, 1};
    const auto original = coupling.slow_stiffness(grid);
    ASSERT_EQ(original.size(), 24U * 24U);
    EXPECT_NEAR(original[12], -attraction / (4 * a), 1e-13);
    EXPECT_THROW((void)coupling.slow_stiffness(std::span(grid).first(7)), std::invalid_argument);
    auto changed = grid;
    std::swap(changed[1], changed[2]);
    EXPECT_THROW((void)coupling.slow_stiffness(changed), std::invalid_argument);
    changed = grid;
    changed[7].z() = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)coupling.slow_stiffness(changed), std::invalid_argument);
    EXPECT_EQ(coupling.slow_stiffness(grid), original);
}

// Hessian of 1/2 [b dot (u1 - u0)]^2 with b = (1, -2, 3).
constexpr std::array<double, 36> spring{1,  -2, 3,  -1, 2,  -3, -2, 4,  -6, 2,  -4, 6,  3,  -6, 9,  -3, 6,  -9,
                                        -1, 2,  -3, 1,  -2, 3,  2,  -4, 6,  -2, 4,  -6, -3, 6,  -9, 3,  -6, 9};

TEST(EmbeddedEAM, ProjectedResponseReturnsTheSupportLoadWithOverlappingArrays)
{
    // Extension 11/2 gives the internal load +11 b/2 at the support.
    // Its balancing external reaction is the negative of this load.
    std::array storage{Vec3::zeros(), Vec3{2, -1, .5}, Vec3{7, 8, 9}};
    const auto u = std::span(storage).first<2>();
    const auto forces = std::span(storage).last<2>();
    EXPECT_EQ(projected_response(spring, u, 1, forces), 121. / 8);
    EXPECT_EQ((forces[0] - Vec3{5.5, -11, 16.5}).norm_squared(), 0.);
    EXPECT_EQ((forces[1] + Vec3{5.5, -11, 16.5}).norm_squared(), 0.);
}

TEST(EmbeddedEAM, ProjectedResponseVanishesForRigidTranslationAndFullRestraint)
{
    for (const auto held : {0U, 2U})
    {
        const auto shift = held == 0 ? Vec3{2, -1, .5} : Vec3::zeros();
        const std::array u{shift, shift};
        std::array forces{Vec3::unit_x(), Vec3::unit_y()};
        EXPECT_EQ(projected_response(spring, u, held, forces), 0.);
        for (const auto& force : forces)
            EXPECT_EQ(force.norm_squared(), 0.);
    }
}

TEST(EmbeddedEAM, ProjectedResponseEvaluatesANegativeModeInPlace)
{
    // The eigenvalue along (1, -1, 3) is -2, so E = -|u|^2.
    constexpr std::array<double, 9> stiffness{0, 2, 0, 2, 0, 0, 0, 0, -2};
    std::array u{Vec3{1, -1, 3}};
    EXPECT_EQ(projected_response(stiffness, u, 0, u), -11.);
    EXPECT_EQ((u[0] - Vec3{2, -2, 6}).norm_squared(), 0.);
}

TEST(EmbeddedEAM, ProjectedResponseRetainsRowTailsUntilTheEnergyIsComplete)
{
    // S u = (M, 1-M, 1) exactly. The y force rounds to M, but both
    // unit terms contribute to the energy.
    constexpr double m = 0x1p80;
    constexpr std::array<double, 9> stiffness{0, 0, m, 0, -m, 1, m, 1, -m};
    const std::array u{Vec3{1, 1, 1}};
    std::array<Vec3, 1> forces{};
    EXPECT_EQ(projected_response(stiffness, u, 0, forces), 1.);
    EXPECT_EQ(forces[0].x(), -m);
    EXPECT_EQ(forces[0].y(), m);
    EXPECT_EQ(forces[0].z(), -1.);
}

TEST(EmbeddedEAM, ProjectedResponseRejectsInvalidInputsWithoutPublishingForces)
{
    const Vec3 sentinel{7, 8, 9};
    const auto reject = [&](std::span<const double> matrix, std::span<const Vec3> u, std::size_t held) {
        std::vector<Vec3> forces(u.size(), sentinel);
        EXPECT_THROW((void)projected_response(matrix, u, held, forces), std::invalid_argument);
        for (const auto& force : forces)
            EXPECT_EQ((force - sentinel).norm_squared(), 0.);
    };
    const std::array u{Vec3::zeros(), Vec3::unit_z()};
    reject({}, {}, 0);
    reject(std::vector<double>(std::size_t{9} * 257 * 257), std::vector<Vec3>(257, Vec3::zeros()), 0);
    reject(std::span(spring).first(35), u, 1);
    reject(spring, std::array{Vec3::zeros(), Vec3::zeros()}, 3);
    reject(spring, u, 2);
    reject(spring, std::array{Vec3::zeros(), Vec3{0, 0, std::numeric_limits<double>::quiet_NaN()}}, 1);
    auto invalid = spring;
    invalid[1] = std::nextafter(invalid[1], 0.);
    reject(invalid, u, 1);
    invalid = spring;
    invalid[0] = std::numeric_limits<double>::infinity();
    reject(invalid, u, 1);

    std::array short_output{sentinel};
    EXPECT_THROW((void)projected_response(spring, u, 1, short_output), std::invalid_argument);
    EXPECT_EQ((short_output[0] - sentinel).norm_squared(), 0.);
}

TEST(EmbeddedEAM, ProjectedResponsePreservesBothForcesOnLateOverflow)
{
    // At z = 4 the final force overflows for k = max. For k = max/4
    // that force fits, but the energy still exceeds the output range.
    const std::array u{Vec3::zeros(), Vec3{0, 0, 4}};
    const double limit = std::numeric_limits<double>::max();
    for (double k : {limit, limit / 4})
    {
        std::array<double, 36> stiffness{};
        stiffness.back() = k;
        std::array forces{Vec3::unit_y(), Vec3::unit_x()};
        EXPECT_THROW((void)projected_response(stiffness, u, 1, forces), std::invalid_argument);
        EXPECT_EQ((forces[0] - Vec3::unit_y()).norm_squared(), 0.);
        EXPECT_EQ((forces[1] - Vec3::unit_x()).norm_squared(), 0.);
    }
}

TEST(EmbeddedEAM, ProjectedResponseSumsGeometricRowInEitherOrder)
{
    // Only the first row has a nonzero dot product with u.
    // Its sum (4/3)(1 - 4^-161) rounds to 4/3, and u[0].x() is zero.
    constexpr int size = 3 * 54;
    std::vector<Vec3> u(54, Vec3{1, 1, 1});
    std::vector<Vec3> forces(54);
    u[0].x() = 0;
    for (bool ascending : {false, true})
    {
        std::vector<double> stiffness(std::size_t{size} * size);
        for (int i = 1; i < size; ++i)
        {
            const double k = std::ldexp(1., 2 * (ascending ? i + 1 - size : 1 - i));
            stiffness[i] = stiffness[static_cast<std::size_t>(i) * size] = k;
        }
        EXPECT_EQ(projected_response(stiffness, u, 0, forces), 0.);
        EXPECT_EQ(forces[0].x(), -4. / 3);
        for (int i = 1; i < size; ++i)
            EXPECT_EQ(forces[i / 3][i % 3], 0.);
    }
}

TEST(EmbeddedEAM, ProjectedResponseSumsGeometricEnergyInEitherOrder)
{
    // With unit displacements the energy is half the trace,
    // (2/3)(1 - 4^-162), which rounds to 2/3.
    constexpr int size = 3 * 54;
    const std::vector<Vec3> u(54, Vec3{1, 1, 1});
    std::vector<Vec3> forces(54);
    for (bool ascending : {false, true})
    {
        std::vector<double> stiffness(std::size_t{size} * size);
        for (int i = 0; i < size; ++i)
            stiffness[i * size + i] = std::ldexp(1., 2 * (ascending ? i + 1 - size : -i));
        EXPECT_EQ(projected_response(stiffness, u, 0, forces), 2. / 3);
        for (int i = 0; i < size; ++i)
            EXPECT_EQ(forces[i / 3][i % 3], -stiffness[i * size + i]);
    }
}

TEST(EmbeddedEAM, ProjectedResponseKeepsTheWeakBondAfterOpposingLoadsCancel)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // Each off-diagonal entry contributes twice to u^T S u.
    // After cancellation only the weakest bond remains in both row 0 and E.
    constexpr int size = 3 * 108;
    constexpr double weak = std::numeric_limits<double>::denorm_min();
    const std::vector<Vec3> u(108, Vec3{1, 1, 1});
    std::vector<Vec3> forces(108);
    std::vector<double> stiffness(std::size_t{size} * size);
    for (int i = 1; i < size / 2; ++i)
    {
        const double k = std::ldexp(1., 2 * i);
        stiffness[i] = stiffness[static_cast<std::size_t>(i) * size] = k;
        stiffness[size - i] = stiffness[static_cast<std::size_t>(size - i) * size] = -k;
    }
    stiffness[size / 2] = stiffness[std::size_t{size} / 2 * size] = weak;
    EXPECT_EQ(projected_response(stiffness, u, 0, forces), weak);
    EXPECT_EQ(forces[0].x(), -weak);
}

using ATV::cpu::multiscale::internal::EmbeddedProjection;
using ATV::cpu::multiscale::internal::projected_heat;

TEST(EmbeddedEAM, ProjectedHeatSubtractsBothElasticTermsOnceAndIncludesTheSupport)
{
    const std::vector field{Vec3::zeros(), Vec3::unit_x()};
    EmbeddedProjection state{field, field, {{-6, -2, -4, -5, -4, 3, Preload::Objective}, 20, 3}};
    constexpr std::array capacity{3., 1.};
    // The potential change and work sum to -7. Subtract G = 3 and E = 2 from 20 - 3 - 7.
    const auto warm = projected_heat(state, 2, capacity);
    EXPECT_EQ(warm.heat, 5.);
    EXPECT_EQ(warm.temperature, 1.25);

    // The first seven terms give -2. Only the full balance, -2 - (-10) - 2, must be positive.
    state.energy.atom_kinetic = 8;
    state.energy.potential.geometric = -10;
    const auto restored = projected_heat(state, 2, capacity);
    EXPECT_EQ(restored.heat, 6.);
    EXPECT_EQ(restored.temperature, 1.5);
    EXPECT_THROW((void)projected_heat(state, 8, capacity), std::invalid_argument);
    EXPECT_THROW((void)projected_heat(state, 9, capacity), std::invalid_argument);
}

TEST(EmbeddedEAM, ProjectedHeatRoundsTheCancelledBalanceAndCapacityOnce)
{
    const std::vector field(3, Vec3::zeros());
    // After cancellation the heat is 1 + 2^-53, exactly halfway. A tail beyond
    // extended precision breaks the tie. The capacity has the same two cases.
    EmbeddedProjection state{field, field, {{1, 0x1p43, 0x1.8p-53, 0, 0, 0, Preload::Objective}, 0x1p43, 0x1p-54}};
    constexpr std::array halfway{1., 0x1p-54, 0x1p-54};
    const auto tie = projected_heat(state, 0, halfway);
    EXPECT_EQ(tie.heat, 1.);
    EXPECT_EQ(tie.temperature, 1.);
    EXPECT_EQ(projected_heat(state, 0, std::array{1., 0x1p-53, 0x1p-100}).temperature, 1. - 0x1p-52);
    state.energy.potential.preload_work = 0x1p-100;
    EXPECT_EQ(projected_heat(state, 0, halfway).heat, 1. + 0x1p-52);
}

TEST(EmbeddedEAM, ProjectedHeatAppliesTheAbsoluteFloorToTheRoundedHeat)
{
    constexpr double floor = 1e-9;
    constexpr std::array capacity{1.};
    EmbeddedProjection state{{Vec3::zeros()}, {Vec3::zeros()}, {{.rule = Preload::Objective}, floor, 0}};
    for (double work : {-0x1p-82, 0., 0x1p-100})
    {
        state.energy.potential.preload_work = work;
        EXPECT_THROW((void)projected_heat(state, 0, capacity), std::invalid_argument);
    }
    state.energy.potential.preload_work = 0x1p-82;
    EXPECT_EQ(projected_heat(state, 0, capacity).heat, std::nextafter(floor, 1.));
}

TEST(EmbeddedEAM, ProjectedHeatComparesAgainstTheUnroundedMagnitudeOfAllTerms)
{
    // At original = geometric = 1/2, heat is 1 and the nine magnitudes sum to 2^45.
    // Moving both by one ulp changes the exact bound while its double value stays 1.
    constexpr std::array capacity{1.};
    EmbeddedProjection state{
        {Vec3::zeros()}, {Vec3::zeros()}, {{.5, .25, .5, .25, .5, .5, Preload::Objective}, 0x1p44 - 1, 0x1p44 - 2}};
    auto& p = state.energy.potential;
    EXPECT_THROW((void)projected_heat(state, .5, capacity), std::invalid_argument);
    p.original = p.geometric = std::nextafter(.5, 0.);
    EXPECT_EQ(projected_heat(state, .5, capacity).heat, 1.);
    p.original = p.geometric = std::nextafter(.5, 1.);
    EXPECT_THROW((void)projected_heat(state, .5, capacity), std::invalid_argument);
    p.original = p.geometric = .5;
    p.preload_work = .5 - 0x1p-53;
    EXPECT_THROW((void)projected_heat(state, .5, capacity), std::invalid_argument);
    p.preload_work = .5 + 0x1p-52;
    EXPECT_EQ(projected_heat(state, .5, capacity).heat, std::nextafter(1., 2.));
}

TEST(EmbeddedEAM, ProjectedHeatChecksTheUnroundedCapacityAtTheRecoveryLimit)
{
    // T rounds to 2^-1033 throughout. Capacity 2^1023 + 2^978 gives
    // T*C - Q = 2^-55 = 128 epsilon Q. An extra 2^950 is lost in double.
    const std::vector field(2, Vec3::zeros());
    const EmbeddedProjection state{field, field, {{.rule = Preload::Objective}, 0x1p-10, 0}};
    constexpr double limit = 0x1p1023 + 0x1p978;
    EXPECT_EQ(projected_heat(state, 0, std::array{0x1p1023, 0x1p978}).temperature, 0x1p-1033);
    EXPECT_THROW((void)projected_heat(state, 0, std::array{limit, 0x1p950}), std::invalid_argument);
    EXPECT_THROW((void)projected_heat(state, 0, std::array{0x1p1023 - 0x1p979, 0x1p950}), std::invalid_argument);
}

TEST(EmbeddedEAM, ProjectedHeatRejectsUnrepresentableOutputsButAllowsLargeCancellingTerms)
{
    constexpr double limit = std::numeric_limits<double>::max();
    const std::vector field(2, Vec3::zeros());
    EmbeddedProjection state{field, field, {{.rule = Preload::Objective}, limit, limit / 2}};
    constexpr std::array capacity{.5, .5};
    EXPECT_EQ(projected_heat(state, 0, capacity).heat, limit / 2);
    EXPECT_THROW((void)projected_heat(state, 0, std::array{limit, 1.}), std::invalid_argument);
    EXPECT_THROW((void)projected_heat(state, 0, std::array{.125, .125}), std::invalid_argument);
    state.energy.node_kinetic = 0;
    EXPECT_EQ(projected_heat(state, 0, capacity).temperature, limit);
    state.energy.potential.original = 1;
    EXPECT_THROW((void)projected_heat(state, 0, capacity), std::invalid_argument);
}

TEST(EmbeddedEAM, ProjectedHeatRequiresMatchingFullGridFields)
{
    EmbeddedProjection state{{}, {}, {{.rule = Preload::Objective}, 1, 0}};
    EXPECT_THROW((void)projected_heat(state, 0, {}), std::invalid_argument);
    state.displacement.assign(256, Vec3::zeros());
    state.velocity = state.displacement;
    std::vector<double> capacity(256, 1.);
    EXPECT_EQ(projected_heat(state, 0, capacity).temperature, 1. / 256);
    EXPECT_THROW((void)projected_heat(state, 0, std::span(capacity).first(255)), std::invalid_argument);
    for (auto* field : {&state.displacement, &state.velocity})
    {
        field->pop_back();
        EXPECT_THROW((void)projected_heat(state, 0, capacity), std::invalid_argument);
        field->push_back(Vec3::zeros());
    }
    capacity.back() = 0.;
    EXPECT_THROW((void)projected_heat(state, 0, capacity), std::invalid_argument);
    capacity.back() = 1.;
    capacity.push_back(1.);
    state.displacement.push_back(Vec3::zeros());
    state.velocity.push_back(Vec3::zeros());
    EXPECT_THROW((void)projected_heat(state, 0, capacity), std::invalid_argument);
}

TEST(EmbeddedEAM, ProjectedHeatRejectsInvalidPreloadEnergiesFieldsAndCapacities)
{
    EmbeddedProjection state{{Vec3::zeros()}, {Vec3::zeros()}, {{.original = 4, .rule = Preload::Objective}, 4, 1}};
    auto& p = state.energy.potential;
    std::array capacity{1.};
    double elastic = 1.;
    for (auto rule : {Preload::Linear, static_cast<Preload>(2)})
    {
        p.rule = rule;
        EXPECT_THROW((void)projected_heat(state, elastic, capacity), std::invalid_argument);
    }
    p.rule = Preload::Objective;
    for (auto* field : {&state.energy.atom_kinetic, &state.energy.node_kinetic, &elastic, capacity.data()})
    {
        const auto saved = std::exchange(*field, -1.);
        EXPECT_THROW((void)projected_heat(state, elastic, capacity), std::invalid_argument);
        *field = saved;
    }
    for (auto* field :
         {&state.energy.atom_kinetic, &state.energy.node_kinetic, &p.original, &p.mapped, &p.lower, &p.reference,
          &p.preload_work, &p.geometric, &elastic, &state.displacement[0].z(), &state.velocity[0].y(), capacity.data()})
    {
        for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        {
            const auto saved = std::exchange(*field, bad);
            EXPECT_THROW((void)projected_heat(state, elastic, capacity), std::invalid_argument);
            *field = saved;
        }
    }
}
} // namespace
