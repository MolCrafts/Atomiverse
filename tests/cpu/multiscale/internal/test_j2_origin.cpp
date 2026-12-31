/// @file tests/cpu/multiscale/internal/test_j2_origin.cpp
/// @brief Analytic strain energies and the heat balance at an instantaneous projection.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/j2_origin.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::InitialFlow;
using ATV::cpu::multiscale::internal::J2Origin;
using ATV::cpu::multiscale::internal::Preload;
using ATV::cpu::multiscale::internal::RemapEnergy;
using ATV::cpu::multiscale::internal::RemapPotential;
using Corners = std::array<Vec3, 8>;
using Cell = std::array<int, 8>;
const Corners kUnit{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
const Corners kRest{};
constexpr std::array<Cell, 1> kCells{{{0, 1, 2, 3, 4, 5, 6, 7}}};
constexpr std::array<double, 8> kCapacity{3, 1, 1, 3, 3, 1, 1, 3};
constexpr RemapEnergy kEnergy{{}, 1, 0};

TEST(J2Origin, ConstructorRejectsInvalidMaterialGeometryAndNodeCoverage)
{
    EXPECT_THROW((void)J2Origin(kUnit, kCells, 8, 0, 1, 0), std::invalid_argument);
    EXPECT_THROW((void)J2Origin(kUnit, {}, 8, 0, 1, 4), std::invalid_argument);
    for (int bad : {-1, 8, 1})
    {
        auto cells = kCells;
        cells[0][0] = bad;
        EXPECT_THROW((void)J2Origin(kUnit, cells, 8, 0, 1, 4), std::invalid_argument);
    }
    const std::array<Cell, 2> repeated{kCells[0], Cell{1, 2, 3, 0, 5, 6, 7, 4}};
    EXPECT_THROW((void)J2Origin(kUnit, repeated, 8, 0, 1, 4), std::invalid_argument);
    auto nodes = kUnit;
    nodes[6].z() = -1;
    EXPECT_THROW((void)J2Origin(nodes, kCells, 8, 0, 1, 4), std::invalid_argument);
    std::vector<Vec3> extra(kUnit.begin(), kUnit.end());
    extra.emplace_back(2, 1, 0);
    EXPECT_THROW((void)J2Origin(extra, kCells, 8, 0, 1, 4), std::invalid_argument);
}

TEST(J2Origin, TrialKeepsBothKineticTermsAllFourPotentialsAndSignedPreload)
{
    const J2Origin origin(kUnit, kCells, 8, 0, 1, 4);
    // The two potential differences are +3 and -1 eV. The replaced atoms lose 2 eV to heat.
    for (double work : {-0.5, 0.5})
    {
        const RemapEnergy energy{{-5, -8, -4, -3, work}, 6, 4};
        const auto start = origin.trial(kRest, energy, kCapacity, InitialFlow::Elastic);
        EXPECT_EQ(start.elastic, 0);
        EXPECT_EQ(start.stored, 0);
        EXPECT_EQ(start.dissipation, 0);
        EXPECT_EQ(start.projected_heat, 4 + work);
        EXPECT_EQ(start.heat, 4 + work);
        EXPECT_EQ(start.temperature, (4 + work) / 16);
    }
}

TEST(J2Origin, TrialLeavesAnElasticDilationInTheBathOfAllNodes)
{
    // With E = 8 and nu = 0 a dilation has q = 0 and U = 3 E e^2 / 2.
    const J2Origin origin(kUnit, kCells, 8, 0, 1. / 32, 4);
    Corners u{};
    for (int a = 0; a < 8; ++a)
        u[a] = Vec3{0x1p40, -0x1p41, 2} + kUnit[a] / 64;
    for (auto mode : {InitialFlow::Elastic, InitialFlow::Return})
    {
        const auto start = origin.trial(u, kEnergy, kCapacity, mode);
        EXPECT_NEAR(start.elastic, 3. / 1024, 1e-17);
        EXPECT_NEAR(start.stored, 3. / 1024, 1e-17);
        EXPECT_EQ(start.dissipation, 0);
        EXPECT_EQ(start.heat, start.projected_heat);
        EXPECT_NEAR(start.temperature, (1 - 3. / 1024) / 16, 1e-16);
    }
}

TEST(J2Origin, TrialReturnsOnceFromVirginStateAndKeepsYieldLossOutsideHeat)
{
    // e_xx = 1/128 gives q = 1/16 and alpha = (1/16 - 1/32)/(3*4 + 4) = 1/512.
    // In units of 2^-17 eV the elastic trial stores 32, the return stores 19 + 1,
    // dissipation takes 8 and only 4 are released into heat.
    auto nodes = kUnit;
    auto cells = kCells;
    const J2Origin origin(nodes, cells, 8, 0, 1. / 32, 4);
    nodes = {};
    cells = {};
    Corners u{};
    for (int a = 0; a < 8; ++a)
        u[a].x() = kUnit[a].x() / 128;
    EXPECT_THROW((void)origin.trial(u, kEnergy, kCapacity, InitialFlow::Elastic), std::invalid_argument);
    // A positive post-return heat cannot rescue a negative elastic projection.
    const RemapEnergy shortfall{{}, 30 * 0x1p-17, 0};
    EXPECT_THROW((void)origin.trial(u, shortfall, kCapacity, InitialFlow::Return), std::invalid_argument);
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        const auto start = origin.trial(u, kEnergy, kCapacity, InitialFlow::Return);
        ASSERT_EQ(start.cells.size(), 1u);
        for (const auto& point : start.cells[0].points)
            EXPECT_NEAR(point.history.alpha, 1. / 512, 1e-17);
        EXPECT_NEAR(start.elastic, 32 * 0x1p-17, 1e-18);
        EXPECT_NEAR(start.stored, 20 * 0x1p-17, 1e-18);
        EXPECT_NEAR(start.dissipation, 8 * 0x1p-17, 1e-18);
        EXPECT_NEAR(start.projected_heat, 1 - 32 * 0x1p-17, 1e-15);
        EXPECT_NEAR(start.heat, 1 - 28 * 0x1p-17, 1e-15);
        EXPECT_NEAR(start.temperature, (1 - 28 * 0x1p-17) / 16, 1e-16);
    }
}

TEST(J2Origin, TrialPreservesHeatForAnUnresolvedReleaseJustAboveYield)
{
    // For nu = 0 the elastic trial gives q = E e_xx. The overstress
    // E 2^-55 gives a positive release of about 2e-31 eV in this cube,
    // far below one ulp of the projected heat near 1e-6 eV.
    const J2Origin origin(kUnit, kCells, 1000, 0, 1000. / 128, 500);
    const double strain = (1 + 0x1p-48) / 128;
    Corners u{};
    for (int a = 0; a < 8; ++a)
        u[a].x() = kUnit[a].x() * strain;
    const RemapEnergy energy{{}, 500 * strain * strain + 1e-6, 0};
    const auto start = origin.trial(u, energy, kCapacity, InitialFlow::Return);
    EXPECT_GT(start.dissipation, 0.);
    EXPECT_NEAR(start.projected_heat, 1e-6, 1e-15);
    EXPECT_EQ(start.heat, start.projected_heat);
}

TEST(J2Origin, TrialAcceptsResolvedHeatOneUlpAboveTheFloor)
{
    // e_xx − sigma_y/E = 2^-35. With H = G = E/2 the heat release
    // is E (2^-35)^2 / 4. Subtracting the rounded energies can erase it.
    constexpr double young = 1.1;
    const J2Origin origin(kUnit, kCells, young, 0, young / 128, young / 2);
    Corners u{};
    for (int a = 0; a < 8; ++a)
        u[a].x() = kUnit[a].x() * (1 + 0x1p-28) / 128;
    const auto trial = origin.trial(u, kEnergy, kCapacity, InitialFlow::Return);
    const double heat = std::nextafter(1e-9, 1.);
    const RemapEnergy energy{{trial.elastic, 0, 0, 0, 0}, heat, 0};
    const auto start = origin.trial(u, energy, kCapacity, InitialFlow::Return);
    EXPECT_EQ(start.projected_heat, heat);
    EXPECT_GT(start.heat, heat);
    EXPECT_NEAR(start.heat, heat + young * 0x1p-72, 0x1p-81);
}

TEST(J2Origin, TrialIntegratesPlasticAndElasticPointsWithinTheSameBrick)
{
    // u_x = xy/128, hence q^2 = (y^2 + 3x^2/4)/256. Only the two low-x, low-y points stay elastic.
    const J2Origin origin(kUnit, kCells, 8, 0, 1. / 32, 4);
    Corners u{};
    u[2].x() = u[6].x() = 1. / 128;
    EXPECT_THROW((void)origin.trial(u, kEnergy, kCapacity, InitialFlow::Elastic), std::invalid_argument);
    const auto start = origin.trial(u, kEnergy, kCapacity, InitialFlow::Return);
    ASSERT_EQ(start.cells.size(), 1u);
    double drop = 0;
    double loss = 0;
    for (int q = 0; q < 8; ++q)
    {
        const double x = (1 + (q % 2 ? 1 : -1) / std::numbers::sqrt3) / 2;
        const double y = (1 + (q / 2 % 2 ? 1 : -1) / std::numbers::sqrt3) / 2;
        const double alpha = q % 4 == 0 ? 0 : (std::sqrt(y * y + 0.75 * x * x) / 16 - 1. / 32) / 16;
        EXPECT_NEAR(start.cells[0].points[q].history.alpha, alpha, 1e-17);
        drop += alpha * alpha;
        loss += alpha / 256;
    }
    // Integral of (4y^2 + 2x^2)/128^2 over the unit cube.
    EXPECT_NEAR(start.elastic, 1. / 8192, 1e-18);
    EXPECT_NEAR(start.dissipation, loss, 1e-18);
    EXPECT_NEAR(start.stored, 1. / 8192 - loss - drop, 1e-18);
    EXPECT_NEAR(start.heat, 1 - 1. / 8192 + drop, 1e-15);
}

TEST(J2Origin, TrialWeightsUnequalVolumesOnceInConnectivityOrder)
{
    // Two adjacent bricks, volumes 1 and 2. Only the larger brick has shear gamma_yx = 1/32.
    std::vector<Vec3> nodes(kUnit.begin(), kUnit.end());
    for (int a : {1, 2, 5, 6})
        nodes.push_back(kUnit[a] + Vec3{2, 0, 0});
    const std::array<Cell, 2> cells{Cell{1, 8, 9, 2, 5, 10, 11, 6}, kCells[0]};
    const J2Origin origin(nodes, cells, 8, 0, 10, 4);
    std::vector<Vec3> u(12, Vec3::zeros());
    for (int a = 8; a < 12; ++a)
        u[a].y() = 1. / 16;
    const std::vector<double> capacities(12, 0.5);
    const auto start = origin.trial(u, kEnergy, capacities, InitialFlow::Elastic);
    ASSERT_EQ(start.cells.size(), 2u);
    EXPECT_NEAR(start.cells[0].energy.elastic, 1. / 256, 1e-17);
    EXPECT_EQ(start.cells[1].energy.elastic, 0);
    EXPECT_NEAR(start.elastic, 1. / 256, 1e-17);
    EXPECT_NEAR(start.temperature, (1 - 1. / 256) / 6, 1e-16);
}

TEST(J2Origin, TrialRejectsHeatBelowTheAbsoluteOrFourPotentialResolutionLimit)
{
    const J2Origin origin(kUnit, kCells, 8, 0, 1, 4);
    auto heat = [&](double kinetic, double offset) {
        const RemapEnergy energy{{offset, offset, offset, offset, 0}, kinetic, 0};
        return origin.trial(kRest, energy, kCapacity, InitialFlow::Return).heat;
    };
    EXPECT_THROW((void)heat(1e-9, 0), std::invalid_argument);
    EXPECT_EQ(heat(std::nextafter(1e-9, 1.), 0), std::nextafter(1e-9, 1.));
    // 128 epsilon times 2^27 is 2^-18 for each potential, even when their signed sum is zero.
    EXPECT_THROW((void)heat(3.5 * 0x1p-18, 0x1p27), std::invalid_argument);
    EXPECT_EQ(heat(4.5 * 0x1p-18, 0x1p27), 4.5 * 0x1p-18);
}

TEST(J2Origin, TrialRejectsInvalidDataAndUnrepresentableTemperature)
{
    const J2Origin origin(kUnit, kCells, 8, 0, 1, 4);
    constexpr auto mode = InitialFlow::Return;
    EXPECT_THROW((void)origin.trial({}, kEnergy, kCapacity, mode), std::invalid_argument);
    EXPECT_THROW((void)origin.trial(kRest, kEnergy, {}, mode), std::invalid_argument);
    EXPECT_THROW((void)origin.trial(kRest, kEnergy, kCapacity, static_cast<InitialFlow>(-1)), std::invalid_argument);
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double bad : {-1., nan, inf})
    {
        const RemapEnergy atom{{10, 0, 0, 0, 0}, bad, 0};
        const RemapEnergy node{{}, 10, bad};
        EXPECT_THROW((void)origin.trial(kRest, atom, kCapacity, mode), std::invalid_argument);
        EXPECT_THROW((void)origin.trial(kRest, node, kCapacity, mode), std::invalid_argument);
    }
    for (auto field : {&RemapPotential::original, &RemapPotential::mapped, &RemapPotential::lower,
                       &RemapPotential::reference, &RemapPotential::preload_work})
    {
        auto bad = kEnergy;
        bad.potential.*field = nan;
        EXPECT_THROW((void)origin.trial(kRest, bad, kCapacity, mode), std::invalid_argument);
    }
    auto u = kRest;
    u[0].y() = inf;
    EXPECT_THROW((void)origin.trial(u, kEnergy, kCapacity, mode), std::invalid_argument);
    auto capacity = kCapacity;
    for (double bad : {-1., 0., nan, inf})
    {
        capacity[0] = bad;
        EXPECT_THROW((void)origin.trial(kRest, kEnergy, capacity, mode), std::invalid_argument);
    }
    capacity.fill(std::numeric_limits<double>::max());
    EXPECT_THROW((void)origin.trial(kRest, kEnergy, capacity, mode), std::invalid_argument);
    capacity.fill(std::numeric_limits<double>::denorm_min());
    EXPECT_THROW((void)origin.trial(kRest, kEnergy, capacity, mode), std::invalid_argument);
}

TEST(J2Origin, TrialSeparatesYieldReleaseAndSignedPreload)
{
    // Unit volume, nu = 0, E = 8. Lateral contraction is constrained so
    // q = 8 epsilon_xx and the energy density is 4 epsilon_xx^2 before plastic flow.
    const J2Origin origin(kUnit, kCells, 8, 0, 1. / 32, 4);
    Corners u{};
    for (int a = 0; a < 8; ++a)
        u[a].x() = kUnit[a].x() / 16;
    const double strain = 1. / 16;
    const double trial = 4 * strain * strain;
    const double alpha = (8 * strain - 1. / 32) / 16;
    const double release = 8 * alpha * alpha;
    for (double change : {-0.25, 0., 0.25})
    {
        const RemapEnergy energy{{0, 0, 0, 0, 0, change, Preload::Objective}, 1, 0};
        const auto start = origin.trial(u, energy, kCapacity, InitialFlow::Return);
        EXPECT_NEAR(start.elastic, trial, 1e-16);
        EXPECT_NEAR(start.stored, trial - release - alpha / 32, 1e-16);
        EXPECT_NEAR(start.dissipation, alpha / 32, 1e-17);
        EXPECT_NEAR(start.projected_heat, 1 - trial, 1e-15);
        EXPECT_NEAR(start.heat, 1 - trial + release - change, 1e-15);
        EXPECT_NEAR(start.temperature, (1 - trial + release - change) / 16, 1e-16);
        ASSERT_EQ(start.cells.size(), 1u);
        for (const auto& point : start.cells[0].points)
            EXPECT_NEAR(point.history.alpha, alpha, 1e-16);
    }
}

TEST(J2Origin, TrialRejectsDepletedIntermediateHeatEvenIfLaterTermsWouldRestoreIt)
{
    const J2Origin origin(kUnit, kCells, 8, 0, 1. / 32, 4);
    auto open = [&](double stretch, double kinetic, double change) {
        Corners u{};
        for (int a = 0; a < 8; ++a)
            u[a].x() = kUnit[a].x() * stretch;
        const RemapEnergy energy{{0, 0, 0, 0, 0, change, Preload::Objective}, kinetic, 0};
        return origin.trial(u, energy, kCapacity, InitialFlow::Return);
    };
    // Plastic release and a negative preload cannot rescue an empty initial reservoir.
    EXPECT_THROW((void)open(-1. / 16, 1. / 64, -1), std::invalid_argument);
    EXPECT_THROW((void)open(1. / 16, 1. / 64, -1), std::invalid_argument);
    EXPECT_THROW((void)open(0., 1., 1. - 0.5e-9), std::invalid_argument);
    // Each operand matters in the relative bound on the last subtraction.
    EXPECT_THROW((void)open(0., 0x1p27, 0x1p27 - 0x1p-18), std::invalid_argument);
    EXPECT_EQ(open(0., 0x1p27, 0x1p27 - 0x1p-16).heat, 0x1p-16);
    EXPECT_EQ(open(0., 1., 0.25).heat, .75);
}

TEST(J2Origin, TrialRejectsAmbiguousOrNonfinitePreload)
{
    const J2Origin origin(kUnit, kCells, 8, 0, 1, 4);
    auto energy = kEnergy;
    constexpr auto mode = InitialFlow::Return;
    energy.potential.geometric = .25;
    EXPECT_THROW((void)origin.trial(kRest, energy, kCapacity, mode), std::invalid_argument);
    energy.potential.rule = static_cast<Preload>(-1);
    EXPECT_THROW((void)origin.trial(kRest, energy, kCapacity, mode), std::invalid_argument);
    energy.potential.rule = Preload::Objective;
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        energy.potential.geometric = bad;
        EXPECT_THROW((void)origin.trial(kRest, energy, kCapacity, mode), std::invalid_argument);
    }
}

TEST(J2Origin, TrialRetainsSmallTermsWhenTheGeometricPreloadCancelsReferenceWork)
{
    const J2Origin origin(kUnit, kCells, 8, 0, 10, 4);
    const auto heat = [&](double kinetic, double work, double geometric) {
        const RemapEnergy energy{{0, 0, 0, 0, work, geometric, Preload::Objective}, kinetic, 0};
        return origin.trial(kRest, energy, kCapacity, InitialFlow::Return).heat;
    };
    // At rest the exact heat is kinetic + work - geometric. Equal preload
    // terms must cancel even when the spacing at 2 eV exceeds the heat increment.
    for (double value : {std::nextafter(1e-9, 0.), 1e-9})
        EXPECT_THROW((void)heat(value, 2., 2.), std::invalid_argument);
    const double above = std::nextafter(1e-9, 1.);
    EXPECT_EQ(heat(above, 2., 2.), above);
    // A half-ulp correction before subtracting a large geometric energy changes
    // which side of the heat floor the reservoir lies on.
    EXPECT_THROW((void)heat(0x1p13, -0x1p-41, 0x1p13 - 1100 * 0x1p-40), std::invalid_argument);
    const double geometric = 1 - 1e-9;
    EXPECT_EQ(heat(1, 0x1p-54, geometric), (1 - geometric) + 0x1p-54);
    EXPECT_EQ(heat(0x1p27, -0x1p-28, 0x1p27 - 0x1p-16), 0x1p-16 - 0x1p-28);
}

TEST(J2Origin, TrialChecksBothSidesOfTheHeatMidpointBeforeAndAfterPreload)
{
    const J2Origin origin(kUnit, kCells, 8, 0, 10, 4);
    // One ulp at the heat floor is 2^-82. The term 2^-96 distinguishes
    // opposite sides of the midpoint even if the long double sum rounds to it.
    for (const double work : {0., 2.})
    {
        const auto open = [&](double adjustment) {
            const RemapEnergy energy{{0x1p-83, adjustment, 0, 0, work, work, Preload::Objective}, 1e-9, 0};
            return origin.trial(kRest, energy, kCapacity, InitialFlow::Return);
        };
        EXPECT_THROW((void)open(0x1p-96), std::invalid_argument);
        EXPECT_EQ(open(-0x1p-96).heat, std::nextafter(1e-9, 1.));
        EXPECT_EQ(open(0).heat, std::nextafter(1e-9, 1.));
    }
}

} // namespace
