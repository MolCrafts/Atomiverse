/// @file tests/cpu/path/test_pimd.cpp
/// @brief Unit tests of `cpu::path::Pimd` (cpu/path/pimd.h): the free-particle
///        radius-of-gyration estimator after a short run on one particle.
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/pimd.h"

using namespace ATV;

namespace
{

/// @brief One free particle at the origin.
cpu::Frame free_particle()
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

} // namespace

TEST(Pimd, FreeParticleRg2AnalyticMatchesClosedForm)
{
    cpu::path::Pimd pimd(4, 300.0, 0.25, 5, 1, 0.0);
    cpu::Frame f = free_particle();

    // Trigger ensure_built via short run so mass/spring set.
    pimd.run(f, 2);
    const double rg2_an = pimd.free_particle_rg2_analytic();
    EXPECT_GT(rg2_an, 0.0);
    EXPECT_TRUE(std::isfinite(rg2_an));

    // Direct formula check (P=4 classical free-polymer Rg²):
    const double hbar = units::UnitSystem::lj().planck_constant() / (2.0 * units::pi);
    const double beta = 1.0 / (units::UnitSystem::lj().boltzmann_constant() * 300.0);
    const double m_eff = units::UnitSystem::lj().kinetic_energy.scale() * 1.0;
    const double P = 4.0;
    const double expect = hbar * hbar * beta / (4.0 * m_eff) * (1.0 - 1.0 / (P * P));
    EXPECT_NEAR(rg2_an, expect, 1e-12);
}

TEST(Pimd, RunMeasuresPositiveRadiusOfGyrationSq)
{
    cpu::path::Pimd pimd(4, 300.0, 0.25, 5, 1, 0.0);
    cpu::Frame f = free_particle();

    pimd.run(f, 2);
    EXPECT_GT(pimd.radius_of_gyration_sq(), 0.0);
}

// Without a thermostat the normal modes are advanced in closed form, so 2^33
// blocks of a short step are one block of the step 2^33 times as long.
TEST(Pimd, RunCountsMoreBlocksThanAnIntHolds)
{
    constexpr BigInt blocks = BigInt{1} << 33;
    cpu::path::Pimd many(4, 300.0, std::ldexp(0.25, -33), 5, 1, 0.0);
    cpu::path::Pimd one(4, 300.0, 0.25, 5, 1, 0.0);
    cpu::Frame f = free_particle();
    cpu::Frame g = free_particle();
    many.run(f, blocks);
    one.run(g, 1);
    EXPECT_EQ(many.radius_of_gyration_sq(), one.radius_of_gyration_sq());
    EXPECT_EQ(f.span(kAtom_x)[0], g.span(kAtom_x)[0]);
}

TEST(Pimd, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(cpu::path::Pimd(1), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, INFINITY), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, 1, NAN), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, 1, 1, 1, 1, -1), std::invalid_argument);
}

TEST(Pimd, RunRejectsInvalidMassOrChangedFrame)
{
    cpu::path::Pimd pimd;
    cpu::Frame empty;
    cpu::Frame pair(2);
    EXPECT_THROW(pimd.run(empty, 1), std::invalid_argument);
    pair.span(kAtom_mass)[0] = 1;
    for (double mass : {0., -1., 2., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        pair.span(kAtom_mass)[1] = mass;
        EXPECT_THROW(pimd.run(pair, 1), std::invalid_argument);
    }
    auto f = free_particle();
    pimd.run(f, 1);
    auto other = f;
    EXPECT_THROW(pimd.run(other, 1), std::invalid_argument);
    f.span(kAtom_tag)[0]++;
    EXPECT_THROW(pimd.run(f, 1), std::invalid_argument);
}

TEST(Pimd, SetLocalPileRejectsInvalidTimeAndLateCalls)
{
    cpu::path::Pimd pimd;
    EXPECT_THROW(pimd.set_local_pile(0), std::invalid_argument);
    pimd.set_local_pile(1);
    auto f = free_particle();
    pimd.run(f, 1);
    EXPECT_THROW(pimd.set_local_pile(2), std::logic_error);
}

TEST(Pimd, SetUnitsRejectsLateCalls)
{
    cpu::path::Pimd pimd(3, 1, .01);
    auto f = free_particle();
    pimd.run(f, 1);
    EXPECT_THROW(pimd.set_units("metal"), std::logic_error);
}

TEST(Pimd, RunPreservesPileTrajectoryAcrossBlockBoundaries)
{
    auto whole = free_particle();
    auto split = whole;
    cpu::path::Pimd a(5, .75, .007, 3, 42);
    cpu::path::Pimd b(5, .75, .007, 1, 42);
    a.set_local_pile(.04);
    b.set_local_pile(.04);
    a.run(whole, 2);
    b.run(split, 1);
    b.run(split, 5);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        EXPECT_EQ(whole.span(key)[0], split.span(key)[0]);
    EXPECT_EQ(a.radius_of_gyration_sq(), b.radius_of_gyration_sq());
}
