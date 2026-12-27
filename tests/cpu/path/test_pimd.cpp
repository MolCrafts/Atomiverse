/// @file tests/cpu/path/test_pimd.cpp
/// @brief Unit tests of `cpu::path::Pimd` (cpu/path/pimd.h): the free-particle
///        radius-of-gyration estimator after a short run on one particle.
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/pimd.h"

using namespace ATV;

namespace {

/// @brief One free particle at the origin.
cpu::Frame free_particle() {
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

} // namespace

TEST(Pimd, FreeParticleRg2AnalyticMatchesClosedForm) {
    cpu::path::Pimd pimd(4, 300.0, 0.25, 5, 1, 0.0);
    cpu::Frame f = free_particle();

    // Trigger ensure_built via short run so mass/spring set.
    pimd.run(f, 2);
    const double rg2_an = pimd.free_particle_rg2_analytic();
    EXPECT_GT(rg2_an, 0.0);
    EXPECT_TRUE(std::isfinite(rg2_an));

    // Direct formula check (P=4 classical free-polymer Rg²):
    const double hbar =
        units::UnitSystem::lj().planck_constant() / (2.0 * units::pi);
    const double beta =
        1.0 / (units::UnitSystem::lj().boltzmann_constant() * 300.0);
    const double m_eff = units::UnitSystem::lj().kinetic_energy.scale() * 1.0;
    const double P = 4.0;
    const double expect =
        hbar * hbar * beta / (4.0 * m_eff) * (1.0 - 1.0 / (P * P));
    EXPECT_NEAR(rg2_an, expect, 1e-12);
}

TEST(Pimd, RunMeasuresPositiveRadiusOfGyrationSq) {
    cpu::path::Pimd pimd(4, 300.0, 0.25, 5, 1, 0.0);
    cpu::Frame f = free_particle();

    pimd.run(f, 2);
    EXPECT_GT(pimd.radius_of_gyration_sq(), 0.0);
}

TEST(Pimd, ConstructorRejectsInvalidParameters) {
    EXPECT_THROW(cpu::path::Pimd(1), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, INFINITY), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, 1, NAN), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(cpu::path::Pimd(2, 1, 1, 1, 1, -1), std::invalid_argument);
}

TEST(Pimd, RunRejectsInvalidMassOrChangedFrame) {
    cpu::path::Pimd pimd;
    cpu::Frame empty, pair(2);
    EXPECT_THROW(pimd.run(empty, 1), std::invalid_argument);
    pair.span(kAtom_mass)[0] = 1;
    for (double mass : {0., -1., 2., std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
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

TEST(Pimd, SetLocalPileRejectsInvalidTimeOrCustomPrograms) {
    cpu::path::Pimd pimd;
    auto builder = [](cpu::md::MD&, int, void*) {};
    pimd.set_program_builder(builder);
    EXPECT_THROW(pimd.set_local_pile(1), std::invalid_argument);
    pimd.set_program_builder(nullptr);
    EXPECT_THROW(pimd.set_local_pile(0), std::invalid_argument);
    pimd.set_local_pile(1);
    EXPECT_THROW(pimd.set_program_builder(builder), std::invalid_argument);
    auto f = free_particle();
    pimd.run(f, 1);
    EXPECT_THROW(pimd.set_local_pile(2), std::logic_error);
}

TEST(Pimd, RunRejectsChangedPileStepOrSeed) {
    cpu::path::Pimd pimd(3, 1, .01);
    pimd.set_local_pile(.1);
    auto f = free_particle();
    pimd.run(f, 1);
    pimd.dt = .02;
    EXPECT_THROW(pimd.run(f, 1), std::invalid_argument);
    pimd.dt = .01;
    ++pimd.seed;
    EXPECT_THROW(pimd.run(f, 1), std::invalid_argument);
}

TEST(Pimd, RunPreservesPileTrajectoryAcrossBlockBoundaries) {
    auto whole = free_particle();
    auto split = whole;
    cpu::path::Pimd a(5, .75, .007, 3, 42), b(5, .75, .007, 1, 42);
    a.set_local_pile(.04);
    b.set_local_pile(.04);
    a.run(whole, 2);
    b.run(split, 1);
    b.run(split, 5);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        EXPECT_EQ(whole.span(key)[0], split.span(key)[0]);
    EXPECT_EQ(a.radius_of_gyration_sq(), b.radius_of_gyration_sq());
}
