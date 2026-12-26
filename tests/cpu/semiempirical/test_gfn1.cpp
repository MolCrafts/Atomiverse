/// @file tests/cpu/semiempirical/test_gfn1.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN1` (cpu/semiempirical/gfn1.h):
///        capability flags, the refusals of `launch()` (unsupported element,
///        open shell), its published energy and its analytic forces.
///        Pins live in regressions/semiempirical/gfn1-xtb and gfn1-xtb-forces;
///        table pins in basis_data/test_gfn1_tables.cpp.

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN1, ConstructorRejectsInvalidTemperature) {
    for (double t : {-1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((GFN1{0, 1, t}), std::invalid_argument);
}

TEST(GFN1, ConstructorStartsColdWithEmptyDiagnostics) {
    const GFN1 g;
    EXPECT_EQ(g.electronic_temperature, 0.);
    EXPECT_TRUE(g.last_occupations().empty());
    EXPECT_TRUE(g.last_charges().empty());
    EXPECT_EQ(g.last_electron_count(), 0.);
    EXPECT_EQ(g.last_entropy(), 0.);
    EXPECT_EQ(g.last_internal_energy(), 0.);
}

TEST(GFN1, ProvidesForceIsTrue) {
    GFN1 g;
    EXPECT_TRUE(g.provides_force());
}

TEST(GFN1, ProvidesEnergyIsTrue) {
    GFN1 g;
    EXPECT_TRUE(g.provides_energy());
}

TEST(GFN1, LaunchRejectsUnsupportedElement) {
    GFN1 g;
    qm::expect_launch_rejects_fluorine(g, {"Z=9", "H/C/N/O"});
}

TEST(GFN1, LaunchRejectsOpenShell) {
    auto f = qm::make_h2();
    cpu::Context ctx;
    GFN1 g{/*charge=*/0, /*multiplicity=*/3};
    g.build({ctx, f});
    EXPECT_THROW(g.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(GFN1, LaunchPublishesFiniteNegativeEnergy) {
    {
        auto f = qm::make_h2();
        cpu::Context ctx;
        GFN1 g;
        g.build({ctx, f});
        g.launch({ctx, f, 0, 0});
        EXPECT_TRUE(std::isfinite(g.last_energy()));
        EXPECT_LT(g.last_energy(), 0.0);
        EXPECT_NEAR(f.meta.get(kEnergy), g.last_energy(), 1e-12);
    }
    {
        auto f = qm::make_ch4();
        cpu::Context ctx;
        GFN1 g;
        g.build({ctx, f});
        g.launch({ctx, f, 0, 0});
        EXPECT_TRUE(std::isfinite(g.last_energy()));
        EXPECT_LT(g.last_energy(), 0.0);
    }
}

TEST(GFN1, LaunchForceMatchesCentralFiniteDifference) {
    qm::expect_force_matches_central_fd<GFN1>(qm::make_water, 1e-4, 3e-5);
}

TEST(GFN1, LaunchForceSumsToZero) {
    qm::expect_net_force_zero<GFN1>(qm::make_water);
}

TEST(GFN1, LaunchRejectsElectronCountsOutsideBasis) {
    auto f = qm::make_h2();
    cpu::Context ctx;
    for (int charge : {4, -8}) {
        GFN1 g(charge);
        g.build({ctx, f});
        EXPECT_THROW(g.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
}

TEST(GFN1, LaunchReusesThermalStorageAndRefreshesGeometry) {
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN1 g(0, 1, 10000);
    g.with_forces = true;
    g.build({ctx, f});
    g.launch({ctx, f, 0, 0});
    const auto* occupations = g.last_occupations().data();
    const auto* charges = g.last_charges().data();
    const auto initial = g.last_energy();
    StorageReal* x = f.span(kAtom_x);
    auto saved = x[1];
    x[1] += 0.1;
    g.launch({ctx, f, 0, 1});
    EXPECT_EQ(occupations, g.last_occupations().data());
    EXPECT_EQ(charges, g.last_charges().data());
    EXPECT_NE(g.last_energy(), initial);
    x[1] = saved;
    g.launch({ctx, f, 0, 2});
    EXPECT_NEAR(g.last_energy(), initial, 1e-12);
    EXPECT_NEAR(g.last_electron_count(), 8., 1e-11);
    g.destroy({ctx, f});
}
