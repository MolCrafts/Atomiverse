/// @file tests/cpu/semiempirical/test_gfn1.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN1` (cpu/semiempirical/gfn1.h):
///        capability flags, the refusals of `launch()` (unsupported element,
///        incompatible spin), its published energy and its analytic forces.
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

#include "../../../src/cpu/semiempirical/gfn1_geometry.h"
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

TEST(GFN1, LaunchRejectsIncompatibleSpin) {
    auto f = qm::make_h2();
    cpu::Context ctx;
    // H2 has four spatial orbitals. Seven electrons cannot form a quartet.
    for (auto [charge, mult] :
         {std::pair{0, -1}, {0, 0}, {0, 2}, {0, 5}, {-5, 4}, {1, 1}}) {
        GFN1 g(charge, mult);
        g.build({ctx, f});
        EXPECT_THROW(g.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
    GFN1 thermal(0, 3, 0.1001);
    thermal.build({ctx, f});
    EXPECT_THROW(thermal.launch({ctx, f, 0, 0}), std::invalid_argument);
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

TEST(Gfn1, UpdateGeometryRefreshesMatricesInPlace) {
    auto f = qm::make_water();
    cpu::semiempirical::internal::Gfn1System sys;
    const int* z = f.span(kAtom_atomic_number);
    cpu::semiempirical::internal::prepare_basis(sys, z, f.nlocal(), 0, 1);
    StorageReal* x = f.span(kAtom_x);
    const auto saved = x[1];
    const auto* overlap = sys.S.data();
    const auto* hamiltonian = sys.H0.data();
    const auto* gamma = sys.gamma.data();
    const int h = sys.atom_sh0[1];
    const int ao = sys.sh[h].ao0;
    auto refresh = [&] {
        cpu::semiempirical::internal::update_geometry(sys, x, f.span(kAtom_y),
                                                      f.span(kAtom_z), z, 1.);
        EXPECT_EQ(overlap, sys.S.data());
        EXPECT_EQ(hamiltonian, sys.H0.data());
        EXPECT_EQ(gamma, sys.gamma.data());
        return std::array{sys.S(0, ao), sys.H0(0, ao), sys.gamma[h]};
    };
    const auto initial = refresh();
    x[1] += 0.1;
    const auto displaced = refresh();
    x[1] = saved;
    const auto restored = refresh();
    for (std::size_t i = 0; i < initial.size(); ++i) {
        EXPECT_NE(displaced[i], initial[i]);
        EXPECT_NEAR(restored[i], initial[i], 1e-12);
    }
}

TEST(Gfn1, UpdateGeometryLimitsCoordinationButRetainsCoulombTail) {
    namespace detail = cpu::semiempirical::internal;
    detail::Gfn1System sys;
    const int z[] = {1, 1};
    StorageReal x[] = {0, 13};
    const StorageReal zero[] = {0, 0};
    detail::prepare_basis(sys, z, 2, 0, 3);
    detail::update_geometry(sys, x, zero, zero, z, 1.);
    EXPECT_GT(sys.cn[0], 0);
    x[1] = 14;
    detail::update_geometry(sys, x, zero, zero, z, 1.);
    EXPECT_EQ(sys.cn[0], 0);
    EXPECT_EQ(sys.cn[1], 0);
    EXPECT_GT(sys.gamma[sys.atom_sh0[1]], 0);
}
