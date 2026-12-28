#include "atomiverse/cpu/planewave/internal/ts_dispersion.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include <gtest/gtest.h>
#include <numbers>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace {
NcPotentialData constant_density() {
    NcPotentialData nc;
    nc.atomic_number = 14;
    for (int i = 0; i <= 20; ++i) {
        const double r = i * 0.25;
        nc.r.push_back(r);
        nc.rab.push_back(0.25);
        nc.rho_atom.push_back(4 * std::numbers::pi * r * r);
    }
    return nc;
}
} // namespace

TEST(TsRadial, CutoffBoxWrapsSitesAndCountsPeriodicFacesOnce) {
    const TsRadial profile(constant_density());
    const auto cell = cpu::Box::cubic(1);
    const int dims[] = {8, 7, 6};
    const auto box = profile.cutoff_box(
        cell, Vec3{-0.25, 1, 0.5} * cpu::pw::rounded_units::angstrom_to_bohr,
        dims);
    EXPECT_DOUBLE_EQ(box.pos[0], 0.75);
    EXPECT_DOUBLE_EQ(box.pos[1], 0);
    EXPECT_EQ(box.lo[0], 2);
    EXPECT_EQ(box.lo[1], -3);
    for (int k = 0; k < 3; ++k)
        EXPECT_EQ(box.width[k], dims[k]);
}

TEST(TsRadial, ConstructorRejectsMissingDensity) {
    auto nc = constant_density();
    nc.rho_atom.clear();
    EXPECT_THROW((TsRadial{nc}), std::invalid_argument);
}
TEST(TsRadial, ConstructorRetainsFirstOddPrefix) {
    auto nc = constant_density();
    nc.rho_atom.resize(31, 0);
    for (int i = 21; i <= 30; ++i) {
        nc.r.push_back(i * 0.25);
        nc.rab.push_back(0.25);
    }
    const TsRadial radial(nc);
    EXPECT_DOUBLE_EQ(radial.cutoff, 5.5);
}
TEST(TsRadial, SampleInterpolatesInsideSupport) {
    const TsRadial radial(constant_density());
    EXPECT_NEAR(radial.sample(1.234).rho, 1, 1e-12);
    EXPECT_NEAR(radial.sample(0).slope, 0, 1e-12);
    EXPECT_EQ(radial.sample(5.1).rho, 0);
}

TEST(TsDispersion, EvaluateIncludesSelfImagesAndSkewOverlap) {
    cpu::Frame frame(2);
    Mat3 h{};
    for (int i = 0; i < 3; ++i)
        h(i, i) = 4;
    h(0, 1) = 1;
    frame.box.set_cell(h);
    PWSetup setup;
    setup.gv0.nx = setup.gv0.ny = setup.gv0.nz = 2;
    setup.ions.species.push_back(
        std::make_shared<NcPotentialData>(constant_density()));
    setup.ions.atom_species = {0, 0};
    setup.ions.vol_bohr = 512;
    setup.ions.positions = {{0.5, 2, 0}, {0.75, 3, 0}};
    TsDispersion ts(frame, setup, 1e-6);
    std::vector<AccReal> density(8, 1. / 512);
    cpu::pw::PWResult result;
    ts.evaluate(density, result);
    const double r = std::sqrt(4.25);
    EXPECT_NEAR(result.ts_volumes[0], r * r * r / 2, 1e-11);
    EXPECT_NEAR(result.ts_volumes[1], 1.6875 * r * r * r, 1e-11);
    EXPECT_LT(result.ts_energy_ha, 0);
    // A single site with a density spike at the origin isolates the
    // volume response. The first self-image shell has 3, 6 and 4 pairs
    // at distances L, sqrt(2)L and sqrt(3)L. Damping is saturated.
    cpu::Frame single(1);
    single.box.set_cell(
        Mat3::cubic(8 / cpu::pw::rounded_units::angstrom_to_bohr));
    setup.ions.positions = {{1, 0, 0}};
    setup.ions.atom_species = {0};
    TsDispersion images(single, setup, 1);
    density.assign(8, 0);
    density[0] = 1. / 512;
    images.evaluate(density, result);
    const double v = 1 / TsRadial(*setup.ions.species[0]).free_volume;
    const double e = -305 * v * v * (3 + 6. / 8 + 4. / 27) / std::pow(8, 6);
    EXPECT_NEAR(result.ts_energy_ha, e, std::abs(e) * 1e-12);
    // V=r^3, dE/dV=2E/V. The full response mesh carries 1/8
    // of the weight of the reduced volume mesh.
    EXPECT_NEAR(images.term.forces_ha_bohr[0][0], -6 * e / 8,
                std::abs(e) * 1e-12);
    EXPECT_NEAR(images.term.virial_ha[0], -6 * e / 8, std::abs(e) * 1e-12);
    density.assign(8, 0);
    EXPECT_THROW(ts.evaluate(density, result), std::domain_error);
}
