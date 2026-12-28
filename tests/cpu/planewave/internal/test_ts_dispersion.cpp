#include "atomiverse/cpu/planewave/internal/ts_dispersion.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include <gtest/gtest.h>
#include <numbers>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace
{
NcPotentialData constant_density()
{
    NcPotentialData nc;
    nc.atomic_number = 14;
    for (int i = 0; i <= 20; ++i)
    {
        const double r = i * 0.25;
        nc.r.push_back(r);
        nc.rab.push_back(0.25);
        nc.rho_atom.push_back(4 * std::numbers::pi * r * r);
    }
    return nc;
}
} // namespace

TEST(TsRadial, CutoffBoxWrapsSitesAndCoversTheSphere)
{
    constexpr double bohr = cpu::pw::rounded_units::angstrom_to_bohr;
    const TsRadial profile(constant_density());
    const auto cell = cpu::Box::cubic(1);
    const int dims[] = {8, 7, 6};
    const auto box = profile.cutoff_box(cell, Vec3{-0.25, 1, 0.5} * cpu::pw::rounded_units::angstrom_to_bohr, dims);
    EXPECT_DOUBLE_EQ(box.pos[0], 0.75);
    EXPECT_DOUBLE_EQ(box.pos[1], 0);
    for (int k = 0; k < 3; ++k)
        EXPECT_EQ(box.lo[k], int(std::ceil((box.pos[k] - profile.cutoff / bohr) * dims[k])));
    // The sphere is wider than the cell: every image of the site is met.
    for (int k = 0; k < 3; ++k)
        EXPECT_EQ(box.lo[k] + box.width[k] - 1, int(std::floor((box.pos[k] + profile.cutoff / bohr) * dims[k])));
}

TEST(TsRadial, ConstructorRejectsMissingDensity)
{
    auto nc = constant_density();
    nc.rho_atom.clear();
    EXPECT_THROW((TsRadial{nc}), std::invalid_argument);
}
TEST(TsRadial, ConstructorRetainsFirstOddPrefix)
{
    auto nc = constant_density();
    nc.rho_atom.resize(31, 0);
    for (int i = 21; i <= 30; ++i)
    {
        nc.r.push_back(i * 0.25);
        nc.rab.push_back(0.25);
    }
    const TsRadial radial(nc);
    EXPECT_DOUBLE_EQ(radial.cutoff, 5.5);
}
TEST(TsRadial, SampleInterpolatesInsideSupport)
{
    const TsRadial radial(constant_density());
    EXPECT_NEAR(radial.sample(1.234).rho, 1, 1e-12);
    EXPECT_NEAR(radial.sample(0).slope, 0, 1e-12);
    EXPECT_EQ(radial.sample(5.1).rho, 0);
}

TEST(TsDispersion, EvaluateIncludesSelfImagesAndSkewOverlap)
{
    cpu::Frame frame(2);
    Mat3 h{};
    for (int i = 0; i < 3; ++i)
        h(i, i) = 4;
    h(0, 1) = 1;
    frame.box.set_cell(h);
    PWSetup setup;
    setup.gv0.nx = setup.gv0.ny = setup.gv0.nz = 2;
    setup.ions.species.push_back(std::make_shared<NcPotentialData>(constant_density()));
    setup.ions.atom_species = {0, 0};
    setup.ions.vol_bohr = 512;
    setup.ions.positions = {{0.5, 2, 0}, {0.75, 3, 0}};
    TsDispersion ts(frame, setup, 1e-6);
    std::vector<AccReal> density(8, 1. / 512);
    cpu::pw::PWResult result;
    ts.evaluate(density, result);
    // Only the grid point at the origin carries weight, and each free atom
    // has unit density out to its cutoff: count every image of both sites.
    const double cutoff = TsRadial(*setup.ions.species[0]).cutoff;
    const Mat3 cell = h * cpu::pw::rounded_units::angstrom_to_bohr;
    double moment[2] = {};
    double images_in_reach = 0;
    for (int a = 0; a < 2; ++a)
    {
        for (int x = -3; x <= 3; ++x)
        {
            for (int y = -3; y <= 3; ++y)
            {
                for (int z = -3; z <= 3; ++z)
                {
                    const double r =
                        (setup.ions.positions[a] +
                         cell * Vec3{static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)})
                            .norm();
                    if (r <= cutoff)
                    {
                        moment[a] += r * r * r;
                        ++images_in_reach;
                    }
                }
            }
        }
    }
    for (int a = 0; a < 2; ++a)
        EXPECT_NEAR(result.ts_volumes[a], moment[a] / images_in_reach, 1e-11);
    EXPECT_LT(result.ts_energy_ha, 0);
    // A single site with a density spike at the origin isolates the
    // volume response. The first self-image shell has 3, 6 and 4 pairs
    // at distances L, sqrt(2)L and sqrt(3)L. Damping is saturated.
    cpu::Frame single(1);
    single.box.set_cell(Mat3::cubic(8 / cpu::pw::rounded_units::angstrom_to_bohr));
    setup.ions.positions = {{1, 0, 0}};
    setup.ions.atom_species = {0};
    TsDispersion images(single, setup, 1);
    density.assign(8, 0);
    density[0] = 1. / 512;
    images.evaluate(density, result);
    const double v = 1 / TsRadial(*setup.ions.species[0]).free_volume;
    const double e = -305 * v * v * (3 + 6. / 8 + 4. / 27) / std::pow(8, 6);
    EXPECT_NEAR(result.ts_energy_ha, e, std::abs(e) * 1e-12);
    // The images alone give W_xx = 2E, a third of the trace 6E of r^-6.
    // V=r^3, dE/dV=2E/V. The full response mesh carries 1/8
    // of the weight of the reduced volume mesh.
    EXPECT_NEAR(images.term().forces_ha_bohr[0][0], -6 * e / 8, std::abs(e) * 1e-12);
    EXPECT_NEAR(images.term().virial_ha[0], 2 * e - 6 * e / 8, std::abs(e) * 1e-12);
    density.assign(8, 0);
    EXPECT_THROW(ts.evaluate(density, result), std::domain_error);
}

namespace
{
/// One model crystal: silicon free atoms with a smooth density, evaluated in
/// `copies`^3 cells of a skew lattice stretched by `strain` along x.
struct Crystal
{
    double energy;
    std::array<double, 6> virial;
    std::vector<std::array<double, 3>> forces;
};
Crystal crystal(int copies, int grid, double strain = 0)
{
    constexpr double bohr = cpu::pw::rounded_units::angstrom_to_bohr;
    auto nc = std::make_shared<NcPotentialData>();
    nc->atomic_number = 14;
    for (int i = 0; i <= 400; ++i)
    {
        const double r = i * 0.025;
        nc->r.push_back(r);
        nc->rab.push_back(0.025);
        nc->rho_atom.push_back(4 * std::numbers::pi * r * r * std::exp(-1.5 * r));
    }
    Mat3 h{};
    h(0, 0) = 6 * (1 + strain);
    h(0, 1) = 1 * (1 + strain);
    h(1, 1) = 7;
    h(2, 2) = 6.5;
    const Vec3 basis[] = {{0.1, 0.2, 0.3}, {0.45, 0.6, 0.5}};
    PWSetup setup;
    setup.ions.species.push_back(nc);
    for (int x = 0; x < copies; ++x)
    {
        for (int y = 0; y < copies; ++y)
        {
            for (int z = 0; z < copies; ++z)
            {
                for (const auto& site : basis)
                {
                    setup.ions.positions.push_back(
                        h * (site + Vec3{static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)}));
                    setup.ions.atom_species.push_back(0);
                }
            }
        }
    }
    cpu::Frame frame(static_cast<int>(setup.ions.positions.size()));
    frame.box.set_cell(h * (copies / bohr));
    const int n = grid * copies;
    setup.gv0.nx = setup.gv0.ny = setup.gv0.nz = n;
    setup.ions.vol_bohr = frame.box.volume() * bohr * bohr * bohr;
    std::vector<AccReal> density(static_cast<std::size_t>(n) * n * n);
    for (int g = 0; g < static_cast<int>(density.size()); ++g)
    {
        const double x = static_cast<double>(g % n) / grid;
        const double y = static_cast<double>(g / n % n) / grid;
        density[g] =
            0.01 / (1 + strain) *
            (1.5 + std::cos(2 * std::numbers::pi * (x - 0.2)) + 0.3 * std::sin(2 * std::numbers::pi * (y + x)));
    }
    TsDispersion ts(frame, setup, 1e-9);
    cpu::pw::PWResult result;
    ts.evaluate(density, result);
    return {result.ts_energy_ha, ts.term().virial_ha, ts.term().forces_ha_bohr};
}
} // namespace

TEST(TsDispersion, EnergyOfASmallCellEqualsThatOfItsSupercell)
{
    const auto one = crystal(1, 8);
    const auto eight = crystal(2, 8);
    EXPECT_NEAR(eight.energy, 8 * one.energy, 1e-5 * std::abs(one.energy) * 8);
    for (int k = 0; k < 3; ++k)
        EXPECT_NEAR(eight.forces[0][k], one.forces[0][k], 1e-5 * std::abs(one.energy));
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(eight.virial[k], 8 * one.virial[k], 1e-5 * std::abs(one.energy) * 8);
}

TEST(TsDispersion, VirialIsTheStrainDerivativeOfTheEnergy)
{
    constexpr double step = 1e-5;
    const double slope = (crystal(1, 32, step).energy - crystal(1, 32, -step).energy) / (2 * step);
    const auto at = crystal(1, 32);
    EXPECT_NEAR(at.virial[0], -slope, 1e-4 * std::abs(slope));
}
