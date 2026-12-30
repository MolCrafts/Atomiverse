#include "atomiverse/cpu/planewave/internal/ts_dispersion.h"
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
    constexpr double bohr = ATV::units::kAngstromInBohr;
    const TsRadial profile(constant_density());
    const auto cell = cpu::Box::cubic(1);
    const int dims[] = {8, 7, 6};
    const auto box = profile.cutoff_box(cell, Vec3{-0.25, 1, 0.5} * ATV::units::kAngstromInBohr, dims);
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
    const Mat3 cell = h * ATV::units::kAngstromInBohr;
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
    single.box.set_cell(Mat3::cubic(8 / ATV::units::kAngstromInBohr));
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

TEST(TsDispersion, StepSharesTheValencePotentialAndSubtractsItsBandIntegral)
{
    // Single Si in a 12 Bohr cube. Only the four points on the x axis
    // lie inside the 5 Bohr support, so q = r^3 there and zero elsewhere.
    cpu::Frame frame(1);
    frame.box.set_cell(Mat3::cubic(12 / units::kAngstromInBohr));
    PWSetup setup;
    setup.ions.species.push_back(std::make_shared<NcPotentialData>(constant_density()));
    setup.ions.positions = {{1.25, 0, 0}};
    setup.ions.atom_species = {0};
    setup.ions.vol_bohr = 1728;
    setup.gv0.nx = 4;
    setup.gv0.ny = setup.gv0.nz = 2;
    setup.gv0.h = {0, 1, -1};
    setup.gv0.k = setup.gv0.l = {0, 0, 0};
    setup.V_loc_G = {0.25, 0., 0.};
    PWWorkspace ws;
    ws.omega = setup.ions.vol_bohr;
    ws.fft = std::make_unique<FFTPlan3D>(4, 2, 2);
    ws.nr = ws.fft->nr();
    ws.nc = ws.fft->nc();
    ws.n_g = 3;
    ws.ts_local_G.resize(3);
    ws.V_loc_G = setup.V_loc_G;
    ws.nspin = 2;
    // n = (1 + sin(2 pi x/L)/2) / Omega. Even sites see no sine.
    using C = std::complex<AccReal>;
    const auto n = 1 / ws.omega;
    ws.rho_G = decltype(ws.rho_G){C(n), C(0, -n / 4), C(0, n / 4)};
    const std::array<C, 3> core{C(n), C(0), C(0)};
    ws.core_G = core;
    TsDispersion ts(frame, setup, 1);
    cpu::pw::PWResult result;
    const double q[] = {std::pow(1.25, 3), std::pow(1.75, 3), std::pow(4.75, 3), std::pow(4.25, 3)};
    const double volume = (q[0] + q[2]) / 2;
    // Saturated first shell as above, with dE/dV = 2E/V.
    const double ratio = volume / TsRadial(*setup.ions.species[0]).free_volume;
    const double e = -305 * ratio * ratio * (3 + 6. / 8 + 4. / 27) / std::pow(12, 6);
    const double scale = 2 * e / volume / ws.nr;
    const double integral = scale * (q[0] + 1.5 * q[1] + q[2] + 0.5 * q[3]);
    const C u1 = scale * C(q[0] - q[2], q[3] - q[1]);
    for (int sweep = 0; sweep < 2; ++sweep)
    {
        EXPECT_NEAR(ts.step(setup, ws, result), e - integral, std::abs(e) * 1e-12);
        EXPECT_NEAR(result.ts_volumes.at(0), volume, 1e-12);
        EXPECT_DOUBLE_EQ(setup.V_loc_G[0].real(), 0.25);
        EXPECT_DOUBLE_EQ(ws.V_loc_G[0].real(), 0.25 + scale * (q[0] + q[1] + q[2] + q[3]));
        EXPECT_NEAR(std::abs(ws.V_loc_G[1] - u1), 0, std::abs(u1) * 1e-12);
        EXPECT_NEAR(std::abs(ws.V_loc_G[2] - std::conj(u1)), 0, std::abs(u1) * 1e-12);
    }
}

namespace
{
/// One model crystal: silicon free atoms with a smooth density, evaluated in
/// `copies` cells, in a row along the first vector, of a skew lattice stretched by `strain` along x.
struct Crystal
{
    double energy;
    std::array<double, 6> virial;
    std::vector<std::array<double, 3>> forces;
};
Crystal crystal(int copies, int grid, double strain = 0)
{
    constexpr double bohr = ATV::units::kAngstromInBohr;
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
    for (int copy = 0; copy < copies; ++copy)
    {
        for (const auto& site : basis)
        {
            setup.ions.positions.push_back(h * (site + Vec3{static_cast<double>(copy), 0.0, 0.0}));
            setup.ions.atom_species.push_back(0);
        }
    }
    cpu::Frame frame(static_cast<int>(setup.ions.positions.size()));
    Mat3 cell = h * (1 / bohr);
    cell(0, 0) *= copies; // the first vector lies on x
    frame.box.set_cell(cell);
    const int nx = grid * copies;
    setup.gv0.nx = nx;
    setup.gv0.ny = setup.gv0.nz = grid;
    setup.ions.vol_bohr = frame.box.volume() * bohr * bohr * bohr;
    std::vector<AccReal> density(static_cast<std::size_t>(nx) * grid * grid);
    for (int g = 0; g < static_cast<int>(density.size()); ++g)
    {
        const double x = static_cast<double>(g % nx) / grid;
        const double y = static_cast<double>(g / nx % grid) / grid;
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
    const auto two = crystal(2, 8);
    EXPECT_NEAR(two.energy, 2 * one.energy, 1e-5 * std::abs(one.energy) * 2);
    for (int k = 0; k < 3; ++k)
        EXPECT_NEAR(two.forces[0][k], one.forces[0][k], 1e-5 * std::abs(one.energy));
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(two.virial[k], 2 * one.virial[k], 1e-5 * std::abs(one.energy) * 2);
}

TEST(TsDispersion, VirialIsTheStrainDerivativeOfTheEnergy)
{
    constexpr double step = 1e-5;
    const double slope = (crystal(1, 32, step).energy - crystal(1, 32, -step).energy) / (2 * step);
    const auto at = crystal(1, 32);
    EXPECT_NEAR(at.virial[0], -slope, 1e-4 * std::abs(slope));
}
