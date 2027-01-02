/// @file tests/cpu/semiempirical/test_gfn2_cpcmx.cpp
/// @brief GFN2 CPCM-X solution energies and charges in water.

#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

// xtb 6.8.0 with CPCM-X 1.1.0, coordinates below in Angstrom.
// --gfn 2 --etemp 0 --acc 0.01 --norestart --chrg Q, with and without --cpcmx water.
// Gas TOTAL ENERGY, conductor SUMMARY total energy, final TOTAL ENERGY [Eh]
// and final charges file [e]. SCC limits 1e-8 Eh and 2e-7 e. Absolute
// comparison limits 1e-4 eV and 1e-4 e include surface and SCC convergence.
TEST(GFN2, CalcEnergyCpcmxWater)
{
    auto frame = qm::make_water();
    frame.span(kAtom_x)[1] = 0.9572;
    frame.span(kAtom_x)[2] = -0.2399872;
    frame.span(kAtom_y)[2] = 0.927297;
    GFN2 method;
    method.set_solvation(CPCMX{"water"});
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_gas_energy(), -5.070371682489 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_screened_energy(), -5.079980851290 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_energy(), -5.078300138342 * units::kHartreeInEv, 1e-4);
    ASSERT_EQ(method.last_charges().size(), 3u);
    EXPECT_NEAR(method.last_charges()[0], -0.56356745, 1e-4);
    EXPECT_NEAR(method.last_charges()[1], 0.28180010, 1e-4);
    EXPECT_NEAR(method.last_charges()[2], 0.28176735, 1e-4);
}

TEST(GFN2, CalcEnergyCpcmxAmmonium)
{
    auto frame = qm::make_ch4();
    frame.span(kAtom_atomic_number)[0] = 7;
    for (int i = 1; i < 5; ++i)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = std::copysign(0.59, frame.span(key)[i]);
    }
    GFN2 method(1);
    method.set_solvation(CPCMX{"water"});
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_gas_energy(), -4.494698241030 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_screened_energy(), -4.626901356604 * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_energy(), -4.627023351236 * units::kHartreeInEv, 1e-4);
    ASSERT_EQ(method.last_charges().size(), 5u);
    EXPECT_NEAR(method.last_charges()[0], -0.22389387, 1e-4);
    for (std::size_t i = 1; i < 5; ++i)
        EXPECT_NEAR(method.last_charges()[i], 0.30597347, 1e-4);
}

TEST(GFN2, SetSolvationRejectsUnavailableInputs)
{
    EXPECT_THROW((CPCMX{"unknown"}), std::invalid_argument);
    GFN2 periodic(0, 1, DftbBoundary::lattice);
    EXPECT_THROW(periodic.set_solvation(CPCMX{"water"}), std::invalid_argument);
    GFN2 method;
    method.set_solvation(CPCMX{"water"});
    cpu::Context ctx;
    auto frame = qm::make_water();
    EXPECT_THROW(method.build({ctx, frame}), std::invalid_argument);
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
}

TEST(GFN2, CalcEnergyCpcmxOrganicSolutes)
{
    // xtb 6.8.0, same CPCM-X 1.1.0 settings as water. Input rows are
    // Z, x, y, z [Angstrom]. Methanol, HCOO- and benzene test the
    // C-H tension, negative charge and effective ring atom count.
    auto check = [](int charge, const std::vector<std::array<double, 4>>& atoms, double gas, double screened,
                    double solution) {
        cpu::Frame frame(static_cast<LocalInt>(atoms.size()));
        frame.box = cpu::Box::cubic(25.);
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atoms[i][0]);
            frame.span(kAtom_tag)[i] = static_cast<TagInt>(i + 1);
            frame.span(kAtom_mass)[i] = 1.;
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(atoms[i][1]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atoms[i][2]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atoms[i][3]);
        }
        GFN2 method(charge);
        method.set_solvation(CPCMX{"water"});
        method.calc_energy(frame);
        EXPECT_NEAR(method.last_gas_energy(), gas * units::kHartreeInEv, 1e-4);
        EXPECT_NEAR(method.last_screened_energy(), screened * units::kHartreeInEv, 1e-4);
        EXPECT_NEAR(method.last_energy(), solution * units::kHartreeInEv, 1e-4);
    };
    check(0,
          {{6, 0., 0., 0.},
           {8, 1.43, 0., 0.},
           {1, -.38, 1.02, 0.},
           {1, -.38, -.51, .88},
           {1, -.38, -.51, -.88},
           {1, 1.74, .90, 0.}},
          -8.223049483418, -8.231084252689, -8.227668957194);
    check(-1, {{6, 0., 0., 0.}, {8, .62, 1.09, 0.}, {8, .62, -1.09, 0.}, {1, -1.10, 0., 0.}}, -10.991156802350,
          -11.107776079734, -11.114127150325);
    std::vector<std::array<double, 4>> benzene;
    for (const double radius : {1.4, 2.47})
    {
        for (int i = 0; i < 6; ++i)
        {
            const double angle = std::numbers::pi * i / 3.;
            benzene.push_back({radius == 1.4 ? 6. : 1., radius * std::cos(angle), radius * std::sin(angle), 0.});
        }
    }
    check(0, benzene, -15.877943162791, -15.882809901725, -15.880115871439);
}

TEST(GFN2, CalcEnergyCpcmxTranslatedAnthracene)
{
    // xtb 6.8.0 with CPCM-X 1.1.0, --gfn 2 --etemp 0 --acc 0.0005 --iterations 250
    // --norestart --parallel 1 --chrg Q --uhf |Q|, with and without --cpcmx water.
    // Gas TOTAL ENERGY, screened SUMMARY total energy and final TOTAL ENERGY [Eh].
    // At 1e-8 e SCC convergence, allow 1e-4 eV including surface convergence.
    // Planar anthracene in Angstrom. Ten CH sites and four fused carbons
    // give 18 effective ring atoms on either side of a box face.
    constexpr double h = .7 * std::numbers::sqrt3;
    constexpr double end = 1.24 * std::numbers::sqrt3;
    constexpr double xy[][2] = {{.7, h},
                                {-.7, h},
                                {-1.4, 0},
                                {-.7, -h},
                                {.7, -h},
                                {1.4, 2 * h},
                                {.7, 3 * h},
                                {-.7, 3 * h},
                                {-1.4, 2 * h},
                                {1.4, 4 * h},
                                {.7, 5 * h},
                                {-.7, 5 * h},
                                {-1.4, 4 * h},
                                {1.4, 0},
                                {2.48, 0},
                                {-2.48, 0},
                                {-1.24, -end},
                                {1.24, -end},
                                {2.48, 2 * h},
                                {-2.48, 2 * h},
                                {2.48, 4 * h},
                                {1.24, 4 * h + end},
                                {-1.24, 4 * h + end},
                                {-2.48, 4 * h}};
    auto check = [&](int charge, double gas, double screened, double solution) {
        SCOPED_TRACE(charge);
        GFN2 method(charge, 1 + std::abs(charge));
        method.set_max_iter(250);
        method.set_solvation(CPCMX{"water"});
        for (double shift : {0., 11.})
        {
            SCOPED_TRACE(shift);
            cpu::Frame frame(std::size(xy));
            frame.box = cpu::Box::cubic(32.);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                frame.span(kAtom_atomic_number)[i] = i < 14 ? 6 : 1;
                frame.span(kAtom_tag)[i] = i + 1;
                frame.span(kAtom_mass)[i] = i < 14 ? 12.011 : 1.008;
                frame.span(kAtom_x)[i] = static_cast<StorageReal>(xy[i][0] + shift);
                frame.span(kAtom_y)[i] = static_cast<StorageReal>(xy[i][1] + shift);
                frame.span(kAtom_z)[i] = 0.;
            }
            method.calc_energy(frame);
            EXPECT_NEAR(method.last_gas_energy(), gas * units::kHartreeInEv, 1e-4);
            EXPECT_NEAR(method.last_screened_energy(), screened * units::kHartreeInEv, 1e-4);
            EXPECT_NEAR(method.last_energy(), solution * units::kHartreeInEv, 1e-4);
        }
    };
    check(0, -35.056897930370, -35.063601098043, -35.063346396903);
    check(-1, -35.255495962471, -35.327790293369, -35.340936685752);
    check(1, -34.614640271340, -34.686428395137, -34.668102715709);
}
