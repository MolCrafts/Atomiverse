/// @file tests/cpu/semiempirical/test_gfn0.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN0` (cpu/semiempirical/gfn0.h):
///        the unsupported-element refusal, the water energy and the analytic
///        forces of `launch()`. Table pins: basis_data/test_gfn0_tables.cpp.

#include <algorithm>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchRejectsUnsupportedElement)
{
    GFN0 gfn0;
    qm::expect_launch_rejects_fluorine(gfn0, {"unsupported"});
}

TEST(GFN0, LaunchGivesFiniteNegativeWaterEnergy)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 gfn0;
    gfn0.build({ctx, f});
    gfn0.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(gfn0.last_energy()));
    EXPECT_LT(gfn0.last_energy(), 0.0);
    // xTB 6.8.0, h2o_gfn0_offeq_grad, xtbout.json partial charges.
    EXPECT_NEAR(f.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, LaunchRetainsDispersionBeyondOrbitalOverlap)
{
    auto f = qm::make_h2(25.0);
    cpu::Context ctx;
    GFN0 method;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    // At 47 bohr even diffuse H overlaps vanish, inside the 60 bohr D4 cutoff.
    EXPECT_GT(f.span(kAtom_fx)[0], 0);
    EXPECT_LT(f.span(kAtom_fx)[1], 0);
}

TEST(GFN0, LaunchReplacesChargesWithConstrainedEEQ)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 gfn0{2};
    gfn0.build({ctx, f});
    for (bool forces : {false, true})
    {
        auto q = f.span(kAtom_charge);
        std::fill_n(q.data(), 3, 99);
        gfn0.launch({ctx, f, 0, 0, forces});
        EXPECT_NEAR(q[0] + q[1] + q[2], 2.0, 1e-6);
    }
}

TEST(GFN0, LaunchRejectsInvalidOccupation)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    for (int charge : {1, 8, -10})
    {
        GFN0 gfn0{charge};
        gfn0.build({ctx, f});
        qm::expect_throw_has<std::runtime_error>([&] { gfn0.launch({ctx, f, 0, 0}); },
                                                 {charge == -10 ? "basis" : "electron count"});
    }
}

TEST(GFN0, LaunchClearsResponseAfterGeometryAndForceChanges)
{
    cpu::Context ctx;
    GFN0 method;
    auto water = qm::make_water();
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});

    auto stretched = qm::make_stretched_water();
    method.launch({ctx, stretched, 0, 1, false});
    EXPECT_EQ(stretched.span(kAtom_fx)[1], 0);
    const double energy = method.last_energy();
    method.launch({ctx, stretched, 0, 2});
    EXPECT_DOUBLE_EQ(method.last_energy(), energy);

    auto reference = qm::make_stretched_water();
    GFN0 fresh;
    fresh.build({ctx, reference});
    fresh.launch({ctx, reference, 0, 0});
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(stretched.span(key)[i], reference.span(key)[i]);
    }
}

TEST(GFN0, BuildResizesResponseForLargerFrame)
{
    cpu::Context ctx;
    GFN0 method;
    auto hydrogen = qm::make_h2();
    auto water = qm::make_water();
    method.build({ctx, hydrogen});
    EXPECT_THROW(method.launch({ctx, water, 0, 0}), std::logic_error);
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});
    EXPECT_NEAR(water.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, ConstructorValidatesMultiplicity)
{
    EXPECT_EQ(GFN0().multiplicity(), 1);
    const GFN0 cation(1, 2);
    EXPECT_EQ(cation.charge(), 1);
    EXPECT_EQ(cation.multiplicity(), 2);
    EXPECT_THROW(GFN0(0, 0), std::invalid_argument);
    EXPECT_THROW(GFN0(0, std::numeric_limits<int>::min()), std::invalid_argument);
}

TEST(GFN0, LaunchRejectsIncompatibleSpinAndExtremeCharge)
{
    auto water = qm::make_water();
    cpu::Context ctx;
    for (int multiplicity : {2, 11, std::numeric_limits<int>::max()})
    {
        GFN0 method(0, multiplicity);
        method.build({ctx, water});
        qm::expect_throw_has<std::runtime_error>([&] { method.launch({ctx, water, 0, 0}); }, {"electron count"});
    }
    GFN0 excess(std::numeric_limits<int>::min(), 3);
    excess.build({ctx, water});
    qm::expect_throw_has<std::runtime_error>([&] { excess.launch({ctx, water, 0, 0}); }, {"basis"});
}

TEST(GFN0, LaunchGivesOneElectronEnergyAndForce)
{
    // xTB 6.8.0, H2+ along x at 0.74 Å, --gfn 0 --uhf 1 --chrg 1 --etemp 0 --grad --acc 1.0.
    // gradient: SCF energy [Eh] and first H x derivative [Eh/bohr]. No paired columns.
    auto f = qm::make_h2();
    cpu::Context ctx;
    GFN0 ion(1, 2);
    ion.build({ctx, f});
    ion.launch({ctx, f, 0, 0});
    EXPECT_NEAR(ion.last_energy(), 1.01505561114 * 27.211386245988, 1e-4);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -0.15112284222461 * 27.211386245988 * 1.8897261245650618, 1e-3);
}

TEST(GFN0, LaunchReusesBasisForPhosphineSulfideDoublet)
{
    // xtb 6.8.0, coordinates below in Å, --gfn 0 --grad --chrg 1 --uhf 1 --etemp 0 --acc 1.
    // gradient SCF energy and negative P z derivative, in eV and eV/Å.
    auto f = qm::make_ch4();
    cpu::Context ctx;
    GFN0 ion(1, 2);
    ion.build({ctx, f});
    ion.launch({ctx, f, 0, 0, false});
    // Same atom count as methane, now 24 orbitals (> 4 per atom).
    f.span(kAtom_atomic_number)[0] = 15;
    f.span(kAtom_atomic_number)[1] = 16;
    constexpr double xyz[][3] = {
        {0, 0, 0}, {0.12, -0.08, 1.94}, {1.31, 0.03, -0.53}, {-0.62, 1.18, -0.44}, {-0.71, -1.11, -0.48}};
    for (int i = 0; i < 5; ++i)
    {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[i][0]);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[i][1]);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[i][2]);
    }
    ion.launch({ctx, f, 0, 1});
    EXPECT_NEAR(ion.last_energy(), -151.5273209708051, 1e-4);
    EXPECT_NEAR(f.span(kAtom_fz)[0], -0.38278442051096573, 1e-3);
}
