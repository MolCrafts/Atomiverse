#include "atomiverse/cpu/potentials/bond_mm3.h"
#include "force_determinism_helpers.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;

namespace
{
struct BondMM3 : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{3};
    cpu::BondMM3 bond{{2., 3.5}, {0.75, 1.25}};

    void SetUp() override
    {
        ctx.units = units::from_style("metal");
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        f.rebuild_tag_index(0, 3);
        f.add_bond(0, 1, 0);
        f.add_bond(1, 2, 1);
        constexpr double xyz[][3] = {{0.25, 1.125, 2.25}, {11.5, 1.625, 1.875}, {10.875, 1.375, 2.375}};
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_x)[i] = xyz[i][0];
            f.span(kAtom_y)[i] = xyz[i][1];
            f.span(kAtom_z)[i] = xyz[i][2];
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }

    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondMM3, LaunchImagesPeriodicBondsWithIndependentRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units metal, pair_style zero 3, bond_style mm3.
    // Fixture geometry and coefficients above, types 1,2. run 0 pe = ebond,
    // gather_atoms f and pressure NULL bond times volume / 1.6021765e6.
    constexpr double forces[][3] = {{-0.3636013900903763, 0.24240092672691754, -0.18180069504518814},
                                    {8.646909673767457, 3.0709223867439146, -6.4448459318964755},
                                    {-8.28330828367708, -3.313323313470832, 6.626646626941664}};
    constexpr double virial[] = {4.904366634730393, 0.7071303650042492, 3.245148052828887,
                                 2.252627765964458, -4.278004663122431, -1.5657613092128222};
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            f.meta.get(kStress).fill(0);
            for (int i = 0; i < 3; ++i)
                f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
            bond.launch({ctx, f, 0, 0, force, stress});
            EXPECT_NEAR(f.meta.get(kEnergy), 1 + 1.6581474652622825, 1e-12);
            EXPECT_NEAR(f.meta.get(kEnergyBond), 2 + 1.6581474652622825, 1e-12);
            for (int i = 0; i < 3; ++i)
            {
                EXPECT_NEAR(f.span(kAtom_fx)[i], force ? forces[i][0] : 0, force ? 1e-12 : 0);
                EXPECT_NEAR(f.span(kAtom_fy)[i], force ? forces[i][1] : 0, force ? 1e-12 : 0);
                EXPECT_NEAR(f.span(kAtom_fz)[i], force ? forces[i][2] : 0, force ? 1e-12 : 0);
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(f.meta.get(kStress)[k], stress ? virial[k] : 0, stress ? 1e-12 : 0);
        }
    }
}

TEST_F(BondMM3, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::BondMM3({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondMM3({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::BondMM3({1}, {-1}), std::invalid_argument);

    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::BondMM3({bad}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondMM3({1}, {bad}), std::invalid_argument);
    }
}

TEST_F(BondMM3, LaunchRejectsBadCountsBeforeReadingTuples)
{
    const int slots = static_cast<int>(f.meta.get(kBondPerAtom));
    for (int count : {-1, slots + 1})
    {
        f.span(kAtom_num_bond)[2] = count;
        EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
        EXPECT_EQ(f.meta.get(kEnergy), 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    }
}

TEST_F(BondMM3, LaunchRejectsUnknownTypesAndRetriesTheSameRevision)
{
    for (int type : {-1, 2})
    {
        f.span(kAtom_bond_type)(1, 0) = type;
        EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
        EXPECT_EQ(f.meta.get(kEnergyBond), 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    }
    f.span(kAtom_bond_type)(1, 0) = 1;
    bond.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergyBond), 1.6581474652622825, 1e-12);
}

TEST_F(BondMM3, LaunchRecoversOriginalFrameAfterMissingPartner)
{
    bond.launch({ctx, f, 0, 0});
    cpu::Frame broken = f;
    broken.span(kAtom_bond_atom)(1, 0) = 123;
    for (int step : {1, 2})
        EXPECT_THROW(bond.launch({ctx, broken, 0, step}), std::runtime_error);
    EXPECT_NEAR(broken.meta.get(kEnergyBond), 1.6581474652622825, 1e-12);
    bond.launch({ctx, f, 0, 3});
    EXPECT_NEAR(f.meta.get(kEnergyBond), 2 * 1.6581474652622825, 1e-12);
}

TEST_F(BondMM3, LaunchRefreshesTopologyAfterAddingABond)
{
    bond.launch({ctx, f, 0, 0});
    f.add_bond(2, 0, 0);
    f.meta.get(kEnergyBond) = 0;
    bond.launch({ctx, f, 0, 1});
    // Allinger et al. (1989), closing leg r² = (11/8)² + (1/4)² + (1/8)².
    const double d = std::sqrt(126. / 64) - 0.75;
    const double closing = 2 * d * d * (1 - 2.55 * d + 7 * 2.55 * 2.55 / 12 * d * d);
    EXPECT_NEAR(f.meta.get(kEnergyBond), 1.6581474652622825 + closing, 1e-12);
}

TEST_F(BondMM3, BuildRequiresPhysicalScale)
{
    ctx.units = units::UnitSystem::lj();
    cpu::BondMM3 reduced({2}, {1});
    EXPECT_THROW(reduced.build({ctx, f}), std::invalid_argument);
}

TEST_F(BondMM3, BuildUsesTheReducedLengthReference)
{
    // One reduced length is two angstroms. Halving the fixture lengths
    // and quadrupling K must reproduce the metal pin above numerically.
    ctx.units = units::UnitSystem::lj();
    ctx.units.bind_reference({"two angstroms", 1., 2.e-10, 1.});
    f.box = cpu::Box::orthorhombic(6, 6.5, 7);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        for (int i = 0; i < 3; ++i)
            f.span(key)[i] *= 0.5;
    }
    cpu::BondMM3 reduced({8., 14.}, {0.375, 0.625});
    reduced.build({ctx, f});
    reduced.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergyBond), 1.6581474652622825, 1e-12);
    reduced.destroy({ctx, f});
}

TEST_F(BondMM3, LaunchIsReproduciblePerThreadCount)
{
    auto chain = atv_test::potentials::jittered_chain(8193, 1., 21.);
    chain.add_bond(8192, 0, 0);
    atv_test::potentials::expect_launch_bit_reproducible([] { return cpu::BondMM3({2.}, {1.}); }, chain, ctx);
}
} // namespace
