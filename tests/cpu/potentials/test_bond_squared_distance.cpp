#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "force_determinism_helpers.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;

namespace
{
struct BondSquaredDistance : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{3};
    cpu::BondSquaredDistance bond{{2., 3.5}, {0.75, 1.25}};

    void SetUp() override
    {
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

TEST_F(BondSquaredDistance, LaunchImagesPeriodicBondsWithIndependentRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, bond_style gromos.
    // Fixture geometry and coefficients above, bond types shifted to 1,2.
    // run 0, thermo_modify norm no, pe, ebond, gather_atoms f and pressure NULL bond times volume.
    constexpr double forces[][3] = {
        {-2.34375, 1.5625, -1.171875}, {9.86328125, 1.4453125, -4.84375}, {-7.51953125, -3.0078125, 6.015625}};
    constexpr double virial[] = {2.94189453125, -0.029296875, 2.568359375, 3.0517578125, -4.638671875, -0.91796875};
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
            EXPECT_NEAR(f.meta.get(kEnergy), 1 + 2.8900146484375, 1e-12);
            EXPECT_NEAR(f.meta.get(kEnergyBond), 2 + 2.8900146484375, 1e-12);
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

TEST_F(BondSquaredDistance, KReturnsIndependentCoefficientsByType)
{
    const auto& term = bond;
    auto values = term.K();
    EXPECT_EQ(values, (std::vector<double>{2., 3.5}));
    values.clear();
    EXPECT_EQ(term.K(), (std::vector<double>{2., 3.5}));
}

TEST_F(BondSquaredDistance, R0PreservesSuppliedLengthsEvenWhenTheSquareUnderflows)
{
    const std::vector<double> lengths{0., 1.25, 1e-200};
    const cpu::BondSquaredDistance term({2., 3.5, 1.}, lengths);
    EXPECT_EQ(term.r0(), lengths);
}

TEST_F(BondSquaredDistance, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::BondSquaredDistance({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondSquaredDistance({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::BondSquaredDistance({1}, {-1}), std::invalid_argument);
    EXPECT_THROW(cpu::BondSquaredDistance({1}, {std::numeric_limits<double>::max()}), std::invalid_argument);
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::BondSquaredDistance({bad}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondSquaredDistance({1}, {bad}), std::invalid_argument);
    }
}

TEST_F(BondSquaredDistance, LaunchRejectsBadCountsBeforeReadingTuples)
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

TEST_F(BondSquaredDistance, LaunchRejectsUnknownTypesAndRetriesTheSameRevision)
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
    EXPECT_NEAR(f.meta.get(kEnergyBond), 2.8900146484375, 1e-12);
}

TEST_F(BondSquaredDistance, LaunchRecoversOriginalFrameAfterMissingPartner)
{
    bond.launch({ctx, f, 0, 0});
    cpu::Frame broken = f;
    broken.span(kAtom_bond_atom)(1, 0) = 123;
    for (int step : {1, 2})
        EXPECT_THROW(bond.launch({ctx, broken, 0, step}), std::runtime_error);
    EXPECT_NEAR(broken.meta.get(kEnergyBond), 2.8900146484375, 1e-12);
    bond.launch({ctx, f, 0, 3});
    EXPECT_NEAR(f.meta.get(kEnergyBond), 2 * 2.8900146484375, 1e-12);
}

TEST_F(BondSquaredDistance, LaunchRefreshesTopologyAfterAddingABond)
{
    bond.launch({ctx, f, 0, 0});
    f.add_bond(2, 0, 0);
    f.meta.get(kEnergyBond) = 0;
    bond.launch({ctx, f, 0, 1});
    // The closing leg has r² = (11/8)² + (1/4)² + (1/8)² = 126/64.
    EXPECT_NEAR(f.meta.get(kEnergyBond), 2.8900146484375 + 2 * (90. / 64) * (90. / 64), 1e-12);
}

TEST_F(BondSquaredDistance, LaunchRejectsTopologyBeyondReservedStorage)
{
    f.add_bond(2, 0, 0);
    f.add_bond(2, 1, 0);
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::runtime_error);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST_F(BondSquaredDistance, LaunchIsReproduciblePerThreadCount)
{
    auto chain = atv_test::potentials::jittered_chain(8193, 1., 21.);
    chain.add_bond(8192, 0, 0);
    atv_test::potentials::expect_launch_bit_reproducible([] { return cpu::BondSquaredDistance({2.}, {1.}); }, chain,
                                                         ctx);
}
} // namespace
