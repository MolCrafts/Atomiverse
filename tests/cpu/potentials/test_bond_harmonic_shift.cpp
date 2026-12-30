#include "atomiverse/cpu/potentials/bond_harmonic_shift.h"
#include "force_determinism_helpers.h"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;

namespace
{
struct BondHarmonicShift : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{3};
    cpu::BondHarmonicShift bond{{2., -1.}, {1., 1.5}, {1.5, 1.}, true};

    void SetUp() override
    {
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        f.rebuild_tag_index(0, 3);
        f.add_bond(0, 1, 0);
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_x)[i] = 3 + 1.25 * i;
            f.span(kAtom_y)[i] = 4;
            f.span(kAtom_z)[i] = 5;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }

    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondHarmonicShift, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::BondHarmonicShift({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondHarmonicShift({2}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::BondHarmonicShift({2}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondHarmonicShift({2, 1}, {1, 2}, {2, 2}), std::invalid_argument);
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::BondHarmonicShift({bad}, {1}, {2}), std::invalid_argument);
        EXPECT_THROW(cpu::BondHarmonicShift({2}, {bad}, {2}), std::invalid_argument);
        EXPECT_THROW(cpu::BondHarmonicShift({2}, {1}, {bad}), std::invalid_argument);
    }
    EXPECT_THROW(cpu::BondHarmonicShift({1}, {0}, {1e-200}), std::invalid_argument);
    EXPECT_THROW(cpu::BondHarmonicShift({1}, {0}, {1e200}), std::invalid_argument);
    EXPECT_THROW(cpu::BondHarmonicShift({1e200}, {0}, {1e-100}), std::invalid_argument);
}

TEST_F(BondHarmonicShift, LaunchAddsOnlyRequestedOutputs)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, harmonic/shift/cut 2 1 1.5.
    // Fixture dimer at r=1.25, run 0, thermo_modify norm no, pe=ebond=-1.5,
    // gather_atoms f gives fx=(4,-4), compute pressure NULL bond times volume gives xx=-5.
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            f.meta.get(kStress).fill(3);
            f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 1;
            bond.launch({ctx, f, 0, 0, force, stress});
            EXPECT_EQ(f.meta.get(kEnergy), -0.5);
            EXPECT_EQ(f.meta.get(kEnergyBond), 0.5);
            EXPECT_EQ(f.span(kAtom_fx)[0], force ? 5 : 1);
            EXPECT_EQ(f.span(kAtom_fx)[1], force ? -3 : 1);
            for (int k = 0; k < 6; ++k)
                EXPECT_EQ(f.meta.get(kStress)[k], stress && k == 0 ? -2 : 3);
        }
    }
}

TEST_F(BondHarmonicShift, LaunchReactivatesCachedBondAtCutoff)
{
    f.span(kAtom_x)[1] = 4.75;
    bond.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyBond), 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], 0);
    f.span(kAtom_x)[1] = 4.5;
    bond.launch({ctx, f, 0, 1});
    // At rc the energy is zero but the active derivative is 2 K (rc - r0) = 8.
    EXPECT_EQ(f.meta.get(kEnergyBond), 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], -8);
    EXPECT_EQ(f.meta.get(kStress)[0], -12);
}

TEST_F(BondHarmonicShift, LaunchValidatesInactiveTypesAndRetriesChangedTopology)
{
    bond.launch({ctx, f, 0, 0});
    f.add_bond(1, 2, 2);
    for (int type : {2, -1})
    {
        f.span(kAtom_bond_type)(1, 0) = type;
        EXPECT_THROW(bond.launch({ctx, f, 0, 1}), std::runtime_error);
        EXPECT_EQ(f.meta.get(kEnergyBond), -1.5);
    }
    f.span(kAtom_bond_type)(1, 0) = 1;
    f.span(kAtom_x)[2] = 4.75;
    f.meta.get(kEnergyBond) = 0;
    bond.launch({ctx, f, 0, 2});
    // The added bond has K=-4, q=-1 and (r0-rc)^2=1/4, contributing -3.
    EXPECT_EQ(f.meta.get(kEnergyBond), -4.5);
    EXPECT_EQ(f.span(kAtom_fx)[2], -8);
}

TEST_F(BondHarmonicShift, LaunchIsReproduciblePerThreadCount)
{
    auto chain = atv_test::potentials::jittered_chain(8193, 1., 21.);
    chain.add_bond(8192, 0, 0);
    atv_test::potentials::expect_launch_bit_reproducible(
        [] { return cpu::BondHarmonicShift({2.}, {0.75}, {1.}, true); }, chain, ctx);
}
} // namespace
