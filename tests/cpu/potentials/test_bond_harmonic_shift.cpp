#include "atomiverse/cpu/potentials/bond_harmonic_shift.h"
#include "force_determinism_helpers.h"

#include <cmath>
#include <gtest/gtest.h>
#include <initializer_list>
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

// LAMMPS 22 Jul 2025 Update 4, units lj, pair_style zero 3, harmonic/shift
// and harmonic/shift/cut, run 0, thermo_modify norm no. Each row below
// gives pe = ebond, gather_atoms f in ID order and pressure NULL bond * vol.
TEST_F(BondHarmonicShift, LaunchImagesMixedTypesAcrossPeriodicFace)
{
    constexpr double xyz[][3] = {
        {0.25, 1.125, 2.25}, {11.5, 1.625, 1.875}, {10.875, 1.375, 2.375}, {9.25, 1.75, 2.125}};
    struct Reference
    {
        bool cut;
        double energy;
        double forces[4][3];
        double stress[6];
    };
    constexpr Reference cases[] = {{false,
                                    -3.3184599837765085,
                                    {{0.29154047355801416, -0.19436031570534276, 0.14577023677900708},
                                     {-3.1435533575587997, -0.9464448378949716, 2.1358400704216214},
                                     {-7.73000132944831, 3.5828084336270285, -3.909612493885105},
                                     {10.582014213449096, -2.4420032800267144, 1.6280021866844763}},
                                    {-18.75962579418676, -1.103772360557425, -1.4931418614793057, 3.1094818722642072,
                                     -1.1101694337776258, 1.1080182784173322}},
                                   {true,
                                    -5.086984857312426,
                                    {{0.29154047355801416, -0.19436031570534276, 0.14577023677900708},
                                     {-3.1435533575587997, -0.9464448378949716, 2.1358400704216214},
                                     {2.8520128840007857, 1.1408051536003143, -2.2816103072006286},
                                     {0, 0, 0}},
                                    {-1.5638526973319804, -0.1880211305474072, -1.0861413148081867, -0.8587734577792034,
                                     1.5353341195846482, 0.49751745841065365}}};
    for (const auto& sample : cases)
    {
        cpu::Frame chain{4};
        chain.box = f.box;
        chain.rebuild_tag_index(0, 4);
        for (int i = 0; i < 4; ++i)
        {
            chain.span(kAtom_x)[i] = xyz[i][0];
            chain.span(kAtom_y)[i] = xyz[i][1];
            chain.span(kAtom_z)[i] = xyz[i][2];
            if (i < 3)
                chain.add_bond(i, i + 1, i % 2);
        }
        cpu::BondHarmonicShift term{{2., 3.5}, {1., 0.625}, {1.5, 1.25}, sample.cut};
        term.build({ctx, chain});
        term.launch({ctx, chain, 0, 0});
        EXPECT_NEAR(chain.meta.get(kEnergy), sample.energy, 1e-12);
        EXPECT_NEAR(chain.meta.get(kEnergyBond), sample.energy, 1e-12);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(chain.span(kAtom_fx)[i], sample.forces[i][0], 1e-12 * std::abs(sample.forces[i][0]));
            EXPECT_NEAR(chain.span(kAtom_fy)[i], sample.forces[i][1], 1e-12 * std::abs(sample.forces[i][1]));
            EXPECT_NEAR(chain.span(kAtom_fz)[i], sample.forces[i][2], 1e-12 * std::abs(sample.forces[i][2]));
        }
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(chain.meta.get(kStress)[k], sample.stress[k], 1e-12);
        term.destroy({ctx, chain});
    }
}

TEST_F(BondHarmonicShift, LaunchMatchesDimerAcrossZeroCrossing)
{
    // Same deck, bond 1-2 along x from (3,4,5). Signed depths and
    // r0 = 0 included. The last sample returns from outside the cutoff.
    struct Sample
    {
        double r, energy, force_on_second, xx;
    };
    const auto check = [&](double depth, double rest, double crossing, std::initializer_list<Sample> samples) {
        for (bool cut : {false, true})
        {
            cpu::BondHarmonicShift term{{depth}, {rest}, {crossing}, cut};
            term.build({ctx, f});
            for (const auto& row : samples)
            {
                f.span(kAtom_x)[1] = 3 + row.r;
                f.meta.get(kEnergy) = f.meta.get(kEnergyBond) = 0;
                f.meta.get(kStress).fill(0);
                for (int i = 0; i < 2; ++i)
                    f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
                term.launch({ctx, f, 0, 0});
                const bool off = cut && row.r > crossing;
                const double force = off ? 0 : row.force_on_second;
                EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), off ? 0 : row.energy);
                EXPECT_DOUBLE_EQ(f.meta.get(kEnergyBond), off ? 0 : row.energy);
                for (int i = 0; i < 2; ++i)
                {
                    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[i], i == 0 ? -force : force);
                    EXPECT_EQ(f.span(kAtom_fy)[i], 0);
                    EXPECT_EQ(f.span(kAtom_fz)[i], 0);
                }
                EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], off ? 0 : row.xx);
                for (int k = 1; k < 6; ++k)
                    EXPECT_EQ(f.meta.get(kStress)[k], 0);
            }
            term.destroy({ctx, f});
        }
    };
    check(2, 1, 1.5,
          {{0, 6, 0, 0},
           {0.5, 0, 8, 4},
           {1, -2, 0, 0},
           {1.5 - 0x1p-20, -7.629387255292386e-6, -7.9999847412109375, -11.999969482436427},
           {1.5, 0, -8, -12},
           {1.5 + 0x1p-20, 7.629401807207614e-6, -8.000015258789062, -12.000030517592677},
           {1.875, 4.125, -14, -26.25},
           {1.125, -1.875, -2, -2.25}});
    check(1.5, 0, 1.25, {{0, -1.5, 0, 0}, {1.25, 0, -2.4, -3}, {1.875, 1.875, -3.6, -6.75}});
    check(-1, 1.5, 1, {{0.5, -3, -8, -4}, {1, 0, -4, -4}, {1.5, 1, 0, 0}});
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
